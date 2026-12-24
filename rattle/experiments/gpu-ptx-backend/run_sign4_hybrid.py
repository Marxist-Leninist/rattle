#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Real 3-regime CPU vs GPU vs Hybrid hardware qualification using compiled Rattle CPU DSO
(`librattle_sign4_hybrid.so`) and Rattle sm_75 GPU cubin (`sign4_sm75.cubin`).

v3 fixes cross-arm L3 cache contamination:
  - Regime 2 (Host->Host) allocates an isolated pinned output buffer per arm so one arm's
    PCIe DMA never invalidates another arm's CPU L3 cache, and one arm's CPU pass never
    pre-warms L3 cache for another arm.
  - Calibrates both L3-hot (512 KiB) and true DRAM-cold (rotating 4x buffer ring > 32 MiB L3)
    CPU rates, plus actual fixed overheads (H2D-only, GPU-launch, H2H-sync) and H2H
    memory-bus contention directly on hardware before validating Rattle's compiled C-ABI
    mode selector (`rattle_hybrid_select_mode`) and 4 KiB page-aligned split selector.
"""
from concurrent.futures import ThreadPoolExecutor
import ctypes as C
import hashlib
import json
import pathlib
import statistics
import subprocess
import time
import torch
import triton
import triton.language as tl


@triton.jit
def baseline4(Q, W, n, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    b = tl.load(Q + i // 2, mask=m, other=0).to(tl.int32)
    s = ((b >> ((i % 2) * 4).to(tl.int32)) & 15) >= 8
    tl.store(W + i, tl.where(s, 1.0, -1.0).to(W.dtype.element_ty), mask=m)


@triton.jit
def paired4(Q, W, nb, KIND: tl.constexpr, BLOCK: tl.constexpr):
    j = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    b = tl.load(Q + j, mask=j < nb, other=0).to(tl.uint32)
    neg = b ^ 0x88
    if KIND == 0:
        word = (
            tl.full((BLOCK,), 0x3F8000003F800000, tl.uint64)
            | ((neg & 8).to(tl.uint64) << 28)
            | ((neg & 128).to(tl.uint64) << 56)
        )
        tl.store(W + j, word.to(tl.int64, bitcast=True), mask=j < nb)
    else:
        base: tl.constexpr = 0x3F803F80 if KIND == 1 else 0x3C003C00
        word = tl.full((BLOCK,), base, tl.uint32) | ((neg & 8) << 12) | ((neg & 128) << 24)
        tl.store(W + j, word.to(tl.int32, bitcast=True), mask=j < nb)


def launch_triton(q: torch.Tensor, out: torch.Tensor, paired: bool):
    kind = {torch.float32: 0, torch.bfloat16: 1, torch.float16: 2}[out.dtype]
    if paired:
        dst = out.view(torch.int64 if kind == 0 else torch.int32)
        paired4[(triton.cdiv(q.numel(), 2048),)](q, dst, q.numel(), KIND=kind, BLOCK=2048)
    else:
        baseline4[(triton.cdiv(out.numel(), 4096),)](q, out, out.numel(), BLOCK=4096)


class RattleCpuAndPolicy:
    def __init__(self, dso_path: pathlib.Path, threads: int = 6):
        self.dso_sha256 = hashlib.sha256(dso_path.read_bytes()).hexdigest()
        self.lib = C.CDLL(str(dso_path))
        self.fn_sign4 = self.lib.rattle_bink_sign4
        self.fn_sign4.argtypes = [C.c_void_p, C.c_uint64, C.c_void_p, C.c_uint64, C.c_uint64]
        self.fn_sign4.restype = C.c_uint64

        self.fn_snap = self.lib.rattle_hybrid_snap_split
        self.fn_snap.argtypes = [C.c_uint64, C.c_uint64, C.c_uint64]
        self.fn_snap.restype = C.c_uint64

        self.fn_select = self.lib.rattle_hybrid_select_mode
        self.fn_select.argtypes = [C.c_uint64, C.c_uint64, C.c_uint64]
        self.fn_select.restype = C.c_uint64

        self.fn_cost_gpu = self.lib.rattle_hybrid_cost_gpu
        self.fn_cost_gpu.argtypes = [C.c_uint64] * 8
        self.fn_cost_gpu.restype = C.c_uint64

        self.fn_cost_cpu = self.lib.rattle_hybrid_cost_cpu
        self.fn_cost_cpu.argtypes = [C.c_uint64] * 8
        self.fn_cost_cpu.restype = C.c_uint64

        self.fn_cost_h2g = self.lib.rattle_hybrid_cost_h2g
        self.fn_cost_h2g.argtypes = [C.c_uint64] * 7
        self.fn_cost_h2g.restype = C.c_uint64

        self.fn_cost_h2h = self.lib.rattle_hybrid_cost_h2h
        self.fn_cost_h2h.argtypes = [C.c_uint64] * 10
        self.fn_cost_h2h.restype = C.c_uint64

        self.fn_opt_h2h = self.lib.rattle_hybrid_optimal_h2h_split
        self.fn_opt_h2h.argtypes = [C.c_uint64, C.c_uint64, C.c_uint64, C.c_uint64]
        self.fn_opt_h2h.restype = C.c_uint64

        self.threads = threads
        self.pool = ThreadPoolExecutor(max_workers=threads)

    def expand_1t(self, q_cpu: torch.Tensor, dst_cpu: torch.Tensor, kind: int):
        n = q_cpu.numel()
        if n == 0:
            return
        stride = 8 if kind == 0 else 4
        rc = self.fn_sign4(q_cpu.data_ptr(), n, dst_cpu.data_ptr(), n * stride, kind)
        assert rc == n, f"rattle_bink_sign4 returned {rc} != {n}"

    def expand_mt(self, q_cpu: torch.Tensor, dst_cpu: torch.Tensor, kind: int):
        n = q_cpu.numel()
        if n == 0:
            return
        if n < 524_288 or self.threads <= 1:
            self.expand_1t(q_cpu, dst_cpu, kind)
            return
        stride = 8 if kind == 0 else 4
        sp = q_cpu.data_ptr()
        dp = dst_cpu.data_ptr()
        chunk = ((n + self.threads - 1) // self.threads)
        chunk = ((chunk + 4095) // 4096) * 4096
        futs = []
        expected = []
        off = 0
        while off < n:
            cnt = min(chunk, n - off)
            futs.append(self.pool.submit(self.fn_sign4, sp + off, cnt, dp + off * stride, cnt * stride, kind))
            expected.append(cnt)
            off += cnt
        for fut, cnt_expected in zip(futs, expected):
            assert fut.result() == cnt_expected

    def close(self):
        self.pool.shutdown(wait=True)


class RattleGpuModule:
    def __init__(self, cubin_path: pathlib.Path):
        self.cuda = C.CDLL("libcuda.so.1")
        data = cubin_path.read_bytes()
        self.cubin_sha256 = hashlib.sha256(data).hexdigest()
        self.mod = C.c_void_p()
        self._call("cuModuleLoadData", [C.POINTER(C.c_void_p), C.c_void_p], C.byref(self.mod), C.create_string_buffer(data))
        self.funcs = {}
        for mode, dt in (("byte1", "f32"), ("byte1", "bf16"), ("byte1", "f16"), ("vec4", "f32"), ("vec4", "bf16"), ("vec4", "f16")):
            fn = C.c_void_p()
            self._call("cuModuleGetFunction", [C.POINTER(C.c_void_p), C.c_void_p, C.c_char_p], C.byref(fn), self.mod, f"rattle_sign4_{mode}_{dt}".encode())
            self.funcs[(mode, dt)] = fn

    def _call(self, name, argtypes, *args):
        f = getattr(self.cuda, name)
        f.argtypes = argtypes
        f.restype = C.c_int
        rc = f(*args)
        if rc != 0:
            raise RuntimeError(f"{name} failed rc={rc}")

    def _launch_raw(self, fn, src_ptr: int, dst_ptr: int, count: int, stream_ptr: int):
        grid_x = (count + 255) // 256
        a_src, a_dst, a_n = C.c_uint64(src_ptr), C.c_uint64(dst_ptr), C.c_uint32(count)
        params = (C.c_void_p * 3)(C.addressof(a_src), C.addressof(a_dst), C.addressof(a_n))
        self._call(
            "cuLaunchKernel",
            [C.c_void_p, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_void_p, C.POINTER(C.c_void_p), C.POINTER(C.c_void_p)],
            fn, grid_x, 1, 1, 256, 1, 1, 0, C.c_void_p(stream_ptr), params, None,
        )

    def launch_best(self, q_gpu: torch.Tensor, out_gpu: torch.Tensor, stream: torch.cuda.Stream):
        n = q_gpu.numel()
        if n == 0:
            return
        dt_name = {torch.float32: "f32", torch.bfloat16: "bf16", torch.float16: "f16"}[out_gpu.dtype]
        byte_stride = 2 * out_gpu.element_size()
        sp, dp = q_gpu.data_ptr(), out_gpu.data_ptr()
        sptr = stream.cuda_stream
        if dt_name == "f32" or (sp % 4 != 0) or (dp % 16 != 0):
            self._launch_raw(self.funcs[("byte1", dt_name)], sp, dp, n, sptr)
            return
        nv, nt = n // 4, n % 4
        if nv > 0:
            self._launch_raw(self.funcs[("vec4", dt_name)], sp, dp, nv, sptr)
        if nt > 0:
            self._launch_raw(self.funcs[("byte1", dt_name)], sp + nv * 4, dp + nv * 4 * byte_stride, nt, sptr)

    def close(self):
        if self.mod.value:
            self._call("cuModuleUnload", [C.c_void_p], self.mod)
            self.mod = C.c_void_p()


def gpu_snapshot() -> dict:
    row = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,compute_cap,utilization.gpu,memory.used,memory.free,temperature.gpu", "--format=csv,noheader,nounits"],
        text=True, timeout=5,
    ).strip().splitlines()
    name, cc, util, used, free, temp = [x.strip() for x in row[0].split(",")]
    return dict(name=name, compute_cap=cc, util_pct=int(util), mem_used_mib=int(used), mem_free_mib=int(free), temp_c=int(temp))


def cpu_ref_sha(q_cpu: torch.Tensor, dt: torch.dtype) -> str:
    p = q_cpu.to(torch.int32)
    bits = ((p[:, None] >> torch.tensor([0, 4], dtype=torch.int32)) & 15).reshape(-1)
    ref = torch.where(bits >= 8, 1.0, -1.0).to(dt)
    return hashlib.sha256(ref.view(torch.uint8).numpy().tobytes()).hexdigest()


def calibrate_rates(rattle_cpu: RattleCpuAndPolicy, rattle_gpu: RattleGpuModule, s_gpu: torch.cuda.Stream) -> dict:
    """Measure physical PCIe H2D, D2H, fixed overheads, L3-hot & true DRAM-cold CPU rates, GPU rates, and H2H contention."""
    def med_ms(fn, reps=15):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
        return statistics.median(ts)

    # 1. Fixed overheads at tiny 4 KiB
    tiny_pin = torch.empty(4096, dtype=torch.uint8, pin_memory=True)
    tiny_gpu = torch.empty(4096, dtype=torch.uint8, device="cuda")
    tiny_out_gpu = torch.empty(8192, dtype=torch.bfloat16, device="cuda")
    tiny_out_pin = torch.empty(8192, dtype=torch.bfloat16, pin_memory=True)

    h2d_ov_ms = med_ms(lambda: tiny_gpu.copy_(tiny_pin, non_blocking=True), reps=21)
    gpu_h2g_ov_ms = med_ms(lambda: (tiny_gpu.copy_(tiny_pin, non_blocking=True), rattle_gpu.launch_best(tiny_gpu, tiny_out_gpu, torch.cuda.current_stream())), reps=21)
    gpu_rt_ov_ms = med_ms(lambda: (tiny_gpu.copy_(tiny_pin, non_blocking=True), rattle_gpu.launch_best(tiny_gpu, tiny_out_gpu, torch.cuda.current_stream()), tiny_out_pin.copy_(tiny_out_gpu, non_blocking=True)), reps=21)
    del tiny_pin, tiny_gpu, tiny_out_gpu, tiny_out_pin

    # 2. PCIe H2D & D2H sustained bandwidth at 16 MiB
    big_pin = torch.empty(16_777_216, dtype=torch.uint8, pin_memory=True)
    big_gpu = torch.empty(16_777_216, dtype=torch.uint8, device="cuda")
    h2d_16m_ms = med_ms(lambda: big_gpu.copy_(big_pin, non_blocking=True))
    d2h_16m_ms = med_ms(lambda: big_pin.copy_(big_gpu, non_blocking=True))
    h2d_ps = max(1, int(round(1e9 * h2d_16m_ms / 16_777_216)))
    d2h_ps = max(1, int(round(1e9 * d2h_16m_ms / 16_777_216)))
    del big_pin, big_gpu

    rates = {
        "pcie_h2d_gbs": round(16_777_216 / (h2d_16m_ms * 1e6), 2),
        "pcie_d2h_gbs": round(16_777_216 / (d2h_16m_ms * 1e6), 2),
        "h2d_ps_per_byte": h2d_ps,
        "d2h_ps_per_byte": d2h_ps,
        "h2d_only_overhead_ps": int(round(h2d_ov_ms * 1e9)),
        "gpu_h2g_overhead_ps": int(round(gpu_h2g_ov_ms * 1e9)),
        "gpu_rt_overhead_ps": int(round(gpu_rt_ov_ms * 1e9)),
        "by_dtype": {},
    }

    # 3. CPU L3-hot (512 KiB) & true DRAM-cold (rotating 4-buffer ring = 64–128 MiB > 32 MiB L3), GPU, and H2H contention
    g = torch.Generator().manual_seed(777)
    n_l3, n_dram = 524_288, 4_194_304
    q_l3 = torch.randint(0, 256, (n_l3,), dtype=torch.uint8, generator=g).pin_memory()
    q_dr = torch.randint(0, 256, (n_dram,), dtype=torch.uint8, generator=g).pin_memory()
    q_gpu = q_dr.to("cuda")
    torch.cuda.synchronize()

    for dt_label, dt, kind in (("float32", torch.float32, 0), ("bfloat16", torch.bfloat16, 1), ("float16", torch.float16, 2)):
        byte_stride = 8 if kind == 0 else 4
        out_l3 = torch.empty(2 * n_l3, dtype=dt, pin_memory=True)
        # 5 rotating output buffers = 80 MiB (BF16/FP16) or 160 MiB (FP32) >> 32 MiB L3 cache -> true DRAM-cold!
        ring = [torch.empty(2 * n_dram, dtype=dt, pin_memory=True) for _ in range(5)]
        out_gpu = torch.empty(2 * n_dram, dtype=dt, device="cuda")

        c1_l3_ms = med_ms(lambda: rattle_cpu.expand_1t(q_l3, out_l3, kind), reps=11)
        c6_l3_ms = med_ms(lambda: rattle_cpu.expand_mt(q_l3, out_l3, kind), reps=11)

        idx_r = [0]
        def step_c1_dram():
            b = ring[idx_r[0] % len(ring)]; idx_r[0] += 1
            rattle_cpu.expand_1t(q_dr, b, kind)
        def step_c6_dram():
            b = ring[idx_r[0] % len(ring)]; idx_r[0] += 1
            rattle_cpu.expand_mt(q_dr, b, kind)

        c1_dr_ms = med_ms(step_c1_dram, reps=10)
        c6_dr_ms = med_ms(step_c6_dram, reps=10)

        for _ in range(5):
            rattle_gpu.launch_best(q_gpu, out_gpu, s_gpu)
        torch.cuda.synchronize()
        gts = []
        for _ in range(15):
            st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            st.record()
            for _ in range(10):
                rattle_gpu.launch_best(q_gpu, out_gpu, s_gpu)
            en.record()
            en.synchronize()
            gts.append(st.elapsed_time(en) / 10.0)
        gpu_ms = statistics.median(gts)
        gpu_ps = max(1, int(round(1e9 * gpu_ms / n_dram)))
        c1_dr_ps = max(1, int(round(1e9 * c1_dr_ms / n_dram)))
        c6_dr_ps = max(1, int(round(1e9 * c6_dr_ms / n_dram)))

        # Calibrate true DRAM-cold Host->Host memory-bus contention on the rotating ring
        k_half = int(rattle_cpu.fn_snap(n_dram, n_dram // 2, 4096))
        q_gpu_buf = torch.empty(n_dram, dtype=torch.uint8, device="cuda")
        def probe_h2h_6t():
            b = ring[idx_r[0] % len(ring)]; idx_r[0] += 1
            with torch.cuda.stream(s_gpu):
                q_gpu_buf[k_half:].copy_(q_dr[k_half:], non_blocking=True)
                rattle_gpu.launch_best(q_gpu_buf[k_half:], out_gpu[2 * k_half:], s_gpu)
                b[2 * k_half:].copy_(out_gpu[2 * k_half:], non_blocking=True)
            rattle_cpu.expand_mt(q_dr[:k_half], b[:2 * k_half], kind)
            s_gpu.synchronize()
        meas_hyb_ms = med_ms(probe_h2h_6t, reps=10)
        ideal_ms = max(k_half * c6_dr_ps, (n_dram - k_half) * (h2d_ps + gpu_ps + byte_stride * d2h_ps)) / 1e9 + gpu_rt_ov_ms
        contention_pct = max(100, min(200, int(round(100.0 * meas_hyb_ms / max(ideal_ms, 1e-6)))))
        dram_sum_ms = (k_half * c6_dr_ps + (n_dram - k_half) * byte_stride * d2h_ps) / 1e9 + gpu_rt_ov_ms
        dram_shared_pct = max(0, min(100, int(round(100.0 * meas_hyb_ms / max(dram_sum_ms, 1e-6)))))

        rates["by_dtype"][dt_label] = {
            "cpu_1t_l3_ps": max(1, int(round(1e9 * c1_l3_ms / n_l3))),
            "cpu_6t_l3_ps": max(1, int(round(1e9 * c6_l3_ms / n_l3))),
            "cpu_1t_dram_ps": c1_dr_ps,
            "cpu_6t_dram_ps": c6_dr_ps,
            "gpu_ps": gpu_ps,
            "h2h_contention_pct": contention_pct,
            "h2h_dram_shared_pct": dram_shared_pct,
        }
        del out_l3, ring, out_gpu, q_gpu_buf
    del q_l3, q_dr, q_gpu
    torch.cuda.empty_cache()
    # Read physical CPU L3 cache size from Linux sysfs if available
    l3_path = pathlib.Path("/sys/devices/system/cpu/cpu0/cache/index3/size")
    l3_bytes = 33_554_432
    if l3_path.is_file():
        txt = l3_path.read_text().strip().upper()
        if txt.endswith("K"):
            l3_bytes = int(txt[:-1]) * 1024
        elif txt.endswith("M"):
            l3_bytes = int(txt[:-1]) * 1024 * 1024
    rates["cpu_l3_bytes"] = l3_bytes
    return rates


def main():
    root = pathlib.Path(__file__).resolve().parent
    before = gpu_snapshot()
    assert before["compute_cap"] == "7.5" and before["util_pct"] <= 5 and before["mem_free_mib"] >= 1024 and before["temp_c"] < 70, before

    torch.cuda.init()
    _ = torch.empty(1, device="cuda")
    torch.set_num_threads(1)

    rattle_cpu = RattleCpuAndPolicy(root / "librattle_sign4_hybrid.so", threads=6)
    rattle_gpu = RattleGpuModule(root / "sign4_sm75.cubin")
    s_gpu = torch.cuda.Stream()
    s_cpu = torch.cuda.Stream()

    try:
        assert rattle_cpu.fn_snap(4_194_304, 2_299_076, 4096) == 2_297_856
        assert rattle_cpu.fn_select(100, 200, 150) == 0
        assert rattle_cpu.fn_select(200, 100, 150) == 1
        assert rattle_cpu.fn_select(200, 150, 100) == 2

        rates = calibrate_rates(rattle_cpu, rattle_gpu, s_gpu)
        print("CALIBRATED_V4:", json.dumps(rates), flush=True)

        g = torch.Generator().manual_seed(9064)
        sizes = [4096, 262_144, 1_048_576, 4_194_304]
        dtypes = [("float32", torch.float32, 0), ("bfloat16", torch.bfloat16, 1), ("float16", torch.float16, 2)]

        regime1a_cold = []
        regime1b_warm = []
        regime2_h2h = []
        regime3_g2g = []
        policy_agreement = []
        mode_names = {0: "GPU_ONLY", 1: "CPU_ONLY", 2: "HYBRID"}

        for n in sizes:
            align = 4096 if n >= 8192 else 4
            q_ord = torch.randint(0, 256, (n,), dtype=torch.uint8, generator=g)
            q_pin = q_ord.clone().pin_memory()
            q_gpu_full = q_pin.to("cuda")
            torch.cuda.synchronize()
            trials = 11

            for dt_label, dt, kind in dtypes:
                byte_stride = 8 if kind == 0 else 4
                ref_sha = cpu_ref_sha(q_ord, dt)
                dr = rates["by_dtype"][dt_label]
                h2d_ps, d2h_ps = rates["h2d_ps_per_byte"], rates["d2h_ps_per_byte"]
                gpu_ps = dr["gpu_ps"]
                cont_pct = dr["h2h_contention_pct"]
                dram_sh_pct = dr["h2h_dram_shared_pct"]

                out_gpu = torch.empty(2 * n, dtype=dt, device="cuda")
                q_gpu_buf = torch.empty(n, dtype=torch.uint8, device="cuda")
                out_pin = torch.empty(2 * n, dtype=dt, pin_memory=True)

                # ---------- REGIME 1A: Host -> GPU (COLD) ----------
                def run_h2g_cold(arm_name):
                    out = torch.empty(2 * n, device="cuda", dtype=dt)
                    if arm_name == "triton_stock_gpu":
                        qp = q_ord.pin_memory()
                        with torch.cuda.stream(s_gpu):
                            gq = qp.to("cuda", non_blocking=True)
                            launch_triton(gq, out, paired=False)
                        s_gpu.synchronize()
                    elif arm_name == "triton_pair_gpu":
                        qp = q_ord.pin_memory()
                        with torch.cuda.stream(s_gpu):
                            gq = qp.to("cuda", non_blocking=True)
                            launch_triton(gq, out, paired=True)
                        s_gpu.synchronize()
                    elif arm_name == "rattle_gpu_only":
                        qp = q_ord.pin_memory()
                        with torch.cuda.stream(s_gpu):
                            gq = qp.to("cuda", non_blocking=True)
                            rattle_gpu.launch_best(gq, out, s_gpu)
                        s_gpu.synchronize()
                    elif arm_name in ("rattle_cpu_1t", "rattle_cpu_6t"):
                        cp = torch.empty(2 * n, pin_memory=True, dtype=dt)
                        (rattle_cpu.expand_1t if arm_name == "rattle_cpu_1t" else rattle_cpu.expand_mt)(q_ord, cp, kind)
                        with torch.cuda.stream(s_cpu):
                            out.copy_(cp, non_blocking=True)
                        s_cpu.synchronize()
                    else:
                        pct = int(arm_name.split("_")[-1])
                        k = int(rattle_cpu.fn_snap(n, (n * pct) // 100, align))
                        qp = q_ord[k:].pin_memory() if k < n else None
                        if k < n:
                            with torch.cuda.stream(s_gpu):
                                gq = qp.to("cuda", non_blocking=True)
                                rattle_gpu.launch_best(gq, out[2 * k:], s_gpu)
                        if k > 0:
                            cp = torch.empty(2 * k, pin_memory=True, dtype=dt)
                            rattle_cpu.expand_mt(q_ord[:k], cp, kind)
                            with torch.cuda.stream(s_cpu):
                                out[:2 * k].copy_(cp, non_blocking=True)
                        s_gpu.synchronize()
                        s_cpu.synchronize()
                    return out

                arms_1 = ["triton_stock_gpu", "triton_pair_gpu", "rattle_gpu_only", "rattle_cpu_1t", "rattle_cpu_6t", "rattle_hybrid_10", "rattle_hybrid_25", "rattle_hybrid_50", "rattle_hybrid_75"]
                for a in arms_1:
                    out = run_h2g_cold(a)
                    assert hashlib.sha256(out.cpu().view(torch.uint8).numpy().tobytes()).hexdigest() == ref_sha
                    del out
                t1a = {a: [] for a in arms_1}
                for t in range(trials):
                    order = arms_1[t % len(arms_1):] + arms_1[:t % len(arms_1)]
                    if t % 2 == 1:
                        order = list(reversed(order))
                    for a in order:
                        t0 = time.perf_counter()
                        out = run_h2g_cold(a)
                        t1a[a].append((time.perf_counter() - t0) * 1000.0)
                        del out
                m1a = {a: round(statistics.median(t1a[a]), 4) for a in arms_1}
                regime1a_cold.append({"n": n, "dtype": dt_label, "median_ms": m1a, "best_arm": min(arms_1, key=lambda a: m1a[a])})

                # ---------- REGIME 1B: Host -> GPU (WARM) ----------
                def run_h2g_warm(arm_name):
                    if arm_name == "triton_stock_gpu":
                        with torch.cuda.stream(s_gpu):
                            q_gpu_buf.copy_(q_pin, non_blocking=True)
                            launch_triton(q_gpu_buf, out_gpu, paired=False)
                        s_gpu.synchronize()
                    elif arm_name == "triton_pair_gpu":
                        with torch.cuda.stream(s_gpu):
                            q_gpu_buf.copy_(q_pin, non_blocking=True)
                            launch_triton(q_gpu_buf, out_gpu, paired=True)
                        s_gpu.synchronize()
                    elif arm_name == "rattle_gpu_only":
                        with torch.cuda.stream(s_gpu):
                            q_gpu_buf.copy_(q_pin, non_blocking=True)
                            rattle_gpu.launch_best(q_gpu_buf, out_gpu, s_gpu)
                        s_gpu.synchronize()
                    elif arm_name in ("rattle_cpu_1t", "rattle_cpu_6t"):
                        (rattle_cpu.expand_1t if arm_name == "rattle_cpu_1t" else rattle_cpu.expand_mt)(q_pin, out_pin, kind)
                        with torch.cuda.stream(s_cpu):
                            out_gpu.copy_(out_pin, non_blocking=True)
                        s_cpu.synchronize()
                    else:
                        pct = int(arm_name.split("_")[-1])
                        k = int(rattle_cpu.fn_snap(n, (n * pct) // 100, align))
                        if k < n:
                            with torch.cuda.stream(s_gpu):
                                q_gpu_buf[k:].copy_(q_pin[k:], non_blocking=True)
                                rattle_gpu.launch_best(q_gpu_buf[k:], out_gpu[2 * k:], s_gpu)
                        if k > 0:
                            rattle_cpu.expand_mt(q_pin[:k], out_pin[:2 * k], kind)
                            with torch.cuda.stream(s_cpu):
                                out_gpu[:2 * k].copy_(out_pin[:2 * k], non_blocking=True)
                        s_gpu.synchronize()
                        s_cpu.synchronize()

                for a in arms_1:
                    out_gpu.view(torch.uint8).fill_(0xA5)
                    torch.cuda.synchronize()
                    run_h2g_warm(a)
                    assert hashlib.sha256(out_gpu.cpu().view(torch.uint8).numpy().tobytes()).hexdigest() == ref_sha
                t1b = {a: [] for a in arms_1}
                for t in range(trials):
                    order = arms_1[t % len(arms_1):] + arms_1[:t % len(arms_1)]
                    if t % 2 == 1:
                        order = list(reversed(order))
                    for a in order:
                        t0 = time.perf_counter()
                        run_h2g_warm(a)
                        t1b[a].append((time.perf_counter() - t0) * 1000.0)
                m1b = {a: round(statistics.median(t1b[a]), 4) for a in arms_1}
                regime1b_warm.append({"n": n, "dtype": dt_label, "median_ms": m1b, "best_arm": min(arms_1, key=lambda a: m1b[a])})

                # ---------- REGIME 2: Host -> Host (ISOLATED PER-ARM PINNED BUFFERS, NO CROSS-ARM L3 CONTAMINATION!) ----------
                arms_2 = ["rattle_cpu_1t", "rattle_cpu_6t", "rattle_gpu_roundtrip", "rattle_hybrid_opt_1t", "rattle_hybrid_50_1t", "rattle_hybrid_opt_6t", "rattle_hybrid_50_6t"]
                # True working-set L3 fit check against physical CPU L3 cache size (e.g. 32 MiB on Ryzen 5 5600):
                # Note: only the CPU-written arms (~4 buffers) reside in L3; GPU-only DMA bypasses L3.
                ws_cpu_bytes = n * byte_stride * 4
                is_l3 = ws_cpu_bytes <= rates["cpu_l3_bytes"]
                cpu1_ps = dr["cpu_1t_l3_ps"] if is_l3 else dr["cpu_1t_dram_ps"]
                cpu6_ps = dr["cpu_6t_l3_ps"] if is_l3 else dr["cpu_6t_dram_ps"]
                eff_dram_sh = 0 if is_l3 else dram_sh_pct

                gpu_rt_ps = h2d_ps + gpu_ps + byte_stride * d2h_ps
                k_opt_1t = int(rattle_cpu.fn_opt_h2h(n, cpu1_ps, gpu_rt_ps, align))
                k_opt_6t = int(rattle_cpu.fn_opt_h2h(n, cpu6_ps, gpu_rt_ps, align))
                h2h_bufs = {a: torch.empty(2 * n, dtype=dt, pin_memory=True) for a in arms_2}

                def run_h2h(arm_name):
                    op = h2h_bufs[arm_name]
                    if arm_name == "rattle_cpu_1t":
                        rattle_cpu.expand_1t(q_pin, op, kind)
                    elif arm_name == "rattle_cpu_6t":
                        rattle_cpu.expand_mt(q_pin, op, kind)
                    elif arm_name == "rattle_gpu_roundtrip":
                        with torch.cuda.stream(s_gpu):
                            q_gpu_buf.copy_(q_pin, non_blocking=True)
                            rattle_gpu.launch_best(q_gpu_buf, out_gpu, s_gpu)
                            op.copy_(out_gpu, non_blocking=True)
                        s_gpu.synchronize()
                    else:
                        use_mt = arm_name.endswith("_6t")
                        k = k_opt_6t if arm_name == "rattle_hybrid_opt_6t" else (
                            k_opt_1t if arm_name == "rattle_hybrid_opt_1t" else int(rattle_cpu.fn_snap(n, n // 2, align))
                        )
                        if k < n:
                            with torch.cuda.stream(s_gpu):
                                q_gpu_buf[k:].copy_(q_pin[k:], non_blocking=True)
                                rattle_gpu.launch_best(q_gpu_buf[k:], out_gpu[2 * k:], s_gpu)
                                op[2 * k:].copy_(out_gpu[2 * k:], non_blocking=True)
                        if k > 0:
                            (rattle_cpu.expand_mt if use_mt else rattle_cpu.expand_1t)(q_pin[:k], op[:2 * k], kind)
                        s_gpu.synchronize()

                for a in arms_2:
                    h2h_bufs[a].view(torch.uint8).fill_(0x5A)
                    run_h2h(a)
                    assert hashlib.sha256(h2h_bufs[a].view(torch.uint8).numpy().tobytes()).hexdigest() == ref_sha
                t2 = {a: [] for a in arms_2}
                for t in range(trials):
                    order = arms_2[t % len(arms_2):] + arms_2[:t % len(arms_2)]
                    if t % 2 == 1:
                        order = list(reversed(order))
                    for a in order:
                        t0 = time.perf_counter()
                        run_h2h(a)
                        t2[a].append((time.perf_counter() - t0) * 1000.0)
                m2 = {a: round(statistics.median(t2[a]), 4) for a in arms_2}
                del h2h_bufs
                regime2_h2h.append({
                    "n": n, "dtype": dt_label, "align": align, "cache_regime": "L3" if is_l3 else "DRAM",
                    "rattle_k_opt_1t": k_opt_1t, "rattle_k_opt_6t": k_opt_6t,
                    "median_ms": m2,
                    "best_arm_all": min(arms_2, key=lambda a: m2[a]),
                    "best_arm_1t_budget": min(["rattle_cpu_1t", "rattle_gpu_roundtrip", "rattle_hybrid_opt_1t"], key=lambda a: m2[a]),
                    "best_arm_6t_budget": min(["rattle_cpu_6t", "rattle_gpu_roundtrip", "rattle_hybrid_opt_6t"], key=lambda a: m2[a]),
                })

                # ---------- REGIME 3: GPU -> GPU (WARM) ----------
                def run_g2g(arm_name):
                    if arm_name == "rattle_gpu_only":
                        with torch.cuda.stream(s_gpu):
                            rattle_gpu.launch_best(q_gpu_full, out_gpu, s_gpu)
                        s_gpu.synchronize()
                    elif arm_name == "rattle_hybrid_25":
                        k = int(rattle_cpu.fn_snap(n, n // 4, align))
                        if k < n:
                            with torch.cuda.stream(s_gpu):
                                rattle_gpu.launch_best(q_gpu_full[k:], out_gpu[2 * k:], s_gpu)
                        if k > 0:
                            with torch.cuda.stream(s_cpu):
                                q_pin[:k].copy_(q_gpu_full[:k], non_blocking=True)
                            s_cpu.synchronize()
                            rattle_cpu.expand_mt(q_pin[:k], out_pin[:2 * k], kind)
                            with torch.cuda.stream(s_cpu):
                                out_gpu[:2 * k].copy_(out_pin[:2 * k], non_blocking=True)
                        s_gpu.synchronize()
                        s_cpu.synchronize()
                    elif arm_name == "rattle_cpu_roundtrip_6t":
                        with torch.cuda.stream(s_cpu):
                            q_pin.copy_(q_gpu_full, non_blocking=True)
                        s_cpu.synchronize()
                        rattle_cpu.expand_mt(q_pin, out_pin, kind)
                        with torch.cuda.stream(s_cpu):
                            out_gpu.copy_(out_pin, non_blocking=True)
                        s_cpu.synchronize()

                arms_3 = ["rattle_gpu_only", "rattle_hybrid_25", "rattle_cpu_roundtrip_6t"]
                for a in arms_3:
                    out_gpu.view(torch.uint8).fill_(0x33)
                    torch.cuda.synchronize()
                    run_g2g(a)
                    assert hashlib.sha256(out_gpu.cpu().view(torch.uint8).numpy().tobytes()).hexdigest() == ref_sha
                t3 = {a: [] for a in arms_3}
                for t in range(trials):
                    order = arms_3[t % len(arms_3):] + arms_3[:t % len(arms_3)]
                    for a in order:
                        t0 = time.perf_counter()
                        run_g2g(a)
                        t3[a].append((time.perf_counter() - t0) * 1000.0)
                m3 = {a: round(statistics.median(t3[a]), 4) for a in arms_3}
                regime3_g2g.append({"n": n, "dtype": dt_label, "median_ms": m3, "best_arm": min(arms_3, key=lambda a: m3[a])})

                # ---------- RATTLE V4 PROVED POLICY VALIDATION ----------
                h2d_ov = rates["h2d_only_overhead_ps"]
                gpu_ov = rates["gpu_h2g_overhead_ps"]
                rt_ov = rates["gpu_rt_overhead_ps"]
                hyb_ov = rt_ov + 15_000_000

                # 1) Host -> GPU (warm)
                cg = int(rattle_cpu.fn_cost_gpu(n, byte_stride, h2d_ps, gpu_ps, d2h_ps, gpu_ov, 0, 1))
                cc = int(rattle_cpu.fn_cost_cpu(n, byte_stride, cpu6_ps, h2d_ps, d2h_ps, h2d_ov, 0, 1))
                ch = min(
                    int(rattle_cpu.fn_cost_h2g(n, int(rattle_cpu.fn_snap(n, (n * p) // 100, align)), byte_stride, cpu6_ps, gpu_ps, h2d_ps, hyb_ov))
                    for p in (10, 25, 50, 75)
                )
                pred_h2g = mode_names[int(rattle_cpu.fn_select(cg, cc, ch))]
                emp_h2g = min([
                    ("GPU_ONLY", m1b["rattle_gpu_only"]),
                    ("CPU_ONLY", m1b["rattle_cpu_6t"]),
                    ("HYBRID", min(m1b[f"rattle_hybrid_{p}"] for p in (10, 25, 50, 75))),
                ], key=lambda x: x[1])[0]
                policy_agreement.append({"regime": "host_to_gpu_warm", "n": n, "dtype": dt_label, "rattle_pred": pred_h2g, "empirical": emp_h2g, "match": pred_h2g == emp_h2g})

                # 2) Host -> Host (1T & 6T budgets)
                for tag, cps, kopt, c_arm, h_arm in (
                    ("host_to_host_1t", cpu1_ps, k_opt_1t, "rattle_cpu_1t", "rattle_hybrid_opt_1t"),
                    ("host_to_host_6t", cpu6_ps, k_opt_6t, "rattle_cpu_6t", "rattle_hybrid_opt_6t"),
                ):
                    cg2 = int(rattle_cpu.fn_cost_gpu(n, byte_stride, h2d_ps, gpu_ps, d2h_ps, rt_ov, 0, 0))
                    cc2 = int(rattle_cpu.fn_cost_cpu(n, byte_stride, cps, h2d_ps, d2h_ps, 2_000_000, 0, 0))
                    ch2 = int(rattle_cpu.fn_cost_h2h(n, kopt, byte_stride, cps, gpu_ps, h2d_ps, d2h_ps, cont_pct, eff_dram_sh, hyb_ov))
                    pred2 = mode_names[int(rattle_cpu.fn_select(cg2, cc2, ch2))]
                    emp2 = min([("GPU_ONLY", m2["rattle_gpu_roundtrip"]), ("CPU_ONLY", m2[c_arm]), ("HYBRID", m2[h_arm])], key=lambda x: x[1])[0]
                    policy_agreement.append({"regime": tag, "n": n, "dtype": dt_label, "rattle_pred": pred2, "empirical": emp2, "match": pred2 == emp2})

                # 3) GPU -> GPU
                cg3 = int(rattle_cpu.fn_cost_gpu(n, byte_stride, h2d_ps, gpu_ps, d2h_ps, gpu_ov, 1, 1))
                cc3 = int(rattle_cpu.fn_cost_cpu(n, byte_stride, cpu6_ps, h2d_ps, d2h_ps, rt_ov, 1, 1))
                ch3 = cg3 + (n // 4) * (d2h_ps + cpu6_ps + byte_stride * h2d_ps)
                pred3 = mode_names[int(rattle_cpu.fn_select(cg3, cc3, ch3))]
                emp3 = min([("GPU_ONLY", m3["rattle_gpu_only"]), ("CPU_ONLY", m3["rattle_cpu_roundtrip_6t"]), ("HYBRID", m3["rattle_hybrid_25"])], key=lambda x: x[1])[0]
                policy_agreement.append({"regime": "gpu_to_gpu_warm", "n": n, "dtype": dt_label, "rattle_pred": pred3, "empirical": emp3, "match": pred3 == emp3})

                print(
                    f"n={n:7d} {dt_label:8s} ({'L3  ' if is_l3 else 'DRAM'}) | "
                    f"H2G: gpu={m1b['rattle_gpu_only']:.3f} cpu6={m1b['rattle_cpu_6t']:.3f} hyb10={m1b['rattle_hybrid_10']:.3f} | "
                    f"H2H: cpu1={m2['rattle_cpu_1t']:.3f} hyb1t={m2['rattle_hybrid_opt_1t']:.3f} cpu6={m2['rattle_cpu_6t']:.3f} hyb6t={m2['rattle_hybrid_opt_6t']:.3f} gpuRT={m2['rattle_gpu_roundtrip']:.3f} | "
                    f"G2G: gpu={m3['rattle_gpu_only']:.3f} hyb25={m3['rattle_hybrid_25']:.3f}",
                    flush=True,
                )
                del out_gpu, q_gpu_buf, out_pin
            del q_ord, q_pin, q_gpu_full
            torch.cuda.empty_cache()

        matches = sum(1 for x in policy_agreement if x["match"])
        total_p = len(policy_agreement)
        after = gpu_snapshot()
        receipt = {
            "schema": "rattle.sign4_hybrid_sm75_qualification.v4",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "hardware_before": before,
            "hardware_after": after,
            "rattle_dso_sha256": rattle_cpu.dso_sha256,
            "rattle_cubin_sha256": rattle_gpu.cubin_sha256,
            "calibrated_rates": rates,
            "regime1a_host_to_gpu_cold": regime1a_cold,
            "regime1b_host_to_gpu_warm": regime1b_warm,
            "regime2_host_to_host_warm_isolated": regime2_h2h,
            "regime3_gpu_to_gpu_warm": regime3_g2g,
            "rattle_policy_validation": {
                "matches": matches,
                "total": total_p,
                "accuracy": round(matches / total_p, 4),
                "details": policy_agreement,
            },
        }
        out_path = root / "hybrid_qualification_receipt.json"
        out_path.write_text(json.dumps(receipt, indent=2))
        print(f"POLICY_AGREEMENT_V4 {matches}/{total_p} ({100.0*matches/total_p:.1f}%)", flush=True)
        for d in policy_agreement:
            if not d["match"]:
                print("MISMATCH_V4:", d, flush=True)
        print("HYBRID_QUALIFICATION_V4_COMPLETE", hashlib.sha256(out_path.read_bytes()).hexdigest(), flush=True)
    finally:
        rattle_gpu.close()
        rattle_cpu.close()


if __name__ == "__main__":
    main()
