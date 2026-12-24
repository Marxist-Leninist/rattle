#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Matched Turing sm_75 hardware qualification & benchmark for Rattle packed-sign4 GPU kernels.

Compares:
  1. triton_baseline4  (stock 1-weight/lane Triton kernel, BLOCK=4096)
  2. triton_paired4    (staged 1-byte/lane Triton kernel, BLOCK=2048)
  3. rattle_byte1      (Rattle typed-IR PTX, 1 byte/thread, zero Inst::Raw)
  4. rattle_vec2       (FP32 only: 2 bytes via ld.global.u16 -> 4 FP32 weights via 1x STG.E.128)
  5. rattle_vec4       (4 bytes via ld.global.u32 -> 8 weights via 1x/2x STG.E.128)
  6. rattle_vec8       (8 bytes via ld.global.v2.u32 -> 16 weights via 2x/4x STG.E.128)
  7. rattle_vec8_cs    (8 bytes via ld.global.v2.u32 -> 16 weights via streaming STG.E.EF.128)

Plus a matched-traffic device-to-device copy (`cudaMemcpy` D2D) hardware bandwidth ceiling reference.
"""
import ctypes as C
import hashlib
import json
import pathlib
import re
import statistics
import subprocess
import time
import torch
import triton
import triton.language as tl

MAX_N_BYTES = 134_217_728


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


def host_guard(q: torch.Tensor, out: torch.Tensor, src_align: int = 1, dst_align: int = 4) -> tuple[int, int]:
    if not (q.is_cuda and out.is_cuda and q.device == out.device):
        raise ValueError("tensors must reside on the same CUDA device")
    if not (q.is_contiguous() and out.is_contiguous()):
        raise ValueError("tensors must be contiguous")
    if q.dtype != torch.uint8 or q.ndim != 1 or out.ndim != 1:
        raise ValueError("expected 1D uint8 src and 1D dst")
    n = q.numel()
    if n <= 0 or n > MAX_N_BYTES:
        raise ValueError(f"n={n} outside [1, {MAX_N_BYTES}]")
    if out.numel() != 2 * n:
        raise ValueError(f"out.numel()={out.numel()} != 2*n={2*n}")
    if out.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise ValueError(f"unsupported dst dtype {out.dtype}")
    byte_stride = 2 * out.element_size()
    out_bytes = n * byte_stride
    sp, dp = q.data_ptr(), out.data_ptr()
    if sp == 0 or dp == 0:
        raise ValueError("null device pointer")
    if not (sp + n <= dp or dp + out_bytes <= sp):
        raise ValueError("src and dst buffers overlap")
    if sp % src_align != 0 or dp % dst_align != 0:
        raise ValueError(f"misaligned pointers src%{src_align}={sp%src_align} dst%{dst_align}={dp%dst_align}")
    return n, byte_stride


def launch_triton(q: torch.Tensor, out: torch.Tensor, paired: bool):
    byte_stride = 2 * out.element_size()
    host_guard(q, out, src_align=1, dst_align=byte_stride if paired else out.element_size())
    kind = {torch.float32: 0, torch.bfloat16: 1, torch.float16: 2}[out.dtype]
    if paired:
        dst = out.view(torch.int64 if kind == 0 else torch.int32)
        paired4[(triton.cdiv(q.numel(), 2048),)](q, dst, q.numel(), KIND=kind, BLOCK=2048)
    else:
        baseline4[(triton.cdiv(out.numel(), 4096),)](q, out, out.numel(), BLOCK=4096)


class RattleSign4Module:
    def __init__(self, cubin_path: pathlib.Path):
        self.cuda = C.CDLL("libcuda.so.1")
        self.cubin_bytes = cubin_path.read_bytes()
        self.cubin_sha256 = hashlib.sha256(self.cubin_bytes).hexdigest()
        self.mod = C.c_void_p()
        self._call("cuModuleLoadData", [C.POINTER(C.c_void_p), C.c_void_p], C.byref(self.mod), C.create_string_buffer(self.cubin_bytes))
        self.funcs = {}
        specs = [
            ("byte1", "f32"), ("byte1", "bf16"), ("byte1", "f16"),
            ("vec2", "f32"),
            ("vec4", "f32"), ("vec4", "bf16"), ("vec4", "f16"),
            ("vec8", "f32"), ("vec8", "bf16"), ("vec8", "f16"),
            ("vec8_cs", "f32"), ("vec8_cs", "bf16"), ("vec8_cs", "f16"),
        ]
        for mode, dt_name in specs:
            kname = f"rattle_sign4_{mode}_{dt_name}"
            fn = C.c_void_p()
            self._call(
                "cuModuleGetFunction",
                [C.POINTER(C.c_void_p), C.c_void_p, C.c_char_p],
                C.byref(fn),
                self.mod,
                kname.encode("ascii"),
            )
            self.funcs[(mode, dt_name)] = fn

    def _call(self, name, argtypes, *args):
        f = getattr(self.cuda, name)
        f.argtypes = argtypes
        f.restype = C.c_int
        rc = f(*args)
        if rc != 0:
            raise RuntimeError(f"{name} failed with CUDA driver rc={rc}")

    def _launch_raw(self, fn, src_ptr: int, dst_ptr: int, count: int, stream_ptr: int):
        grid_x = (count + 255) // 256
        a_src = C.c_uint64(src_ptr)
        a_dst = C.c_uint64(dst_ptr)
        a_n = C.c_uint32(count)
        params = (C.c_void_p * 3)(C.addressof(a_src), C.addressof(a_dst), C.addressof(a_n))
        self._call(
            "cuLaunchKernel",
            [
                C.c_void_p,
                C.c_uint, C.c_uint, C.c_uint,
                C.c_uint, C.c_uint, C.c_uint,
                C.c_uint, C.c_void_p,
                C.POINTER(C.c_void_p), C.POINTER(C.c_void_p),
            ],
            fn,
            grid_x, 1, 1,
            256, 1, 1,
            0, C.c_void_p(stream_ptr),
            params, None,
        )

    def launch(self, q: torch.Tensor, out: torch.Tensor, mode: str, allow_fallback: bool = True):
        n, byte_stride = host_guard(q, out, src_align=1, dst_align=2 * out.element_size())
        dt_name = {torch.float32: "f32", torch.bfloat16: "bf16", torch.float16: "f16"}[out.dtype]
        if mode == "auto":
            mode = "vec2" if dt_name == "f32" else "vec4"
        width = {"byte1": 1, "vec2": 2, "vec4": 4, "vec8": 8, "vec8_cs": 8}[mode]
        req_dst_align = 16 if width >= 2 else byte_stride
        sp, dp = q.data_ptr(), out.data_ptr()
        stream = torch.cuda.current_stream().cuda_stream
        if width > 1 and (sp % width != 0 or dp % req_dst_align != 0):
            if not allow_fallback:
                host_guard(q, out, src_align=width, dst_align=req_dst_align)
            self._launch_raw(self.funcs[("byte1", dt_name)], sp, dp, n, stream)
            return
        n_vec = n // width
        n_tail = n % width
        if n_vec > 0:
            self._launch_raw(self.funcs[(mode, dt_name)], sp, dp, n_vec, stream)
        if n_tail > 0:
            tail_src = sp + n_vec * width
            tail_dst = dp + n_vec * width * byte_stride
            self._launch_raw(self.funcs[("byte1", dt_name)], tail_src, tail_dst, n_tail, stream)

    def close(self):
        if self.mod.value:
            self._call("cuModuleUnload", [C.c_void_p], self.mod)
            self.mod = C.c_void_p()


def gpu_snapshot() -> dict:
    row = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,compute_cap,utilization.gpu,memory.used,memory.free,temperature.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=5,
    ).strip().splitlines()
    assert len(row) == 1, f"expected 1 GPU, got {row}"
    name, cc, util, used, free, temp = [x.strip() for x in row[0].split(",")]
    return dict(
        name=name,
        compute_cap=cc,
        util_pct=int(util),
        mem_used_mib=int(used),
        mem_free_mib=int(free),
        temp_c=int(temp),
    )


def gpu_admission() -> dict:
    snap = gpu_snapshot()
    assert snap["compute_cap"] == "7.5", f"expected sm_75, got {snap['compute_cap']}"
    assert snap["util_pct"] <= 5, f"GPU busy: {snap['util_pct']}%"
    assert snap["mem_free_mib"] >= 1024, f"insufficient free VRAM: {snap['mem_free_mib']} MiB"
    assert snap["temp_c"] < 70, f"GPU too warm: {snap['temp_c']} C"
    return snap


def cpu_ref(q_cpu: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    p = q_cpu.to(torch.int32)
    bits = ((p[:, None] >> torch.tensor([0, 4], dtype=torch.int32)) & 15).reshape(-1)
    return torch.where(bits >= 8, 1.0, -1.0).to(dt)


def measure_d2d_memcpy_ceiling_gbs(num_bytes: int = 33_554_432) -> dict:
    """Measure practical device-to-device memcpy ceiling (reads + writes = 2 * num_bytes)."""
    a = torch.empty(num_bytes, dtype=torch.uint8, device="cuda")
    b = torch.empty(num_bytes, dtype=torch.uint8, device="cuda")
    a.fill_(0x3C)
    for _ in range(5):
        b.copy_(a)
    torch.cuda.synchronize()
    times = []
    for _ in range(15):
        st = torch.cuda.Event(enable_timing=True)
        en = torch.cuda.Event(enable_timing=True)
        st.record()
        for _ in range(10):
            b.copy_(a)
        en.record()
        en.synchronize()
        times.append(st.elapsed_time(en) / 10.0)
    med_ms = statistics.median(times)
    gbs = (2 * num_bytes) / (med_ms * 1e6)
    del a, b
    torch.cuda.empty_cache()
    return {"copy_bytes": num_bytes, "total_traffic_bytes": 2 * num_bytes, "median_ms": round(med_ms, 6), "eff_bw_gbs": round(gbs, 2)}


def run_negative_guard_tests(mod: RattleSign4Module):
    q = torch.arange(16, dtype=torch.uint8, device="cuda")
    out = torch.empty(32, dtype=torch.bfloat16, device="cuda")
    checks = []

    def expect_err(label, fn):
        try:
            fn()
        except ValueError as e:
            checks.append({"case": label, "rejected": True, "error": str(e)})
            return
        raise AssertionError(f"negative guard test {label} unexpectedly succeeded!")

    expect_err("empty_input", lambda: mod.launch(q[:0], out[:0], "vec8"))
    expect_err("wrong_out_len", lambda: mod.launch(q, out[:30], "vec8"))
    expect_err("wrong_dtype", lambda: mod.launch(q, torch.empty(32, dtype=torch.int32, device="cuda"), "vec8"))
    expect_err("cpu_tensor", lambda: mod.launch(q.cpu(), out, "vec8"))
    shared = torch.empty(128, dtype=torch.uint8, device="cuda")
    expect_err("overlap_same_base", lambda: mod.launch(shared[:16], shared[:64].view(torch.bfloat16), "vec4"))
    expect_err("overlap_partial", lambda: mod.launch(shared[32:48], shared[16:80].view(torch.bfloat16), "vec4"))
    expect_err("misaligned_vec8_strict", lambda: mod.launch(q[1:17], out, "vec8", allow_fallback=False))
    expect_err("misaligned_vec2_f32_strict", lambda: mod.launch(q[1:17], torch.empty(32, dtype=torch.float32, device="cuda"), "vec2", allow_fallback=False))
    return checks


def main():
    root = pathlib.Path(__file__).resolve().parent
    before = gpu_admission()
    torch.cuda.init()
    _ = torch.empty(1, device="cuda")
    mod = RattleSign4Module(root / "sign4_sm75.cubin")

    try:
        guard_checks = run_negative_guard_tests(mod)
        d2d_ceiling = measure_d2d_memcpy_ceiling_gbs(33_554_432)
        print(f"D2D memcpy ceiling (32 MiB copy = 64 MiB traffic): {d2d_ceiling['median_ms']:.4f} ms -> {d2d_ceiling['eff_bw_gbs']:.2f} GB/s", flush=True)

        dtypes = [
            ("float32", torch.float32),
            ("bfloat16", torch.bfloat16),
            ("float16", torch.float16),
        ]

        def arms_for(dt_label: str) -> list[str]:
            if dt_label == "float32":
                return ["triton_baseline4", "triton_paired4", "rattle_byte1", "rattle_vec2", "rattle_vec4", "rattle_vec8", "rattle_vec8_cs"]
            return ["triton_baseline4", "triton_paired4", "rattle_byte1", "rattle_vec4", "rattle_vec8", "rattle_vec8_cs"]

        def run_arm(arm: str, q: torch.Tensor, out: torch.Tensor):
            if arm == "triton_baseline4":
                launch_triton(q, out, paired=False)
            elif arm == "triton_paired4":
                launch_triton(q, out, paired=True)
            else:
                mod.launch(q, out, arm.removeprefix("rattle_"))

        # 1. Exhaustive bit-exact parity tests (all 256 byte values + odd tails + misaligned slice)
        parity_results = []
        edge_sizes = [1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 255, 256, 257, 4097]
        g = torch.Generator().manual_seed(20261224)
        for n in edge_sizes:
            q_cpu = torch.arange(256, dtype=torch.uint8) if n == 256 else torch.randint(0, 256, (n,), dtype=torch.uint8, generator=g)
            q_gpu = q_cpu.cuda()
            for dt_label, dt in dtypes:
                ref_u8 = cpu_ref(q_cpu, dt).view(torch.uint8)
                for arm in arms_for(dt_label):
                    out = torch.empty(2 * n, dtype=dt, device="cuda")
                    out.view(torch.uint8).fill_(0xA5)
                    run_arm(arm, q_gpu, out)
                    torch.cuda.synchronize()
                    got_u8 = out.cpu().view(torch.uint8)
                    assert torch.equal(got_u8, ref_u8), f"PARITY MISMATCH arm={arm} n={n} dt={dt_label}"
            parity_results.append({"n": n, "all_3_dtypes_all_arms_exact": True})

        # Misaligned src slice (src_ptr % 4 == 1) fallback parity across all Rattle arms
        q_raw = torch.randint(0, 256, (300,), dtype=torch.uint8, generator=g).cuda()
        q_mis = q_raw[1:258]
        assert q_mis.data_ptr() % 4 == 1
        for dt_label, dt in dtypes:
            ref_u8 = cpu_ref(q_mis.cpu(), dt).view(torch.uint8)
            rattle_arms = [a for a in arms_for(dt_label) if a.startswith("rattle_")]
            for arm in rattle_arms:
                out = torch.empty(2 * q_mis.numel(), dtype=dt, device="cuda")
                out.view(torch.uint8).fill_(0x5A)
                run_arm(arm, q_mis, out)
                torch.cuda.synchronize()
                assert torch.equal(out.cpu().view(torch.uint8), ref_u8), f"MISALIGNED MISMATCH {arm} {dt_label}"
        parity_results.append({"case": "misaligned_src_ptr_mod4_eq_1_n257", "all_3_dtypes_rattle_fallback_exact": True})

        # 2. Large-shape parity + interleaved rotated CUDA Event benchmark
        bench_rows = []
        bench_sizes = [4096, 1_048_576, 4_194_304, 16_777_216]
        for n in bench_sizes:
            q_cpu = torch.randint(0, 256, (n,), dtype=torch.uint8, generator=g)
            q_gpu = q_cpu.cuda()
            repeats = 50 if n <= 1_048_576 else (20 if n <= 4_194_304 else 10)
            trials = 15
            for dt_label, dt in dtypes:
                arms = arms_for(dt_label)
                byte_stride = 2 * torch.empty((), dtype=dt).element_size()
                total_bytes = n + n * byte_stride
                out = torch.empty(2 * n, dtype=dt, device="cuda")
                ref_u8 = cpu_ref(q_cpu, dt).view(torch.uint8)
                ref_sha = hashlib.sha256(ref_u8.numpy().tobytes()).hexdigest()
                del ref_u8

                for arm in arms:
                    out.view(torch.uint8).fill_(0x5A)
                    run_arm(arm, q_gpu, out)
                    torch.cuda.synchronize()
                    got_sha = hashlib.sha256(out.cpu().view(torch.uint8).numpy().tobytes()).hexdigest()
                    assert got_sha == ref_sha, f"LARGE PARITY MISMATCH n={n} dt={dt_label} arm={arm}"
                    for _ in range(3):
                        run_arm(arm, q_gpu, out)
                torch.cuda.synchronize()

                timings = {arm: [] for arm in arms}
                for t in range(trials):
                    rot = t % len(arms)
                    order = arms[rot:] + arms[:rot]
                    if t % 2 == 1:
                        order = list(reversed(order))
                    for arm in order:
                        st = torch.cuda.Event(enable_timing=True)
                        en = torch.cuda.Event(enable_timing=True)
                        st.record()
                        for _ in range(repeats):
                            run_arm(arm, q_gpu, out)
                        en.record()
                        en.synchronize()
                        timings[arm].append(st.elapsed_time(en) / repeats)

                med = {arm: statistics.median(timings[arm]) for arm in arms}
                iqr = {
                    arm: (statistics.quantiles(timings[arm], n=4)[2] - statistics.quantiles(timings[arm], n=4)[0])
                    for arm in arms
                }
                bw_gbs = {arm: (total_bytes / (med[arm] * 1e6)) for arm in arms}
                base_ms = med["triton_baseline4"]
                pair_ms = med["triton_paired4"]
                best_arm = min(arms, key=lambda a: med[a])
                pct_d2d = round(100.0 * bw_gbs[best_arm] / d2d_ceiling["eff_bw_gbs"], 2)
                row = {
                    "n_bytes": n,
                    "n_weights": 2 * n,
                    "dtype": dt_label,
                    "total_traffic_bytes": total_bytes,
                    "output_sha256": ref_sha,
                    "trials": trials,
                    "repeats_per_trial": repeats,
                    "median_ms": {a: round(med[a], 6) for a in arms},
                    "iqr_ms": {a: round(iqr[a], 6) for a in arms},
                    "eff_bw_gbs": {a: round(bw_gbs[a], 2) for a in arms},
                    "speedup_vs_triton_baseline4": {a: round(base_ms / med[a], 4) for a in arms},
                    "speedup_vs_triton_paired4": {a: round(pair_ms / med[a], 4) for a in arms},
                    "best_arm": best_arm,
                    "best_ms": round(med[best_arm], 6),
                    "best_bw_gbs": round(bw_gbs[best_arm], 2),
                    "best_pct_of_d2d_memcpy": pct_d2d,
                }
                bench_rows.append(row)
                v2_str = f" v2={med['rattle_vec2']:.4f}ms" if "rattle_vec2" in med else ""
                print(
                    f"n={n:8d} ({2*n:8d}w) {dt_label:8s} | "
                    f"base={med['triton_baseline4']:.4f}ms pair={med['triton_paired4']:.4f}ms "
                    f"b1={med['rattle_byte1']:.4f}ms{v2_str} v4={med['rattle_vec4']:.4f}ms "
                    f"v8={med['rattle_vec8']:.4f}ms v8cs={med['rattle_vec8_cs']:.4f}ms | "
                    f"best={best_arm} ({base_ms/med[best_arm]:.2f}x base, {pair_ms/med[best_arm]:.2f}x pair, {bw_gbs[best_arm]:.1f} GB/s = {pct_d2d:.1f}% D2D)",
                    flush=True,
                )
                del out
            del q_gpu, q_cpu
            torch.cuda.empty_cache()

        # 3. Inspect Triton compiled cubin SASS vs Rattle compiled cubin SASS
        triton_sass_summary = {}
        q_s = torch.arange(256, dtype=torch.uint8, device="cuda")
        for dt_label, dt in dtypes:
            out_s = torch.empty(512, dtype=dt, device="cuda")
            kind = {torch.float32: 0, torch.bfloat16: 1, torch.float16: 2}[dt]
            k_base = baseline4[(1,)](q_s, out_s, 512, BLOCK=4096)
            dst_s = out_s.view(torch.int64 if kind == 0 else torch.int32)
            k_pair = paired4[(1,)](q_s, dst_s, 256, KIND=kind, BLOCK=2048)
            for tag, compiled in ((f"triton_baseline4_{dt_label}", k_base), (f"triton_paired4_{dt_label}", k_pair)):
                cubin = compiled.asm.get("cubin")
                if cubin:
                    cpath = root / f"{tag}.cubin"
                    cpath.write_bytes(cubin)
                    sass = subprocess.check_output(["/usr/local/cuda/bin/cuobjdump", "--dump-sass", str(cpath)], text=True)
                    insts = re.findall(r"/\*[0-9a-f]+\*/\s+([^;]+);", sass)
                    opcodes = [x.strip().split()[0] if not x.strip().startswith("@") else x.strip().split()[1] for x in insts]
                    triton_sass_summary[tag] = {
                        "total_sass": len(insts),
                        "ldg_count": sum(1 for o in opcodes if "LDG" in o),
                        "stg_count": sum(1 for o in opcodes if "STG" in o),
                        "ldg_ops": sorted(set(o for o in opcodes if "LDG" in o)),
                        "stg_ops": sorted(set(o for o in opcodes if "STG" in o)),
                        "n_regs": getattr(compiled, "n_regs", None),
                        "n_spills": getattr(compiled, "n_spills", None),
                    }

        rattle_sass_summary = {}
        rattle_sass = subprocess.check_output(["/usr/local/cuda/bin/cuobjdump", "--dump-sass", str(root / "sign4_sm75.cubin")], text=True)
        for block in re.split(r"(?=Function : )", rattle_sass):
            if not block.startswith("Function : "):
                continue
            kname = block.splitlines()[0].split("Function : ")[1].strip()
            insts = re.findall(r"/\*[0-9a-f]+\*/\s+([^;]+);", block)
            opcodes = [x.strip().split()[0] if not x.strip().startswith("@") else x.strip().split()[1] for x in insts]
            weights = 2 if "byte1" in kname else (4 if "vec2" in kname else (8 if "vec4" in kname else 16))
            rattle_sass_summary[kname] = {
                "total_sass": len(insts),
                "weights_per_thread": weights,
                "sass_per_weight": round(len(insts) / weights, 3),
                "lop3_count": sum(1 for o in opcodes if o.startswith("LOP3")),
                "ldg_ops": [o for o in opcodes if "LDG" in o],
                "stg_ops": [o for o in opcodes if "STG" in o],
            }

        torch.cuda.synchronize()
        after = gpu_snapshot()
        report = {
            "schema": "rattle.sign4_gpu_sm75_qualification.v1",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "hardware_before": before,
            "hardware_after": after,
            "d2d_memcpy_ceiling": d2d_ceiling,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "triton_version": triton.__version__,
            "cubin_sha256": mod.cubin_sha256,
            "negative_guard_tests": guard_checks,
            "parity_tests": parity_results,
            "benchmarks": bench_rows,
            "rattle_sass_summary": rattle_sass_summary,
            "triton_sass_summary": triton_sass_summary,
        }
        out_path = root / "gpu_qualification_receipt.json"
        out_path.write_text(json.dumps(report, indent=2))
        print("TRITON_SASS:", json.dumps(triton_sass_summary), flush=True)
        print("GPU_QUALIFICATION_COMPLETE", hashlib.sha256(out_path.read_bytes()).hexdigest(), flush=True)
    finally:
        mod.close()


if __name__ == "__main__":
    main()
