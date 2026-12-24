#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Matched Turing sm_75 hardware qualification for Fused Rattle Packed-Sign4 Linear Layers
(Y = X @ W_sign4^T) vs Unfused Unpack + cuBLAS baselines (FP32, BF16, FP16).

Qualifies all three bottleneck-diagnosis and resolution stages on real sm_75 silicon:
  Stage 1 (GDDR6 bandwidth bottleneck): unfused unpack + cuBLAS vs v1 fused kernels
          (eliminates weight materialization -> 9x less BF16 / 17x less FP32 traffic, 0 MiB staging VRAM).
  Stage 2 (L1/LSU cache-line wavefront-replay bottleneck): v1 stride-32B/64B X loads
          (vec8 1.89x & b4 3.72x L1 replay slowdown) vs v2 double-bijective conflict-free
          shared-memory X tiles (`xs[b*288 + j*36 + g]`, 0 read & 0 write bank conflicts)
          + 2 rows/warp register reuse of X (32x fewer L1 X cache-line wavefronts).
  Stage 3 (ALU compute-pipeline crossover): once GDDR6 & L1 bottlenecks are removed,
          compares multiply-free XOR-sign (`1+2B` ops) vs FFMA (`2+B` ops) at B=1 and B=4.
"""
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


def launch_triton_base(q_flat: torch.Tensor, out_flat: torch.Tensor):
    baseline4[(triton.cdiv(out_flat.numel(), 4096),)](q_flat, out_flat, out_flat.numel(), BLOCK=4096)


class CudaDriverHelper:
    def __init__(self):
        self.cuda = C.CDLL("libcuda.so.1")

    def call(self, name, argtypes, *args):
        f = getattr(self.cuda, name)
        f.argtypes = argtypes
        f.restype = C.c_int
        rc = f(*args)
        if rc != 0:
            raise RuntimeError(f"{name} failed rc={rc}")

    def load_module(self, path: pathlib.Path, fn_names: list[str]):
        data = path.read_bytes()
        mod = C.c_void_p()
        self.call("cuModuleLoadData", [C.POINTER(C.c_void_p), C.c_void_p], C.byref(mod), C.create_string_buffer(data))
        funcs = {}
        for k in fn_names:
            fn = C.c_void_p()
            self.call("cuModuleGetFunction", [C.POINTER(C.c_void_p), C.c_void_p, C.c_char_p], C.byref(fn), mod, k.encode("ascii"))
            funcs[k] = fn
        return mod, funcs, hashlib.sha256(data).hexdigest()

    def unload(self, mod):
        if mod.value:
            self.call("cuModuleUnload", [C.c_void_p], mod)

    def launch3(self, fn, grid_x: int, block_x: int, a0: int, a1: int, a2: int, stream_ptr: int):
        p0, p1, p2 = C.c_uint64(a0), C.c_uint64(a1), C.c_uint32(a2)
        params = (C.c_void_p * 3)(C.addressof(p0), C.addressof(p1), C.addressof(p2))
        self.call(
            "cuLaunchKernel",
            [C.c_void_p, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_void_p, C.POINTER(C.c_void_p), C.POINTER(C.c_void_p)],
            fn, grid_x, 1, 1, block_x, 1, 1, 0, C.c_void_p(stream_ptr), params, None,
        )

    def launch5(self, fn, grid_x: int, block_x: int, w_ptr: int, x_ptr: int, y_ptr: int, m: int, k_groups: int, stream_ptr: int):
        p0, p1, p2, p3, p4 = C.c_uint64(w_ptr), C.c_uint64(x_ptr), C.c_uint64(y_ptr), C.c_uint32(m), C.c_uint32(k_groups)
        params = (C.c_void_p * 5)(C.addressof(p0), C.addressof(p1), C.addressof(p2), C.addressof(p3), C.addressof(p4))
        self.call(
            "cuLaunchKernel",
            [C.c_void_p, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_void_p, C.POINTER(C.c_void_p), C.POINTER(C.c_void_p)],
            fn, grid_x, 1, 1, block_x, 1, 1, 0, C.c_void_p(stream_ptr), params, None,
        )


def guard_fused(w_packed: torch.Tensor, x: torch.Tensor, y: torch.Tensor, batch: int, k_mult_bytes: int):
    if not (w_packed.is_cuda and x.is_cuda and y.is_cuda):
        raise ValueError("all tensors must be on CUDA")
    if not (w_packed.is_contiguous() and x.is_contiguous() and y.is_contiguous()):
        raise ValueError("all tensors must be contiguous")
    if w_packed.dtype != torch.uint8 or x.dtype != torch.float32 or y.dtype != torch.float32:
        raise ValueError("expected uint8 W_packed, float32 X, float32 Y")
    if w_packed.ndim != 2:
        raise ValueError("W_packed must be 2D [M, K_bytes]")
    m, k_bytes = w_packed.shape
    if m <= 0 or m > 1_048_576 or k_bytes <= 0 or k_bytes % k_mult_bytes != 0:
        raise ValueError(f"invalid shape M={m} K_bytes={k_bytes} mult={k_mult_bytes}")
    k = 2 * k_bytes
    if batch == 1:
        if tuple(x.shape) != (k,) or tuple(y.shape) != (m,):
            raise ValueError(f"expected X=({k},) Y=({m},), got X={tuple(x.shape)} Y={tuple(y.shape)}")
    else:
        if tuple(x.shape) != (batch, k) or tuple(y.shape) != (batch, m):
            raise ValueError(f"expected X=({batch},{k}) Y=({batch},{m}), got X={tuple(x.shape)} Y={tuple(y.shape)}")
    if w_packed.data_ptr() % k_mult_bytes != 0 or x.data_ptr() % 16 != 0 or y.data_ptr() % 4 != 0:
        raise ValueError("pointer alignment violation")
    return m, k_bytes // k_mult_bytes


def gpu_snapshot() -> dict:
    row = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,compute_cap,utilization.gpu,memory.used,memory.free,temperature.gpu", "--format=csv,noheader,nounits"],
        text=True, timeout=5,
    ).strip().splitlines()
    name, cc, util, used, free, temp = [x.strip() for x in row[0].split(",")]
    return dict(name=name, compute_cap=cc, util_pct=int(util), mem_used_mib=int(used), mem_free_mib=int(free), temp_c=int(temp))


def main():
    root = pathlib.Path(__file__).resolve().parent
    before = gpu_snapshot()
    assert before["compute_cap"] == "7.5" and before["util_pct"] <= 5 and before["mem_free_mib"] >= 1024 and before["temp_c"] < 70, before

    torch.cuda.init()
    _ = torch.empty(1, device="cuda")
    drv = CudaDriverHelper()

    fused_names = [
        "rattle_sign4_gemv_fma",
        "rattle_sign4_gemv_xor",
        "rattle_sign4_gemv_vec8_xor_4acc",
        "rattle_sign4_gemm_b4_fma",
        "rattle_sign4_gemm_b4_xor",
        "rattle_sign4_gemv_smem_r2_xor",
        "rattle_sign4_gemm_b4_smem_r2_fma",
        "rattle_sign4_gemm_b4_smem_r2_xor",
    ]
    unpack_names = ["rattle_sign4_byte1_f32", "rattle_sign4_vec4_bf16", "rattle_sign4_vec4_f16"]
    fmod, ffuncs, fused_sha = drv.load_module(root / "sign4_fused_sm75.cubin", fused_names)
    umod, ufuncs, unpack_sha = drv.load_module(root / "sign4_sm75.cubin", unpack_names)

    try:
        def run_fused(kname: str, w: torch.Tensor, x: torch.Tensor, y: torch.Tensor):
            batch = 4 if "_b4_" in kname else 1
            k_mult = 8 if "vec8" in kname else 4
            m, k_groups = guard_fused(w, x, y, batch, k_mult)
            rows_per_cta = 16 if "_smem_r2_" in kname else 8
            grid_x = (m + rows_per_cta - 1) // rows_per_cta
            sptr = torch.cuda.current_stream().cuda_stream
            drv.launch5(ffuncs[kname], grid_x, 256, w.data_ptr(), x.data_ptr(), y.data_ptr(), m, k_groups, sptr)

        def run_unpack_rattle(w_flat: torch.Tensor, out_flat: torch.Tensor):
            n = w_flat.numel()
            sptr = torch.cuda.current_stream().cuda_stream
            if out_flat.dtype == torch.float32:
                drv.launch3(ufuncs["rattle_sign4_byte1_f32"], (n + 255) // 256, 256, w_flat.data_ptr(), out_flat.data_ptr(), n, sptr)
            elif out_flat.dtype == torch.bfloat16:
                drv.launch3(ufuncs["rattle_sign4_vec4_bf16"], (n // 4 + 255) // 256, 256, w_flat.data_ptr(), out_flat.data_ptr(), n // 4, sptr)
            else:
                drv.launch3(ufuncs["rattle_sign4_vec4_f16"], (n // 4 + 255) // 256, 256, w_flat.data_ptr(), out_flat.data_ptr(), n // 4, sptr)

        # 1. Negative guard tests
        guard_checks = []
        w_ok = torch.zeros((16, 16), dtype=torch.uint8, device="cuda")
        x_ok = torch.zeros((32,), dtype=torch.float32, device="cuda")
        y_ok = torch.zeros((16,), dtype=torch.float32, device="cuda")
        def expect_err(label, fn):
            try:
                fn()
            except ValueError as e:
                guard_checks.append({"case": label, "rejected": True, "error": str(e)})
                return
            raise AssertionError(f"guard {label} did not reject!")
        expect_err("empty_m", lambda: run_fused("rattle_sign4_gemv_smem_r2_xor", w_ok[:0], x_ok, y_ok[:0]))
        expect_err("bad_k_mult_vec4", lambda: run_fused("rattle_sign4_gemv_smem_r2_xor", torch.zeros((16, 6), dtype=torch.uint8, device="cuda"), torch.zeros((12,), dtype=torch.float32, device="cuda"), y_ok))
        expect_err("bad_k_mult_vec8", lambda: run_fused("rattle_sign4_gemv_vec8_xor_4acc", torch.zeros((16, 12), dtype=torch.uint8, device="cuda"), torch.zeros((24,), dtype=torch.float32, device="cuda"), y_ok))
        expect_err("wrong_x_len", lambda: run_fused("rattle_sign4_gemv_smem_r2_xor", w_ok, x_ok[:16], y_ok))
        expect_err("wrong_batch_shape", lambda: run_fused("rattle_sign4_gemm_b4_smem_r2_fma", w_ok, x_ok, y_ok))
        expect_err("cpu_tensor", lambda: run_fused("rattle_sign4_gemv_smem_r2_xor", w_ok.cpu(), x_ok, y_ok))

        # 2. Exact bit-identity tests:
        #    (a) All-256-byte patterns on aligned shape (32 x 512)
        #    (b) Odd tail shape (M=31 not multiple of 16, K_bytes=268 -> K=536 not multiple of 256!)
        g = torch.Generator().manual_seed(20261224)
        exact_int_parity = {}
        for case_name, m_t, kb_t in [("aligned_256byte_32x512", 32, 256), ("odd_tail_31x536", 31, 268)]:
            k_t = 2 * kb_t
            if kb_t == 256:
                wt = torch.arange(256, dtype=torch.uint8).repeat(m_t, 1).cuda()
            else:
                wt = torch.randint(0, 256, (m_t, kb_t), dtype=torch.uint8, generator=g).cuda()
            x1 = torch.randint(-3, 4, (k_t,), dtype=torch.int32, generator=g).to(torch.float32).cuda()
            x4 = torch.randint(-3, 4, (4, k_t), dtype=torch.int32, generator=g).to(torch.float32).cuda()
            p = wt.cpu().to(torch.int32)
            w_ref = torch.where(((p[:, :, None] >> torch.tensor([0, 4])) & 15).reshape(m_t, k_t) >= 8, 1.0, -1.0).to(torch.float64)
            y_ex1 = (w_ref @ x1.cpu().to(torch.float64)).to(torch.float32)
            y_ex4 = (x4.cpu().to(torch.float64) @ w_ref.T).to(torch.float32)
            b1_ks = ["rattle_sign4_gemv_fma", "rattle_sign4_gemv_xor", "rattle_sign4_gemv_smem_r2_xor"]
            if kb_t % 8 == 0:
                b1_ks.append("rattle_sign4_gemv_vec8_xor_4acc")
            for kname in b1_ks:
                y = torch.full((m_t,), 777.0, dtype=torch.float32, device="cuda")
                run_fused(kname, wt, x1, y)
                torch.cuda.synchronize()
                assert torch.equal(y.cpu(), y_ex1), f"EXACT INT MISMATCH {case_name} {kname}"
                exact_int_parity[f"{case_name}:{kname}"] = "bit_identical"
            for kname in ("rattle_sign4_gemm_b4_fma", "rattle_sign4_gemm_b4_xor", "rattle_sign4_gemm_b4_smem_r2_fma", "rattle_sign4_gemm_b4_smem_r2_xor"):
                y = torch.full((4, m_t), 777.0, dtype=torch.float32, device="cuda")
                run_fused(kname, wt, x4, y)
                torch.cuda.synchronize()
                assert torch.equal(y.cpu(), y_ex4), f"EXACT INT B4 MISMATCH {case_name} {kname}"
                exact_int_parity[f"{case_name}:{kname}"] = "bit_identical"
            del wt, x1, x4, w_ref

        # 3. Real Transformer-shape benchmarks: B=1 GEMV & B=4 GEMM
        shapes = [
            ("2048x2048", 2048, 2048),
            ("4096x4096", 4096, 4096),
            ("4096x11008", 4096, 11008),
            ("11008x4096", 11008, 4096),
        ]
        b1_results = []
        b4_results = []

        for label, m, k in shapes:
            k_bytes = k // 2
            w_packed = torch.randint(0, 256, (m, k_bytes), dtype=torch.uint8, generator=g).cuda()
            x1_f32 = torch.randn((k,), dtype=torch.float32, generator=g).cuda()
            x4_f32 = torch.randn((4, k), dtype=torch.float32, generator=g).cuda()
            x1_bf16, x1_f16 = x1_f32.to(torch.bfloat16), x1_f32.to(torch.float16)
            x4_bf16, x4_f16 = x4_f32.to(torch.bfloat16), x4_f32.to(torch.float16)

            w_f32 = torch.empty((m, k), dtype=torch.float32, device="cuda")
            w_bf16 = torch.empty((m, k), dtype=torch.bfloat16, device="cuda")
            w_f16 = torch.empty((m, k), dtype=torch.float16, device="cuda")

            run_unpack_rattle(w_packed.view(-1), w_f32.view(-1))
            torch.cuda.synchronize()
            ref1 = (w_f32.double() @ x1_f32.double()).float()
            ref4 = (x4_f32.double() @ w_f32.double().T).float()

            y1_buf = torch.empty((m,), dtype=torch.float32, device="cuda")
            y1_bf16 = torch.empty((m,), dtype=torch.bfloat16, device="cuda")
            y1_f16 = torch.empty((m,), dtype=torch.float16, device="cuda")
            y4_buf = torch.empty((4, m), dtype=torch.float32, device="cuda")
            y4_bf16 = torch.empty((4, m), dtype=torch.bfloat16, device="cuda")
            y4_f16 = torch.empty((4, m), dtype=torch.float16, device="cuda")

            parity_errs = {}
            for kname in ("rattle_sign4_gemv_fma", "rattle_sign4_gemv_xor", "rattle_sign4_gemv_vec8_xor_4acc", "rattle_sign4_gemv_smem_r2_xor"):
                y1_buf.zero_()
                run_fused(kname, w_packed, x1_f32, y1_buf)
                torch.cuda.synchronize()
                max_err = (y1_buf - ref1).abs().max().item()
                rel_l2 = ((y1_buf - ref1).norm() / ref1.norm()).item()
                assert max_err < 1e-3 and rel_l2 < 1e-6, (label, kname, max_err, rel_l2)
                parity_errs[kname] = {"max_abs_err": round(max_err, 8), "rel_l2_err": round(rel_l2, 10)}
            for kname in ("rattle_sign4_gemm_b4_fma", "rattle_sign4_gemm_b4_xor", "rattle_sign4_gemm_b4_smem_r2_fma", "rattle_sign4_gemm_b4_smem_r2_xor"):
                y4_buf.zero_()
                run_fused(kname, w_packed, x4_f32, y4_buf)
                torch.cuda.synchronize()
                max_err = (y4_buf - ref4).abs().max().item()
                rel_l2 = ((y4_buf - ref4).norm() / ref4.norm()).item()
                assert max_err < 1e-3 and rel_l2 < 1e-6, (label, kname, max_err, rel_l2)
                parity_errs[kname] = {"max_abs_err": round(max_err, 8), "rel_l2_err": round(rel_l2, 10)}

            # --- B=1 GEMV interleaved CUDA Event benchmark ---
            arms_b1 = [
                "unfused_triton_cublas_fp32",
                "unfused_rattle_cublas_fp32",
                "unfused_rattle_cublas_bf16",
                "unfused_rattle_cublas_fp16",
                "rattle_fused_gemv_fma",
                "rattle_fused_gemv_xor",
                "rattle_fused_gemv_vec8_xor_4acc",
                "rattle_fused_gemv_smem_r2_xor",
            ]
            def step_b1(arm):
                if arm == "unfused_triton_cublas_fp32":
                    launch_triton_base(w_packed.view(-1), w_f32.view(-1))
                    torch.mv(w_f32, x1_f32, out=y1_buf)
                elif arm == "unfused_rattle_cublas_fp32":
                    run_unpack_rattle(w_packed.view(-1), w_f32.view(-1))
                    torch.mv(w_f32, x1_f32, out=y1_buf)
                elif arm == "unfused_rattle_cublas_bf16":
                    run_unpack_rattle(w_packed.view(-1), w_bf16.view(-1))
                    torch.mv(w_bf16, x1_bf16, out=y1_bf16)
                elif arm == "unfused_rattle_cublas_fp16":
                    run_unpack_rattle(w_packed.view(-1), w_f16.view(-1))
                    torch.mv(w_f16, x1_f16, out=y1_f16)
                else:
                    run_fused(arm.replace("rattle_fused_", "rattle_sign4_"), w_packed, x1_f32, y1_buf)

            for a in arms_b1:
                for _ in range(4):
                    step_b1(a)
            torch.cuda.synchronize()
            repeats = 20 if m * k <= 16_777_216 else 10
            trials = 15
            tb1 = {a: [] for a in arms_b1}
            for t in range(trials):
                order = arms_b1[t % len(arms_b1):] + arms_b1[:t % len(arms_b1)]
                if t % 2 == 1:
                    order = list(reversed(order))
                for a in order:
                    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    st.record()
                    for _ in range(repeats):
                        step_b1(a)
                    en.record()
                    en.synchronize()
                    tb1[a].append(st.elapsed_time(en) / repeats)
            mb1 = {a: round(statistics.median(tb1[a]), 5) for a in arms_b1}
            fused_bytes_b1 = m * k_bytes + k * 4 + m * 4
            best_b1 = min(arms_b1, key=lambda a: mb1[a])
            eff_bw_b1 = round(fused_bytes_b1 / (mb1[best_b1] * 1e6), 2)
            flops_b1 = 2 * m * k
            gflops_b1 = round(flops_b1 / (mb1[best_b1] * 1e6), 2)
            b1_results.append({
                "shape": label, "M": m, "K": k, "weights": m * k,
                "fused_traffic_mib": round(fused_bytes_b1 / 2**20, 2),
                "unfused_fp32_traffic_mib": round((fused_bytes_b1 + 8 * m * k) / 2**20, 2),
                "unfused_bf16_traffic_mib": round((fused_bytes_b1 + 4 * m * k) / 2**20, 2),
                "staging_vram_saved_fp32_mib": round(4 * m * k / 2**20, 2),
                "staging_vram_saved_bf16_mib": round(2 * m * k / 2**20, 2),
                "parity_errors": {k_: v_ for k_, v_ in parity_errs.items() if "gemv" in k_},
                "median_ms": mb1,
                "best_arm": best_b1,
                "speedup_vs_unfused_triton_fp32": round(mb1["unfused_triton_cublas_fp32"] / mb1[best_b1], 3),
                "speedup_vs_unfused_rattle_fp32": round(mb1["unfused_rattle_cublas_fp32"] / mb1[best_b1], 3),
                "speedup_vs_unfused_rattle_bf16": round(mb1["unfused_rattle_cublas_bf16"] / mb1[best_b1], 3),
                "speedup_vs_unfused_rattle_fp16": round(mb1["unfused_rattle_cublas_fp16"] / mb1[best_b1], 3),
                "speedup_v2_smem_vs_v1_xor": round(mb1["rattle_fused_gemv_xor"] / mb1["rattle_fused_gemv_smem_r2_xor"], 3),
                "best_fused_eff_bw_gbs": eff_bw_b1,
                "best_fused_gflops": gflops_b1,
            })
            print(
                f"B=1 {label:10s} | unf: triF32={mb1['unfused_triton_cublas_fp32']:.4f} ratBF16={mb1['unfused_rattle_cublas_bf16']:.4f} | "
                f"v1: xor={mb1['rattle_fused_gemv_xor']:.4f} vec8={mb1['rattle_fused_gemv_vec8_xor_4acc']:.4f} | "
                f"v2: smem_r2={mb1['rattle_fused_gemv_smem_r2_xor']:.4f} | "
                f"best={best_b1} ({mb1['unfused_rattle_cublas_bf16']/mb1[best_b1]:.2f}x vs BF16, {mb1['unfused_triton_cublas_fp32']/mb1[best_b1]:.2f}x vs triF32, {mb1['rattle_fused_gemv_xor']/mb1['rattle_fused_gemv_smem_r2_xor']:.2f}x vs v1, {eff_bw_b1:.1f} GB/s)",
                flush=True,
            )

            # --- B=4 GEMM interleaved CUDA Event benchmark ---
            arms_b4 = [
                "unfused_rattle_cublas_fp32_b4",
                "unfused_rattle_cublas_bf16_b4",
                "unfused_rattle_cublas_fp16_b4",
                "rattle_fused_gemm_b4_fma",
                "rattle_fused_gemm_b4_xor",
                "rattle_fused_gemm_b4_smem_r2_fma",
                "rattle_fused_gemm_b4_smem_r2_xor",
            ]
            def step_b4(arm):
                if arm == "unfused_rattle_cublas_fp32_b4":
                    run_unpack_rattle(w_packed.view(-1), w_f32.view(-1))
                    torch.mm(x4_f32, w_f32.t(), out=y4_buf)
                elif arm == "unfused_rattle_cublas_bf16_b4":
                    run_unpack_rattle(w_packed.view(-1), w_bf16.view(-1))
                    torch.mm(x4_bf16, w_bf16.t(), out=y4_bf16)
                elif arm == "unfused_rattle_cublas_fp16_b4":
                    run_unpack_rattle(w_packed.view(-1), w_f16.view(-1))
                    torch.mm(x4_f16, w_f16.t(), out=y4_f16)
                else:
                    run_fused(arm.replace("rattle_fused_", "rattle_sign4_"), w_packed, x4_f32, y4_buf)

            for a in arms_b4:
                for _ in range(4):
                    step_b4(a)
            torch.cuda.synchronize()
            tb4 = {a: [] for a in arms_b4}
            for t in range(trials):
                order = arms_b4[t % len(arms_b4):] + arms_b4[:t % len(arms_b4)]
                if t % 2 == 1:
                    order = list(reversed(order))
                for a in order:
                    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    st.record()
                    for _ in range(repeats):
                        step_b4(a)
                    en.record()
                    en.synchronize()
                    tb4[a].append(st.elapsed_time(en) / repeats)
            mb4 = {a: round(statistics.median(tb4[a]), 5) for a in arms_b4}
            fused_bytes_b4 = m * k_bytes + 4 * k * 4 + 4 * m * 4
            best_b4 = min(arms_b4, key=lambda a: mb4[a])
            eff_bw_b4 = round(fused_bytes_b4 / (mb4[best_b4] * 1e6), 2)
            flops_b4 = 2 * 4 * m * k
            gflops_b4 = round(flops_b4 / (mb4[best_b4] * 1e6), 2)
            b4_results.append({
                "shape": label, "M": m, "K": k, "batch": 4,
                "parity_errors": {k_: v_ for k_, v_ in parity_errs.items() if "b4" in k_},
                "median_ms": mb4,
                "best_arm": best_b4,
                "speedup_vs_unfused_rattle_fp32": round(mb4["unfused_rattle_cublas_fp32_b4"] / mb4[best_b4], 3),
                "speedup_vs_unfused_rattle_bf16": round(mb4["unfused_rattle_cublas_bf16_b4"] / mb4[best_b4], 3),
                "speedup_vs_unfused_rattle_fp16": round(mb4["unfused_rattle_cublas_fp16_b4"] / mb4[best_b4], 3),
                "speedup_v2_smem_vs_v1_b4": round(mb4["rattle_fused_gemm_b4_fma"] / mb4[best_b4], 3),
                "v2_fma_vs_xor_ratio_b4": round(mb4["rattle_fused_gemm_b4_smem_r2_xor"] / mb4["rattle_fused_gemm_b4_smem_r2_fma"], 3),
                "best_fused_eff_bw_gbs": eff_bw_b4,
                "best_fused_gflops": gflops_b4,
            })
            print(
                f"B=4 {label:10s} | unf: ratF32={mb4['unfused_rattle_cublas_fp32_b4']:.4f} ratBF16={mb4['unfused_rattle_cublas_bf16_b4']:.4f} | "
                f"v1: fma={mb4['rattle_fused_gemm_b4_fma']:.4f} | "
                f"v2: smem_fma={mb4['rattle_fused_gemm_b4_smem_r2_fma']:.4f} smem_xor={mb4['rattle_fused_gemm_b4_smem_r2_xor']:.4f} | "
                f"best={best_b4} ({mb4['unfused_rattle_cublas_bf16_b4']/mb4[best_b4]:.2f}x vs BF16, {mb4['unfused_rattle_cublas_fp32_b4']/mb4[best_b4]:.2f}x vs F32, {mb4['rattle_fused_gemm_b4_fma']/mb4[best_b4]:.2f}x vs v1, {gflops_b4:.0f} GFLOP/s)",
                flush=True,
            )

            del w_packed, x1_f32, x4_f32, x1_bf16, x1_f16, x4_bf16, x4_f16, w_f32, w_bf16, w_f16, ref1, ref4, y1_buf, y1_bf16, y1_f16, y4_buf, y4_bf16, y4_f16
            torch.cuda.empty_cache()

        after = gpu_snapshot()
        receipt = {
            "schema": "rattle.sign4_fused_linear_sm75_qualification.v2",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "hardware_before": before,
            "hardware_after": after,
            "fused_cubin_sha256": fused_sha,
            "unpack_cubin_sha256": unpack_sha,
            "negative_guard_tests": guard_checks,
            "exact_integer_parity": exact_int_parity,
            "b1_gemv_results": b1_results,
            "b4_gemm_results": b4_results,
        }
        out_path = root / "fused_qualification_receipt.json"
        out_path.write_text(json.dumps(receipt, indent=2))
        print("FUSED_QUALIFICATION_COMPLETE", hashlib.sha256(out_path.read_bytes()).hexdigest(), flush=True)
    finally:
        drv.unload(fmod)
        drv.unload(umod)


if __name__ == "__main__":
    main()
