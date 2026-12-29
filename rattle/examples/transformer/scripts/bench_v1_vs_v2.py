#!/usr/bin/env python3
"""Benchmark the v2 CUDA Driver / CUDA Graphs / FlashAttention-2 / Turing Tensor Core DLL,
optionally comparing head-to-head against a baseline v1 DLL (`--v1-dll`).

Runs the 531,015-parameter Rattle causal Transformer (`L=3, D=128, H=4, D_FF=384, T=128, V=71`)
on a real TinyStories `B=32, S=128` (`4,096 tok/step`) batch.
"""
import argparse
import ctypes
import os
import random
import subprocess
import time

ROOT_V2 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DLL_V2 = os.path.join(ROOT_V2, "bin", "rattle_lm_gpu.dll")
DEFAULT_TRAIN_BIN = os.path.join(ROOT_V2, "data", "train_tokens.bin")

V, T, L, D, H, D_FF, B = 71, 128, 3, 128, 4, 384, 32
N = B * T


def gpu_util():
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=pstate,clocks.gr,clocks.mem,temperature.gpu,utilization.gpu",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    parts = [p.strip() for p in out.split(",")]
    util = int(parts[-1].replace("%", "").strip())
    return util, out


def wait_for_idle(max_wait=45):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < max_wait:
        u, info = gpu_util()
        if u <= 5:
            return u, info
        time.sleep(0.5)
    return gpu_util()


def bind_common(dll):
    dll.rattle_gpu_param_count.argtypes = [ctypes.c_int32] * 5
    dll.rattle_gpu_param_count.restype = ctypes.c_int32
    dll.rattle_gpu_create.argtypes = [ctypes.c_int32] * 7
    dll.rattle_gpu_create.restype = ctypes.c_void_p
    dll.rattle_gpu_destroy.argtypes = [ctypes.c_void_p]
    dll.rattle_gpu_vram_bytes.argtypes = [ctypes.c_void_p]
    dll.rattle_gpu_vram_bytes.restype = ctypes.c_uint64
    dll.rattle_gpu_device_info.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32]
    dll.rattle_gpu_upload_params.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32]
    dll.rattle_gpu_init_adamw.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32]
    dll.rattle_gpu_train_step.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    dll.rattle_gpu_sync.argtypes = [ctypes.c_void_p]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--v2-dll", default=DEFAULT_DLL_V2, help="Path to v2 rattle_lm_gpu.dll")
    ap.add_argument("--v1-dll", default=None, help="Optional path to v1 baseline rattle_lm_gpu.dll")
    ap.add_argument("--train-bin", default=DEFAULT_TRAIN_BIN, help="Path to data/train_tokens.bin")
    args = ap.parse_args()

    with open(args.train_bin, "rb") as f:
        toks = f.read(N + 1)
    inp = (ctypes.c_uint32 * N)(*[toks[i] for i in range(N)])
    tgt = (ctypes.c_uint32 * N)(*[toks[i + 1] for i in range(N)])

    d2 = ctypes.CDLL(args.v2_dll)
    bind_common(d2)
    d2.rattle_gpu_set_mode.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    d2.rattle_gpu_profile_step.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_char_p,
        ctypes.c_int32,
    ]

    P = d2.rattle_gpu_param_count(V, T, L, D, D_FF)
    assert P == 531015
    rng = random.Random(20260419)
    params = (ctypes.c_float * P)(*[rng.gauss(0.0, 0.02) for _ in range(P)])
    mask = (ctypes.c_uint8 * P)(*([1] * P))

    u0, info0 = wait_for_idle()
    print(f"=== GPU BENCHMARK (B={B}, S={T} = {N} tok/step, P={P}) ===")
    print(f"Pre-bench GPU state : {info0}")

    def run_bench(label, dll, ctx, mode, synced, iters=50, warmup=5):
        if mode is not None:
            dll.rattle_gpu_set_mode(ctx, mode)
        dll.rattle_gpu_upload_params(ctx, params, P)
        dll.rattle_gpu_init_adamw(ctx, mask, P)
        loss = ctypes.c_float(0.0)
        gn = ctypes.c_float(0.0)
        lp = ctypes.byref(loss) if synced else None
        gp = ctypes.byref(gn) if synced else None

        u_pre, _ = wait_for_idle(max_wait=15)
        for w in range(1, warmup + 1):
            rc = dll.rattle_gpu_train_step(
                ctx, inp, tgt, B, T, w, 3e-3, 0.9, 0.999, 1e-8, 0.01, 1.0, ctypes.byref(loss), ctypes.byref(gn)
            )
            assert rc == 0
        dll.rattle_gpu_sync(ctx)

        runs = []
        step = warmup + 1
        for _ in range(3):
            t0 = time.perf_counter()
            for _ in range(iters):
                rc = dll.rattle_gpu_train_step(ctx, inp, tgt, B, T, step, 3e-3, 0.9, 0.999, 1e-8, 0.01, 1.0, lp, gp)
                assert rc == 0
                step += 1
            dll.rattle_gpu_sync(ctx)
            runs.append((time.perf_counter() - t0) * 1000.0 / iters)
        med = sorted(runs)[1]
        best = min(runs)
        print(
            f"  {label:28s}: median={med:7.3f} ms/step ({N/(med/1000.0):10.1f} tok/s)"
            f" | min={best:7.3f} ms | trials=[{runs[0]:.3f}, {runs[1]:.3f}, {runs[2]:.3f}] ms | pre_util={u_pre}%",
            flush=True,
        )
        return med

    ibuf = ctypes.create_string_buffer(512)
    v1_ms = None
    vram1 = None
    if args.v1_dll:
        d1 = ctypes.CDLL(args.v1_dll)
        bind_common(d1)
        assert d1.rattle_gpu_param_count(V, T, L, D, D_FF) == P
        c1 = d1.rattle_gpu_create(V, T, L, D, H, D_FF, B)
        assert c1
        vram1 = d1.rattle_gpu_vram_bytes(c1) / (1024.0 * 1024.0)
        d1.rattle_gpu_device_info(c1, ibuf, 512)
        print(f"\n[v1] {ibuf.value.decode()} | VRAM={vram1:.2f} MiB")
        v1_ms = run_bench("v1 OpenCL FP32 (sync)", d1, c1, None, True, iters=20, warmup=3)
        d1.rattle_gpu_destroy(c1)

    c2 = d2.rattle_gpu_create(V, T, L, D, H, D_FF, B)
    assert c2
    vram2 = d2.rattle_gpu_vram_bytes(c2) / (1024.0 * 1024.0)
    d2.rattle_gpu_device_info(c2, ibuf, 512)
    vram_note = f" (saved {vram1 - vram2:.2f} MiB / {(1 - vram2/vram1)*100:.1f}%)" if vram1 else ""
    print(f"\n[v2] {ibuf.value.decode()} | VRAM={vram2:.2f} MiB{vram_note}")
    fp32_sync = run_bench("v2 Pure FP32 (sync)", d2, c2, 0, True, iters=50, warmup=5)
    fp32_pipe = run_bench("v2 Pure FP32 (pipe)", d2, c2, 0, False, iters=50, warmup=5)
    wait_for_idle(max_wait=30)
    pbuf = ctypes.create_string_buffer(1024)
    d2.rattle_gpu_profile_step(c2, inp, tgt, B, T, 1, 3e-3, 0.9, 0.999, 1e-8, 0.01, 1.0, pbuf, 1024)
    print(f"    Profile FP32   : {pbuf.value.decode()}")

    tc_sync = run_bench("v2 TC-FP16 MMA (sync)", d2, c2, 1, True, iters=50, warmup=5)
    tc_pipe = run_bench("v2 TC-FP16 MMA (pipe)", d2, c2, 1, False, iters=50, warmup=5)
    wait_for_idle(max_wait=30)
    d2.rattle_gpu_profile_step(c2, inp, tgt, B, T, 1, 3e-3, 0.9, 0.999, 1e-8, 0.01, 1.0, pbuf, 1024)
    print(f"    Profile TC-FP16: {pbuf.value.decode()}")
    d2.rattle_gpu_destroy(c2)

    u1, info1 = gpu_util()
    print(f"\nPost-bench GPU state: {info1}")
    if v1_ms is not None:
        print("\n=== HEAD-TO-HEAD SPEEDUP SUMMARY (same GPU session, same 531K model & batch) ===")
        print(f"  v2 Pure FP32 (sync)   vs v1 OpenCL FP32: {v1_ms / fp32_sync:.2f}x faster ({v1_ms:.2f} -> {fp32_sync:.3f} ms/step)")
        print(f"  v2 Pure FP32 (pipe)   vs v1 OpenCL FP32: {v1_ms / fp32_pipe:.2f}x faster ({v1_ms:.2f} -> {fp32_pipe:.3f} ms/step)")
        print(f"  v2 TC-FP16 MMA (sync) vs v1 OpenCL FP32: {v1_ms / tc_sync:.2f}x faster ({v1_ms:.2f} -> {tc_sync:.3f} ms/step)")
        print(f"  v2 TC-FP16 MMA (pipe) vs v1 OpenCL FP32: {v1_ms / tc_pipe:.2f}x faster ({v1_ms:.2f} -> {tc_pipe:.3f} ms/step)")


if __name__ == "__main__":
    main()
