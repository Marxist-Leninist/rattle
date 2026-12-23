#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Cross-platform (Windows nvcuda.dll + Linux libcuda.so.1) CUDA Driver API verifier
for PTX kernels emitted by the Rattle GPU PTX backend (`rattle-ptx-emit`).

Requires only an NVIDIA GPU driver (no nvcc / CUDA Toolkit needed).
"""
import ctypes as c
from fractions import Fraction
import hashlib
import os
import random
import struct
import sys
from pathlib import Path


def exact_f32_fma(a: float, b: float, acc: float) -> float:
    """Exact IEEE-754 binary32 fused multiply-add (single rounding, ties-to-even)."""
    exact = Fraction(a) * Fraction(b) + Fraction(acc)
    # float(Fraction) rounds exactly to binary64; pack/unpack rounds to binary32.
    # For half-integer inputs in matmul and random binary32 inputs in saxpy,
    # also compute direct binary32 round-to-nearest-even from exact rational.
    if exact == 0:
        return 0.0
    neg = exact < 0
    val = -exact if neg else exact
    # Normalize to [1, 2) * 2^exp
    num, den = val.numerator, val.denominator
    exp = num.bit_length() - den.bit_length()
    if exp >= 0:
        if num < (den << exp):
            exp -= 1
    else:
        if (num << (-exp)) < den:
            exp -= 1
    # Need 24-bit significand: shift so integer part is in [2^23, 2^24)
    shift = 23 - exp
    if shift >= 0:
        scaled_num = num << shift
        scaled_den = den
    else:
        scaled_num = num
        scaled_den = den << (-shift)
    q, rem = divmod(scaled_num, scaled_den)
    twice_rem = rem << 1
    if twice_rem > scaled_den or (twice_rem == scaled_den and (q & 1)):
        q += 1
        if q == (1 << 24):
            q >>= 1
            exp += 1
    out = float(q) * (2.0 ** (exp - 23))
    return -out if neg else out


def load_cuda():
    if os.name == "nt":
        return c.WinDLL("nvcuda.dll")
    return c.CDLL("libcuda.so.1")


def main():
    if len(sys.argv) < 2:
        print("usage: run_cuda.py <emitted.ptx>", file=sys.stderr)
        raise SystemExit(2)

    ptx_path = Path(sys.argv[1])
    ptx_bytes = ptx_path.read_bytes()
    ptx_sha = hashlib.sha256(ptx_bytes).hexdigest()

    cuda = load_cuda()
    ci, cu, cp, cq, cn = c.c_int, c.c_uint, c.c_void_p, c.c_uint64, c.c_size_t
    cpp = c.POINTER(cp)

    def call(name, argtypes, *args):
        fn = getattr(cuda, name)
        fn.argtypes = argtypes
        fn.restype = ci
        rc = fn(*args)
        if rc != 0:
            err_name = c.c_char_p()
            try:
                cuda.cuGetErrorName.argtypes = [ci, c.POINTER(c.c_char_p)]
                cuda.cuGetErrorName.restype = ci
                cuda.cuGetErrorName(rc, c.byref(err_name))
            except Exception:
                pass
            raise RuntimeError(f"{name} failed rc={rc} ({err_name.value})")

    dev = ci()
    ctx = cp()
    mod = cp()
    drv_ver = ci()
    call("cuInit", [cu], 0)
    call("cuDriverGetVersion", [c.POINTER(ci)], c.byref(drv_ver))
    call("cuDeviceGet", [c.POINTER(ci), ci], c.byref(dev), 0)
    dev_name = c.create_string_buffer(128)
    call("cuDeviceGetName", [cp, ci, ci], dev_name, 128, dev)
    cc_maj, cc_min = ci(), ci()
    # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75, MINOR = 76
    call("cuDeviceGetAttribute", [c.POINTER(ci), ci, ci], c.byref(cc_maj), 75, dev)
    call("cuDeviceGetAttribute", [c.POINTER(ci), ci, ci], c.byref(cc_min), 76, dev)
    call("cuCtxCreate_v2", [cpp, cu, ci], c.byref(ctx), 0, dev)

    allocs = []
    try:
        # Load Rattle-emitted PTX module with JIT error log buffer
        err_buf = c.create_string_buffer(8192)
        info_buf = c.create_string_buffer(8192)
        # CU_JIT_INFO_LOG_BUFFER=3, SIZE=4, ERROR_LOG_BUFFER=5, SIZE=6
        opt_keys = (ci * 4)(3, 4, 5, 6)
        opt_vals = (cp * 4)(
            c.cast(info_buf, cp),
            cp(len(info_buf)),
            c.cast(err_buf, cp),
            cp(len(err_buf)),
        )
        fn_load = cuda.cuModuleLoadDataEx
        fn_load.argtypes = [cpp, c.c_char_p, cu, c.POINTER(ci), cpp]
        fn_load.restype = ci
        rc = fn_load(c.byref(mod), ptx_bytes + b"\x00", 4, opt_keys, opt_vals)
        if rc != 0:
            raise RuntimeError(f"cuModuleLoadDataEx failed rc={rc}\nJIT ERROR:\n{err_buf.value.decode('utf-8', 'replace')}")

        def gpu_alloc(nbytes):
            ptr = cq()
            call("cuMemAlloc_v2", [c.POINTER(cq), cn], c.byref(ptr), nbytes)
            allocs.append(ptr)
            return ptr

        # ------------------------------------------------------------------
        # 1. Verify saxpy_fma: y[i] = fma(alpha, x[i], y[i])
        # ------------------------------------------------------------------
        f_saxpy = cp()
        call("cuModuleGetFunction", [cpp, cp, c.c_char_p], c.byref(f_saxpy), mod, b"saxpy_fma")
        rng = random.Random(20261222)
        n_saxpy = 4099  # non-multiple of blockDim to test bounds guard
        alpha = c.c_float(2.25)
        hx = (c.c_float * n_saxpy)(*[rng.uniform(-10.0, 10.0) for _ in range(n_saxpy)])
        hy = (c.c_float * n_saxpy)(*[rng.uniform(-10.0, 10.0) for _ in range(n_saxpy)])
        dx = gpu_alloc(n_saxpy * 4)
        dy = gpu_alloc(n_saxpy * 4)
        call("cuMemcpyHtoD_v2", [cq, cp, cn], dx, hx, n_saxpy * 4)
        call("cuMemcpyHtoD_v2", [cq, cp, cn], dy, hy, n_saxpy * 4)
        cn_val = cu(n_saxpy)
        params = (cp * 4)(c.addressof(dx), c.addressof(dy), c.addressof(alpha), c.addressof(cn_val))
        block = 128
        grid = (n_saxpy + block - 1) // block
        call("cuLaunchKernel", [cp, cu, cu, cu, cu, cu, cu, cu, cp, cpp, cpp],
             f_saxpy, grid, 1, 1, block, 1, 1, 0, None, params, None)
        call("cuCtxSynchronize", [])
        hout = (c.c_float * n_saxpy)()
        call("cuMemcpyDtoH_v2", [cp, cq, cn], hout, dy, n_saxpy * 4)
        max_err = 0.0
        for i in range(n_saxpy):
            # Reference IEEE-754 single-precision FMA (via exact Python float64 fma then round to f32)
            ref = exact_f32_fma(float(alpha.value), float(hx[i]), float(hy[i]))
            err = abs(hout[i] - ref)
            if err > max_err:
                max_err = err
            assert hout[i] == ref, f"saxpy_fma mismatch at {i}: got {hout[i]!r} vs ref {ref!r}"
        print(f"PASS saxpy_fma: n={n_saxpy} grid={grid}x{block} bit_exact_f32_fma=True max_err={max_err}")

        # ------------------------------------------------------------------
        # 2. Verify block_warp_reduce_sum_u32 (shfl.sync + .shared + bar.sync + atom.global.add)
        # ------------------------------------------------------------------
        f_red = cp()
        call("cuModuleGetFunction", [cpp, cp, c.c_char_p], c.byref(f_red), mod, b"block_warp_reduce_sum_u32")
        n_red = 10003  # spans 79 blocks of 128 threads, partial tail block
        hin = (cu * n_red)(*[rng.randrange(0, 100000) for _ in range(n_red)])
        expected_sum = sum(hin) & 0xFFFFFFFF
        din = gpu_alloc(n_red * 4)
        dout = gpu_alloc(4)
        zero = cu(0)
        call("cuMemcpyHtoD_v2", [cq, cp, cn], din, hin, n_red * 4)
        call("cuMemcpyHtoD_v2", [cq, cp, cn], dout, c.byref(zero), 4)
        cn_red = cu(n_red)
        params_r = (cp * 3)(c.addressof(din), c.addressof(dout), c.addressof(cn_red))
        grid_r = (n_red + 127) // 128
        call("cuLaunchKernel", [cp, cu, cu, cu, cu, cu, cu, cu, cp, cpp, cpp],
             f_red, grid_r, 1, 1, 128, 1, 1, 0, None, params_r, None)
        call("cuCtxSynchronize", [])
        hsum = cu(0)
        call("cuMemcpyDtoH_v2", [cp, cq, cn], c.byref(hsum), dout, 4)
        assert hsum.value == expected_sum, f"reduce mismatch: got {hsum.value} vs {expected_sum}"
        print(f"PASS block_warp_reduce_sum_u32: n={n_red} grid={grid_r}x128 sum={hsum.value} exact=True")

        # ------------------------------------------------------------------
        # 3. Verify matmul_tiled_f32 (16x16 shared-memory tiled GEMM + bar.sync + fma.rn.f32)
        # ------------------------------------------------------------------
        f_mm = cp()
        call("cuModuleGetFunction", [cpp, cp, c.c_char_p], c.byref(f_mm), mod, b"matmul_tiled_f32")
        M, N, K = 37, 53, 41  # all non-multiples of 16 to exercise boundary masking & multiple K tiles
        ha = (c.c_float * (M * K))(*[float(rng.randint(-4, 4)) * 0.5 for _ in range(M * K)])
        hb = (c.c_float * (K * N))(*[float(rng.randint(-4, 4)) * 0.5 for _ in range(K * N)])
        da = gpu_alloc(M * K * 4)
        db = gpu_alloc(K * N * 4)
        dc = gpu_alloc(M * N * 4)
        call("cuMemcpyHtoD_v2", [cq, cp, cn], da, ha, M * K * 4)
        call("cuMemcpyHtoD_v2", [cq, cp, cn], db, hb, K * N * 4)
        cm, cn_m, ck = cu(M), cu(N), cu(K)
        params_m = (cp * 6)(
            c.addressof(da), c.addressof(db), c.addressof(dc),
            c.addressof(cm), c.addressof(cn_m), c.addressof(ck),
        )
        gx, gy = (N + 15) // 16, (M + 15) // 16
        call("cuLaunchKernel", [cp, cu, cu, cu, cu, cu, cu, cu, cp, cpp, cpp],
             f_mm, gx, gy, 1, 16, 16, 1, 0, None, params_m, None)
        call("cuCtxSynchronize", [])
        hc = (c.c_float * (M * N))()
        call("cuMemcpyDtoH_v2", [cp, cq, cn], hc, dc, M * N * 4)
        max_mm_err = 0.0
        for r in range(M):
            for col in range(N):
                acc = 0.0
                for k in range(K):
                    acc = exact_f32_fma(float(ha[r * K + k]), float(hb[k * N + col]), acc)
                err = abs(hc[r * N + col] - acc)
                if err > max_mm_err:
                    max_mm_err = err
                assert err == 0.0, f"matmul mismatch at ({r},{col}): got {hc[r*N+col]} vs {acc}"
        print(f"PASS matmul_tiled_f32: {M}x{K}x{N} grid=({gx},{gy})x(16,16) max_err={max_mm_err}")

        print(
            f"ALL 3 RATTLE-EMITTED PTX KERNELS PASSED | "
            f"os={os.name} gpu={dev_name.value.decode()} sm={cc_maj.value}{cc_min.value} "
            f"driver={drv_ver.value} ptx_sha256={ptx_sha}"
        )
    finally:
        for ptr in reversed(allocs):
            if ptr.value:
                call("cuMemFree_v2", [cq], ptr)
        if mod.value:
            call("cuModuleUnload", [cp], mod)
        if ctx.value:
            call("cuCtxDestroy_v2", [cp], ctx)


if __name__ == "__main__":
    main()
