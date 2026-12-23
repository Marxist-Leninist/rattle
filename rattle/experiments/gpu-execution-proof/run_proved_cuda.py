#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Cross-platform (Windows nvcuda.dll + Linux libcuda.so.1) physical GPU check
for the three PTX kernels formally modeled & proved in `specs/Lib.antt` and
`proofs/GpuRefinement.antt`.
"""
import ctypes as c
import hashlib
import os
import random
import sys
from pathlib import Path


def load_cuda():
    return c.WinDLL("nvcuda.dll") if os.name == "nt" else c.CDLL("libcuda.so.1")


def main():
    if len(sys.argv) < 2:
        print("usage: run_proved_cuda.py <proved_kernels_sm75.ptx>", file=sys.stderr)
        raise SystemExit(2)

    ptx_bytes = Path(sys.argv[1]).read_bytes().replace(b"\r\n", b"\n")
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

    dev, drv_ver, cc_maj, cc_min = ci(), ci(), ci(), ci()
    ctx, mod = cp(), cp()
    call("cuInit", [cu], 0)
    call("cuDriverGetVersion", [c.POINTER(ci)], c.byref(drv_ver))
    call("cuDeviceGet", [c.POINTER(ci), ci], c.byref(dev), 0)
    dev_name = c.create_string_buffer(128)
    call("cuDeviceGetName", [cp, ci, ci], dev_name, 128, dev)
    call("cuDeviceGetAttribute", [c.POINTER(ci), ci, ci], c.byref(cc_maj), 75, dev)
    call("cuDeviceGetAttribute", [c.POINTER(ci), ci, ci], c.byref(cc_min), 76, dev)
    call("cuCtxCreate_v2", [cpp, cu, ci], c.byref(ctx), 0, dev)

    allocs = []
    try:
        err_buf = c.create_string_buffer(8192)
        info_buf = c.create_string_buffer(8192)
        opt_keys = (ci * 4)(3, 4, 5, 6)
        opt_vals = (cp * 4)(
            c.cast(info_buf, cp), cp(len(info_buf)),
            c.cast(err_buf, cp), cp(len(err_buf)),
        )
        fn_load = cuda.cuModuleLoadDataEx
        fn_load.argtypes = [cpp, c.c_char_p, cu, c.POINTER(ci), cpp]
        fn_load.restype = ci
        rc = fn_load(c.byref(mod), ptx_bytes + b"\x00", 4, opt_keys, opt_vals)
        if rc != 0:
            raise RuntimeError(f"cuModuleLoadDataEx rc={rc}\n{err_buf.value.decode('utf-8', 'replace')}")

        def gpu_alloc(nbytes):
            ptr = cq()
            call("cuMemAlloc_v2", [c.POINTER(cq), cn], c.byref(ptr), nbytes)
            allocs.append(ptr)
            return ptr

        rng = random.Random(20261223)

        # 1. sum4_barrier_proved (128 threads, 4 warps, bar.sync 0, u64 sum)
        f_sum4 = cp()
        call("cuModuleGetFunction", [cpp, cp, c.c_char_p], c.byref(f_sum4), mod, b"sum4_barrier_proved")
        d_in4 = gpu_alloc(16)
        d_out4 = gpu_alloc(8)
        vecs4 = [
            (0, 0, 0, 0),
            (0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF),
            (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1),
            (0xFFFFFFFF, 1, 0, 0), (1, 2, 3, 4),
        ] + [tuple(rng.getrandbits(32) for _ in range(4)) for _ in range(248)]
        p_sum4 = (cp * 2)(c.addressof(d_in4), c.addressof(d_out4))
        for k, v in enumerate(vecs4):
            hi = (cu * 4)(*v)
            ho = cq(0)
            call("cuMemcpyHtoD_v2", [cq, cp, cn], d_in4, hi, 16)
            call("cuLaunchKernel", [cp, cu, cu, cu, cu, cu, cu, cu, cp, cpp, cpp],
                 f_sum4, 1, 1, 1, 128, 1, 1, 0, None, p_sum4, None)
            call("cuCtxSynchronize", [])
            call("cuMemcpyDtoH_v2", [cp, cq, cn], c.byref(ho), d_out4, 8)
            assert ho.value == sum(v), f"sum4 mismatch at {k}: {ho.value} != {sum(v)}"
        print(f"PASS sum4_barrier_proved: {len(vecs4)}/{len(vecs4)} exact (incl. 4*u32::MAX)")

        # 2. warp32_shfl_sum_proved (32 lanes, 5-stage shfl.sync.down.b32)
        f_w32 = cp()
        call("cuModuleGetFunction", [cpp, cp, c.c_char_p], c.byref(f_w32), mod, b"warp32_shfl_sum_proved")
        d_in32 = gpu_alloc(128)
        d_out32 = gpu_alloc(4)
        vecs32 = [[0] * 32]
        for lane in range(32):
            basis = [0] * 32
            basis[lane] = 1
            vecs32.append(basis)
        vecs32 += [[rng.randrange(0, 1000000) for _ in range(32)] for _ in range(223)]
        p_w32 = (cp * 2)(c.addressof(d_in32), c.addressof(d_out32))
        for k, v in enumerate(vecs32):
            hi = (cu * 32)(*v)
            ho = cu(0)
            call("cuMemcpyHtoD_v2", [cq, cp, cn], d_in32, hi, 128)
            call("cuLaunchKernel", [cp, cu, cu, cu, cu, cu, cu, cu, cp, cpp, cpp],
                 f_w32, 1, 1, 1, 32, 1, 1, 0, None, p_w32, None)
            call("cuCtxSynchronize", [])
            call("cuMemcpyDtoH_v2", [cp, cq, cn], c.byref(ho), d_out32, 4)
            want = sum(v) & 0xFFFFFFFF
            assert ho.value == want, f"warp32 mismatch at {k}: {ho.value} != {want}"
        print(f"PASS warp32_shfl_sum_proved: {len(vecs32)}/{len(vecs32)} exact (incl. all 32 basis lanes)")

        # 3. grid_bijection_probe_proved (1D grid injectivity & coverage)
        f_gb = cp()
        call("cuModuleGetFunction", [cpp, cp, c.c_char_p], c.byref(f_gb), mod, b"grid_bijection_probe_proved")
        for n_elem, block in [(1, 32), (31, 32), (32, 32), (33, 32), (4099, 128), (10003, 256)]:
            d_outg = gpu_alloc(n_elem * 4)
            sentinel = (cu * n_elem)(*([0xDEADBEEF] * n_elem))
            call("cuMemcpyHtoD_v2", [cq, cp, cn], d_outg, sentinel, n_elem * 4)
            cn_val = cu(n_elem)
            p_gb = (cp * 2)(c.addressof(d_outg), c.addressof(cn_val))
            grid = (n_elem + block - 1) // block
            call("cuLaunchKernel", [cp, cu, cu, cu, cu, cu, cu, cu, cp, cpp, cpp],
                 f_gb, grid, 1, 1, block, 1, 1, 0, None, p_gb, None)
            call("cuCtxSynchronize", [])
            ho = (cu * n_elem)()
            call("cuMemcpyDtoH_v2", [cp, cq, cn], ho, d_outg, n_elem * 4)
            for idx in range(n_elem):
                assert ho[idx] == idx, f"grid bijection mismatch n={n_elem} idx={idx} got={ho[idx]}"
        print("PASS grid_bijection_probe_proved: 6 grid/block shapes up to n=10003 exact bijection")

        print(
            f"ALL 3 PROVED PTX KERNELS VERIFIED ON HARDWARE | "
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
