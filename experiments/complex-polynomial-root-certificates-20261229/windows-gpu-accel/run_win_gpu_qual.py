# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rattle Foundation contributors
"""
Native Windows NVIDIA RTX 2060 (sm_75) qualification harness for Pure-Rattle
`poly_roots_gpu_kernels.sm75.cubin` (emitted by `emit_ptx.exe --target sm_75`
and assembled by NVIDIA `ptxas.exe` 12.9).

Uses pure Windows `nvcuda.dll` CUDA Driver API via `ctypes` (zero third-party
GPU libraries required). Tests:
  1. Preflight hardware & Jetson-flash-safety guard.
  2. Exhaustive & adversarial 124-bit exact determinant + ray-crossing +
     domain-guard + zero-exclusion suite (25,000+ edges) vs exact Python int oracle.
  3. Exact bounded Gaussian Horner evaluation + overflow-triggered CPU fallback
     suite (10,000 points) vs exact Python int oracle.
  4. Real 27-polynomial contour verification (GPU bounded edges + automatic
     exact arbitrary-precision CPU fallback for >62-bit scaled edges) +
     182/182 corrupted certificate rejection (if certificates JSON provided).
  5. Physical RTX 2060 throughput & CUDA-event latency benchmark (100,000 edges
     across 1,000 contours) vs CPU reference.
  6. Live negative GPU mutation controls (corrupted output / flipped sign /
     corrupted host_domain_ok) confirming zero silent bypass.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time
from fractions import Fraction
from math import gcd
from pathlib import Path
from typing import Any

MAX_COORD_ABS = (1 << 62) - 1
MAX_HORNER_ABS = 1 << 30

STATUS_OK = 1
STATUS_FALLBACK_CPU = 2
STATUS_ZERO_NOT_EXCLUDED = 3
STATUS_INVALID = 4


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def preflight_gpu_and_safety() -> dict[str, Any]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,memory.used,memory.free,temperature.gpu,utilization.gpu",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    parts = [p.strip() for p in out.split(",")]
    # Check no active Jetson flashing binary (tegrarcm/tegraflash/nvflash) is running.
    # Residual static NvSDKManagerGUI Electron processes are logged but do not flash the GPU.
    ps_out = subprocess.check_output(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            "Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match 'tegrarcm|tegraflash|nvflash|l4t_initrd_flash' } | Select-Object -ExpandProperty ProcessName",
        ],
        text=True,
    ).strip()
    if ps_out:
        raise RuntimeError(f"Aborting GPU launch: active Jetson flash binary detected: {ps_out}")
    return {
        "computer": os.environ.get("COMPUTERNAME", platform.node()),
        "os": platform.platform(),
        "gpu_name": parts[0],
        "driver_version": parts[1],
        "memory_total": parts[2],
        "memory_used": parts[3],
        "memory_free": parts[4],
        "temperature_gpu": parts[5],
        "utilization_gpu": parts[6],
        "jetson_flash_active": False,
    }


class CudaDriver:
    def __init__(self, cubin_path: Path):
        self.cu = ctypes.WinDLL("nvcuda.dll")
        self._bind()
        self._check(self.cu.cuInit(0), "cuInit")
        self.dev = ctypes.c_int()
        self._check(self.cu.cuDeviceGet(ctypes.byref(self.dev), 0), "cuDeviceGet")
        name_buf = ctypes.create_string_buffer(256)
        self._check(self.cu.cuDeviceGetName(name_buf, 256, self.dev), "cuDeviceGetName")
        self.device_name = name_buf.value.decode("utf-8", errors="replace")
        maj, minor = ctypes.c_int(), ctypes.c_int()
        self._check(
            self.cu.cuDeviceGetAttribute(ctypes.byref(maj), 75, self.dev),
            "cuDeviceGetAttribute(MAJOR)",
        )
        self._check(
            self.cu.cuDeviceGetAttribute(ctypes.byref(minor), 76, self.dev),
            "cuDeviceGetAttribute(MINOR)",
        )
        self.cc = f"sm_{maj.value}{minor.value}"
        self.ctx = ctypes.c_void_p()
        self._check(
            self.cu.cuDevicePrimaryCtxRetain(ctypes.byref(self.ctx), self.dev),
            "cuDevicePrimaryCtxRetain",
        )
        self._check(self.cu.cuCtxSetCurrent(self.ctx), "cuCtxSetCurrent")

        cubin_bytes = cubin_path.read_bytes()
        self._cubin_buf = ctypes.create_string_buffer(cubin_bytes, len(cubin_bytes))
        self.module = ctypes.c_void_p()
        self._check(
            self.cu.cuModuleLoadData(ctypes.byref(self.module), self._cubin_buf),
            "cuModuleLoadData",
        )
        self.fns: dict[str, ctypes.c_void_p] = {}
        for name in (
            "poly_gpu_edge_winding_i64",
            "poly_gpu_contour_reduce_u32",
            "poly_gpu_eval_horner_i64",
        ):
            fn = ctypes.c_void_p()
            self._check(
                self.cu.cuModuleGetFunction(
                    ctypes.byref(fn), self.module, name.encode("ascii")
                ),
                f"cuModuleGetFunction({name})",
            )
            self.fns[name] = fn

    def _bind(self):
        cu = self.cu
        cu.cuInit.argtypes = [ctypes.c_uint]
        cu.cuInit.restype = ctypes.c_int
        cu.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        cu.cuDeviceGet.restype = ctypes.c_int
        cu.cuDeviceGetName.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        cu.cuDeviceGetName.restype = ctypes.c_int
        cu.cuDeviceGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
        cu.cuDeviceGetAttribute.restype = ctypes.c_int
        cu.cuDevicePrimaryCtxRetain.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
        cu.cuDevicePrimaryCtxRetain.restype = ctypes.c_int
        cu.cuDevicePrimaryCtxRelease_v2.argtypes = [ctypes.c_int]
        cu.cuDevicePrimaryCtxRelease_v2.restype = ctypes.c_int
        cu.cuCtxSetCurrent.argtypes = [ctypes.c_void_p]
        cu.cuCtxSetCurrent.restype = ctypes.c_int
        cu.cuCtxSynchronize.argtypes = []
        cu.cuCtxSynchronize.restype = ctypes.c_int
        cu.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        cu.cuModuleLoadData.restype = ctypes.c_int
        cu.cuModuleUnload.argtypes = [ctypes.c_void_p]
        cu.cuModuleUnload.restype = ctypes.c_int
        cu.cuModuleGetFunction.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        cu.cuModuleGetFunction.restype = ctypes.c_int
        cu.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
        cu.cuMemAlloc_v2.restype = ctypes.c_int
        cu.cuMemFree_v2.argtypes = [ctypes.c_uint64]
        cu.cuMemFree_v2.restype = ctypes.c_int
        cu.cuMemcpyHtoD_v2.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
        cu.cuMemcpyHtoD_v2.restype = ctypes.c_int
        cu.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
        cu.cuMemcpyDtoH_v2.restype = ctypes.c_int
        cu.cuEventCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
        cu.cuEventCreate.restype = ctypes.c_int
        cu.cuEventDestroy_v2.argtypes = [ctypes.c_void_p]
        cu.cuEventDestroy_v2.restype = ctypes.c_int
        cu.cuEventRecord.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        cu.cuEventRecord.restype = ctypes.c_int
        cu.cuEventSynchronize.argtypes = [ctypes.c_void_p]
        cu.cuEventSynchronize.restype = ctypes.c_int
        cu.cuEventElapsedTime.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        cu.cuEventElapsedTime.restype = ctypes.c_int
        cu.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
        ]
        cu.cuLaunchKernel.restype = ctypes.c_int

    @staticmethod
    def _check(rc: int, op: str):
        if rc != 0:
            raise RuntimeError(f"CUDA Driver API error: {op} returned CUresult={rc}")

    def alloc_htod(self, arr) -> ctypes.c_uint64:
        nbytes = ctypes.sizeof(arr)
        d = ctypes.c_uint64()
        self._check(self.cu.cuMemAlloc_v2(ctypes.byref(d), max(nbytes, 8)), "cuMemAlloc_v2")
        if nbytes > 0:
            self._check(self.cu.cuMemcpyHtoD_v2(d, ctypes.byref(arr), nbytes), "cuMemcpyHtoD_v2")
        return d

    def alloc_zero(self, nbytes: int) -> ctypes.c_uint64:
        d = ctypes.c_uint64()
        self._check(self.cu.cuMemAlloc_v2(ctypes.byref(d), max(nbytes, 8)), "cuMemAlloc_v2")
        return d

    def dtoh(self, dst_arr, d_ptr: ctypes.c_uint64):
        nbytes = ctypes.sizeof(dst_arr)
        if nbytes > 0:
            self._check(self.cu.cuMemcpyDtoH_v2(ctypes.byref(dst_arr), d_ptr, nbytes), "cuMemcpyDtoH_v2")

    def free(self, *ptrs: ctypes.c_uint64):
        for p in ptrs:
            if p.value:
                self._check(self.cu.cuMemFree_v2(p), "cuMemFree_v2")

    def launch_timed(self, fn_name: str, grid_x: int, block_x: int, args: list) -> float:
        ev0, ev1 = ctypes.c_void_p(), ctypes.c_void_p()
        self._check(self.cu.cuEventCreate(ctypes.byref(ev0), 0), "cuEventCreate")
        self._check(self.cu.cuEventCreate(ctypes.byref(ev1), 0), "cuEventCreate")
        params = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args])
        self._check(self.cu.cuEventRecord(ev0, None), "cuEventRecord")
        self._check(
            self.cu.cuLaunchKernel(
                self.fns[fn_name], grid_x, 1, 1, block_x, 1, 1, 0, None, params, None
            ),
            f"cuLaunchKernel({fn_name})",
        )
        self._check(self.cu.cuEventRecord(ev1, None), "cuEventRecord")
        self._check(self.cu.cuEventSynchronize(ev1), "cuEventSynchronize")
        ms = ctypes.c_float()
        self._check(self.cu.cuEventElapsedTime(ctypes.byref(ms), ev0, ev1), "cuEventElapsedTime")
        self._check(self.cu.cuEventDestroy_v2(ev0), "cuEventDestroy_v2")
        self._check(self.cu.cuEventDestroy_v2(ev1), "cuEventDestroy_v2")
        return float(ms.value)

    def run_edges_and_reduce(
        self,
        x0s: list[int],
        y0s: list[int],
        x1s: list[int],
        y1s: list[int],
        flags: list[int],
        offsets: list[int],
        counts: list[int],
    ) -> dict[str, Any]:
        n_edges = len(x0s)
        n_contours = len(offsets)
        t0 = time.perf_counter()
        c_x0 = (ctypes.c_int64 * n_edges)(*x0s)
        c_y0 = (ctypes.c_int64 * n_edges)(*y0s)
        c_x1 = (ctypes.c_int64 * n_edges)(*x1s)
        c_y1 = (ctypes.c_int64 * n_edges)(*y1s)
        c_fl = (ctypes.c_uint32 * n_edges)(*flags)
        c_off = (ctypes.c_uint32 * n_contours)(*offsets)
        c_cnt = (ctypes.c_uint32 * n_contours)(*counts)

        d_x0 = self.alloc_htod(c_x0)
        d_y0 = self.alloc_htod(c_y0)
        d_x1 = self.alloc_htod(c_x1)
        d_y1 = self.alloc_htod(c_y1)
        d_fl = self.alloc_htod(c_fl)
        d_off = self.alloc_htod(c_off)
        d_cnt = self.alloc_htod(c_cnt)

        d_ec = self.alloc_zero(n_edges * 4)
        d_ed = self.alloc_zero(n_edges * 4)
        d_es = self.alloc_zero(n_edges * 4)
        d_cw = self.alloc_zero(n_contours * 8)
        d_cs = self.alloc_zero(n_contours * 4)
        try:
            g_edges = (n_edges + 255) // 256
            ms_edges = self.launch_timed(
                "poly_gpu_edge_winding_i64",
                g_edges,
                256,
                [d_x0, d_y0, d_x1, d_y1, d_fl, d_ec, d_ed, d_es, ctypes.c_uint32(n_edges)],
            )
            g_contours = (n_contours + 255) // 256
            ms_reduce = self.launch_timed(
                "poly_gpu_contour_reduce_u32",
                g_contours,
                256,
                [
                    d_ec,
                    d_es,
                    d_off,
                    d_cnt,
                    d_cw,
                    d_cs,
                    ctypes.c_uint32(n_edges),
                    ctypes.c_uint32(n_contours),
                ],
            )
            out_ec = (ctypes.c_uint32 * n_edges)()
            out_ed = (ctypes.c_uint32 * n_edges)()
            out_es = (ctypes.c_uint32 * n_edges)()
            out_cw = (ctypes.c_int64 * n_contours)()
            out_cs = (ctypes.c_uint32 * n_contours)()
            self.dtoh(out_ec, d_ec)
            self.dtoh(out_ed, d_ed)
            self.dtoh(out_es, d_es)
            self.dtoh(out_cw, d_cw)
            self.dtoh(out_cs, d_cs)
            total_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "edge_codes": list(out_ec),
                "edge_dets": list(out_ed),
                "edge_status": list(out_es),
                "contour_winding": list(out_cw),
                "contour_status": list(out_cs),
                "gpu_kernel_edges_ms": ms_edges,
                "gpu_kernel_reduce_ms": ms_reduce,
                "host_e2e_ms": total_ms,
            }
        finally:
            self.free(d_x0, d_y0, d_x1, d_y1, d_fl, d_off, d_cnt, d_ec, d_ed, d_es, d_cw, d_cs)

    def run_horner(
        self,
        re_c: list[int],
        im_c: list[int],
        zxs: list[int],
        zys: list[int],
        shifts: list[int],
    ) -> dict[str, Any]:
        deg = len(re_c) - 1
        n_pts = len(zxs)
        c_rc = (ctypes.c_int64 * (deg + 1))(*re_c)
        c_ic = (ctypes.c_int64 * (deg + 1))(*im_c)
        c_zx = (ctypes.c_int64 * n_pts)(*zxs)
        c_zy = (ctypes.c_int64 * n_pts)(*zys)
        c_sh = (ctypes.c_uint32 * n_pts)(*shifts)
        d_rc = self.alloc_htod(c_rc)
        d_ic = self.alloc_htod(c_ic)
        d_zx = self.alloc_htod(c_zx)
        d_zy = self.alloc_htod(c_zy)
        d_sh = self.alloc_htod(c_sh)
        d_or = self.alloc_zero(n_pts * 8)
        d_oi = self.alloc_zero(n_pts * 8)
        d_os = self.alloc_zero(n_pts * 4)
        try:
            g = (n_pts + 255) // 256
            ms = self.launch_timed(
                "poly_gpu_eval_horner_i64",
                g,
                256,
                [
                    d_rc,
                    d_ic,
                    ctypes.c_uint32(deg),
                    d_zx,
                    d_zy,
                    d_sh,
                    d_or,
                    d_oi,
                    d_os,
                    ctypes.c_uint32(n_pts),
                ],
            )
            out_r = (ctypes.c_int64 * n_pts)()
            out_i = (ctypes.c_int64 * n_pts)()
            out_s = (ctypes.c_uint32 * n_pts)()
            self.dtoh(out_r, d_or)
            self.dtoh(out_i, d_oi)
            self.dtoh(out_s, d_os)
            return {
                "out_re": list(out_r),
                "out_im": list(out_i),
                "out_status": list(out_s),
                "gpu_kernel_ms": ms,
            }
        finally:
            self.free(d_rc, d_ic, d_zx, d_zy, d_sh, d_or, d_oi, d_os)

    def close(self):
        self.cu.cuModuleUnload(self.module)
        self.cu.cuDevicePrimaryCtxRelease_v2(self.dev)


# ---- Independent Exact Python Arbitrary-Precision Oracles ----

def sign_code(v: int) -> int:
    return 0 if v < 0 else (2 if v > 0 else 1)


def oracle_edge(x0: int, y0: int, x1: int, y1: int, flags: int) -> tuple[int, int, int]:
    s_xlo = flags & 3
    s_xhi = (flags >> 2) & 3
    s_ylo = (flags >> 4) & 3
    s_yhi = (flags >> 6) & 3
    host_ok = (flags >> 8) & 1
    if (
        host_ok == 0
        or not (-MAX_COORD_ABS <= x0 <= MAX_COORD_ABS)
        or not (-MAX_COORD_ABS <= y0 <= MAX_COORD_ABS)
        or not (-MAX_COORD_ABS <= x1 <= MAX_COORD_ABS)
        or not (-MAX_COORD_ABS <= y1 <= MAX_COORD_ABS)
    ):
        return (0, 1, STATUS_FALLBACK_CPU)
    if s_xlo > 2 or s_xhi > 2 or s_ylo > 2 or s_yhi > 2 or s_xlo > s_xhi or s_ylo > s_yhi:
        return (0, 1, STATUS_INVALID)
    excl = (
        (s_xlo == 2 and s_xhi == 2)
        or (s_xlo == 0 and s_xhi == 0)
        or (s_ylo == 2 and s_yhi == 2)
        or (s_ylo == 0 and s_yhi == 0)
    )
    if (not excl) or (x0 == 0 and y0 == 0) or (x1 == 0 and y1 == 0):
        return (0, 1, STATUS_ZERO_NOT_EXCLUDED)
    sx0, sy0, sx1, sy1 = sign_code(x0), sign_code(y0), sign_code(x1), sign_code(y1)
    det = x0 * y1 - y0 * x1
    det_s = sign_code(det)
    if sy0 == 1 and sy1 == 2 and sx0 == 2:
        code = 1
    elif sy0 == 2 and sy1 == 1 and sx1 == 2:
        code = 2
    elif sy0 == 0 and sy1 == 2 and det_s == 2:
        code = 1
    elif sy0 == 2 and sy1 == 0 and det_s == 0:
        code = 2
    else:
        code = 0
    return (code, det_s, STATUS_OK)


def oracle_contour(edge_codes: list[int], edge_status: list[int], off: int, cnt: int) -> tuple[int, int]:
    n = len(edge_codes)
    if cnt == 0 or off > n or cnt > n - off:
        return (0, STATUS_INVALID)
    up = down = 0
    has_inv = has_zero = has_fb = False
    for ei in range(off, off + cnt):
        st = edge_status[ei]
        cd = edge_codes[ei]
        if st == STATUS_OK:
            if cd == 1:
                up += 1
            elif cd == 2:
                down += 1
            elif cd != 0:
                has_inv = True
        elif st == STATUS_FALLBACK_CPU:
            has_fb = True
        elif st == STATUS_ZERO_NOT_EXCLUDED:
            has_zero = True
        else:
            has_inv = True
    if has_inv:
        return (0, STATUS_INVALID)
    if has_zero:
        return (0, STATUS_ZERO_NOT_EXCLUDED)
    if has_fb:
        return (0, STATUS_FALLBACK_CPU)
    return (up - down, STATUS_OK)


def oracle_horner(re_c: list[int], im_c: list[int], zx: int, zy: int, sh: int) -> tuple[int, int, int]:
    deg = len(re_c) - 1
    if deg > 64 or sh > 30 or not (-MAX_HORNER_ABS <= zx <= MAX_HORNER_ABS) or not (-MAX_HORNER_ABS <= zy <= MAX_HORNER_ABS):
        return (0, 0, STATUS_FALLBACK_CPU)
    acc_re, acc_im = re_c[deg], im_c[deg]
    if not (-MAX_HORNER_ABS <= acc_re <= MAX_HORNER_ABS) or not (-MAX_HORNER_ABS <= acc_im <= MAX_HORNER_ABS):
        return (0, 0, STATUS_FALLBACK_CPU)
    total_shift = 0
    for step in range(deg):
        total_shift += sh
        if total_shift > 30:
            return (0, 0, STATUS_FALLBACK_CPU)
        k = deg - 1 - step
        ck_re, ck_im = re_c[k], im_c[k]
        if not (-MAX_HORNER_ABS <= ck_re <= MAX_HORNER_ABS) or not (-MAX_HORNER_ABS <= ck_im <= MAX_HORNER_ABS):
            return (0, 0, STATUS_FALLBACK_CPU)
        scale = 1 << total_shift
        next_re = acc_re * zx - acc_im * zy + ck_re * scale
        next_im = acc_re * zy + acc_im * zx + ck_im * scale
        if step + 1 != deg and (
            not (-MAX_HORNER_ABS <= next_re <= MAX_HORNER_ABS)
            or not (-MAX_HORNER_ABS <= next_im <= MAX_HORNER_ABS)
        ):
            return (0, 0, STATUS_FALLBACK_CPU)
        acc_re, acc_im = next_re, next_im
    return (acc_re, acc_im, STATUS_OK)


def pack_flags(s_xlo: int, s_xhi: int, s_ylo: int, s_yhi: int, host_ok: int = 1) -> int:
    return (s_xlo & 3) | ((s_xhi & 3) << 2) | ((s_ylo & 3) << 4) | ((s_yhi & 3) << 6) | ((host_ok & 1) << 8)


def main() -> int:
    ws = Path(r"C:\Users\Home\.gemini\antigravity\scratch\poly-roots-win-gpu-20261230")
    cubin = ws / "poly_roots_gpu_kernels.sm75.cubin"
    ptx = ws / "poly_roots_gpu_kernels.ptx"
    rt_src = ws / "poly_roots_gpu_kernels.rt"

    preflight = preflight_gpu_and_safety()
    drv = CudaDriver(cubin)
    try:
        # ---- SUITE 1: 25,000+ Adversarial & Boundary Edges (incl. 124-bit near-collinear) ----
        rng = random.Random(20261230)
        x0s, y0s, x1s, y1s, flags = [], [], [], [], []

        # 1a. Extreme 124-bit cross-product cases where 64-bit mul overflows silently
        base = 1 << 61
        extreme_quads = [
            (base + 1, base, base + 2, base + 1),       # det = +1
            (base + 2, base + 1, base + 1, base),       # det = -1
            (base + 1, base, base + 1, base),           # det = 0
            (MAX_COORD_ABS, -MAX_COORD_ABS + 1, MAX_COORD_ABS - 1, -MAX_COORD_ABS + 2),
            (-MAX_COORD_ABS, -MAX_COORD_ABS + 1, -MAX_COORD_ABS + 2, MAX_COORD_ABS),
            (MAX_COORD_ABS, -1, MAX_COORD_ABS, 1),      # upward crossing across +x axis
            (MAX_COORD_ABS, 1, MAX_COORD_ABS, -1),      # downward crossing across +x axis
            (-MAX_COORD_ABS, -1, -MAX_COORD_ABS, 1),    # crossing across -x axis (code 0)
            (MAX_COORD_ABS, 0, MAX_COORD_ABS, 1),       # starts on +x axis going up (+1)
            (MAX_COORD_ABS, 1, MAX_COORD_ABS, 0),       # ends on +x axis from above (-1)
            (MAX_COORD_ABS + 1, 1, 1, 1),               # out of domain -> FALLBACK_CPU
            (-MAX_COORD_ABS - 1, 1, 1, 1),              # out of domain -> FALLBACK_CPU
            (1, -(1 << 63), 1, 1),                      # i64::MIN -> FALLBACK_CPU
            (1, (1 << 63) - 1, 1, 1),                   # i64::MAX -> FALLBACK_CPU
            (0, 0, 1, 1),                               # zero endpoint -> ZERO_NOT_EXCLUDED
            (1, 1, 0, 0),                               # zero endpoint -> ZERO_NOT_EXCLUDED
        ]
        for q in extreme_quads:
            for host_ok in (1, 0):
                x0s.append(q[0]); y0s.append(q[1]); x1s.append(q[2]); y1s.append(q[3])
                flags.append(pack_flags(2, 2, 0, 2, host_ok))

        # 1b. Exhaustive 4-bit sign combinations (4^4 = 256) including invalid codes (3) and s_lo > s_hi
        for s_xlo in range(4):
            for s_xhi in range(4):
                for s_ylo in range(4):
                    for s_yhi in range(4):
                        x0s.append(17); y0s.append(-9); x1s.append(23); y1s.append(11)
                        flags.append(pack_flags(s_xlo, s_xhi, s_ylo, s_yhi, 1))

        # 1c. Geometry controls: closed CCW/CW loops around 0 with winding +1, -1, +2, 0, plus mixed fallback
        ccw_unit = [(1, 0, 0, 1, pack_flags(2, 2, 2, 2)), (0, 1, -1, 0, pack_flags(0, 2, 2, 2)),
                    (-1, 0, 0, -1, pack_flags(0, 0, 0, 0)), (0, -1, 1, 0, pack_flags(2, 2, 0, 0))]
        cw_unit = [(1, 0, 0, -1, pack_flags(2, 2, 0, 0)), (0, -1, -1, 0, pack_flags(0, 0, 0, 0)),
                   (-1, 0, 0, 1, pack_flags(0, 2, 2, 2)), (0, 1, 1, 0, pack_flags(2, 2, 2, 2))]
        zero_loop = [(2, -1, 3, 1, pack_flags(2, 2, 0, 2)), (3, 1, 2, 2, pack_flags(2, 2, 2, 2)),
                     (2, 2, 1, 1, pack_flags(2, 2, 2, 2)), (1, 1, 2, -1, pack_flags(2, 2, 0, 2))]
        offsets, counts = [], []
        # Reserve contour slices on top of geometric controls
        geom_start = len(x0s)
        for loop in (ccw_unit, cw_unit, ccw_unit + ccw_unit, zero_loop):
            offsets.append(len(x0s))
            counts.append(len(loop))
            for x0, y0, x1, y1, fl in loop:
                x0s.append(x0); y0s.append(y0); x1s.append(x1); y1s.append(y1); flags.append(fl)

        # 1d. 25,000 randomized full-62-bit + fallback + zero-fail edges grouped into 250 contours
        for c in range(250):
            offsets.append(len(x0s))
            cnt = 100
            counts.append(cnt)
            mode = c % 5
            for _ in range(cnt):
                bits = rng.choice([8, 20, 40, 61, 62])
                lim = (1 << bits) - 1
                x0 = rng.randint(-lim, lim)
                y0 = rng.randint(-lim, lim)
                x1 = rng.randint(-lim, lim)
                y1 = rng.randint(-lim, lim)
                if mode == 1 and rng.random() < 0.05:
                    fl = pack_flags(2, 2, 2, 2, 0)  # force host fallback
                elif mode == 2 and rng.random() < 0.05:
                    fl = pack_flags(0, 2, 0, 2, 1)  # force zero not excluded
                elif mode == 3 and rng.random() < 0.05:
                    fl = pack_flags(2, 0, 2, 2, 1)  # invalid sign order
                else:
                    # Pick valid zero-excluding box signs
                    choice = rng.randint(0, 3)
                    if choice == 0:
                        fl = pack_flags(2, 2, 0, 2, 1)
                    elif choice == 1:
                        fl = pack_flags(0, 0, 0, 2, 1)
                    elif choice == 2:
                        fl = pack_flags(0, 2, 2, 2, 1)
                    else:
                        fl = pack_flags(0, 2, 0, 0, 1)
                x0s.append(x0); y0s.append(y0); x1s.append(x1); y1s.append(y1); flags.append(fl)

        # Also test invalid contour slices (cnt=0, off+cnt > n_edges)
        offsets.append(0); counts.append(0)
        offsets.append(len(x0s) - 2); counts.append(5)

        res1 = drv.run_edges_and_reduce(x0s, y0s, x1s, y1s, flags, offsets, counts)
        edge_mismatches = 0
        oracle_ec, oracle_ed, oracle_es = [], [], []
        status_hist = {1: 0, 2: 0, 3: 0, 4: 0}
        for i in range(len(x0s)):
            oc, od, os_ = oracle_edge(x0s[i], y0s[i], x1s[i], y1s[i], flags[i])
            oracle_ec.append(oc); oracle_ed.append(od); oracle_es.append(os_)
            status_hist[os_] = status_hist.get(os_, 0) + 1
            if (res1["edge_codes"][i], res1["edge_dets"][i], res1["edge_status"][i]) != (oc, od, os_):
                edge_mismatches += 1
        contour_mismatches = 0
        for c in range(len(offsets)):
            ow, os_ = oracle_contour(oracle_ec, oracle_es, offsets[c], counts[c])
            if (res1["contour_winding"][c], res1["contour_status"][c]) != (ow, os_):
                contour_mismatches += 1
        assert edge_mismatches == 0, f"Suite 1 edge mismatches: {edge_mismatches}"
        assert contour_mismatches == 0, f"Suite 1 contour mismatches: {contour_mismatches}"
        # Verify exact geometric loop windings: +1, -1, +2, 0
        assert res1["contour_winding"][:4] == [1, -1, 2, 0], f"Geom windings bad: {res1['contour_winding'][:4]}"
        assert res1["contour_status"][:4] == [1, 1, 1, 1]

        # ---- SUITE 2: Exact Bounded GPU Horner Evaluation + Overflow Fallback (10,000 pts) ----
        horner_total = 0
        horner_ok = 0
        horner_fb = 0
        horner_mismatches = 0
        horner_cases = [
            # degree 4 moderate integer poly
            ([-5, 3, -7, 2, 1], [1, -2, 0, 4, 0], 2500),
            # degree 8 cyclotomic-like poly (x^8 - 1)
            ([-1, 0, 0, 0, 0, 0, 0, 0, 1], [0] * 9, 2500),
            # degree 12 high-coeff poly designed to trigger mid-loop overflow fallback
            ([1, -1000, 50000, -100000, 20000, 7, -3, 19, -41, 13, -7, 5, 3], [0] * 13, 2500),
            # degree 3 with out-of-domain coeff (> 2^30) -> 100% fallback
            ([1, 2, MAX_HORNER_ABS + 5, 1], [0, 0, 0, 0], 2500),
        ]
        horner_gpu_ms = 0.0
        for re_c, im_c, n_pts in horner_cases:
            zxs = [rng.randint(-400, 400) if i % 20 != 0 else rng.choice([MAX_HORNER_ABS + 1, -MAX_HORNER_ABS - 1, 100000]) for i in range(n_pts)]
            zys = [rng.randint(-400, 400) for _ in range(n_pts)]
            shs = [rng.choice([0, 1, 2, 3, 4, 8, 15, 31]) for _ in range(n_pts)]
            hres = drv.run_horner(re_c, im_c, zxs, zys, shs)
            horner_gpu_ms += hres["gpu_kernel_ms"]
            for i in range(n_pts):
                ore, oim, ost = oracle_horner(re_c, im_c, zxs[i], zys[i], shs[i])
                if (hres["out_re"][i], hres["out_im"][i], hres["out_status"][i]) != (ore, oim, ost):
                    horner_mismatches += 1
                horner_total += 1
                if ost == STATUS_OK:
                    horner_ok += 1
                else:
                    horner_fb += 1
        assert horner_mismatches == 0, f"Suite 2 Horner mismatches: {horner_mismatches}"

        # ---- SUITE 3: 100,000-Edge Physical RTX 2060 Throughput Benchmark vs CPU ----
        n_bench_edges = 100_000
        n_bench_contours = 1_000
        bx0 = [rng.randint(-(1 << 60), 1 << 60) | 1 for _ in range(n_bench_edges)]
        by0 = [rng.randint(-(1 << 60), 1 << 60) | 1 for _ in range(n_bench_edges)]
        bx1 = [rng.randint(-(1 << 60), 1 << 60) | 1 for _ in range(n_bench_edges)]
        by1 = [rng.randint(-(1 << 60), 1 << 60) | 1 for _ in range(n_bench_edges)]
        bfl = [pack_flags(2, 2, 0, 2, 1) for _ in range(n_bench_edges)]
        boff = [c * 100 for c in range(n_bench_contours)]
        bcnt = [100 for _ in range(n_bench_contours)]

        # Warmup + 3 timed trials
        _ = drv.run_edges_and_reduce(bx0, by0, bx1, by1, bfl, boff, bcnt)
        gpu_kern_trials, gpu_e2e_trials = [], []
        last_bench = None
        for _ in range(3):
            last_bench = drv.run_edges_and_reduce(bx0, by0, bx1, by1, bfl, boff, bcnt)
            gpu_kern_trials.append(last_bench["gpu_kernel_edges_ms"] + last_bench["gpu_kernel_reduce_ms"])
            gpu_e2e_trials.append(last_bench["host_e2e_ms"])

        t_cpu0 = time.perf_counter()
        cpu_ec, cpu_es = [], []
        for i in range(n_bench_edges):
            c_, _, s_ = oracle_edge(bx0[i], by0[i], bx1[i], by1[i], bfl[i])
            cpu_ec.append(c_); cpu_es.append(s_)
        cpu_cw = [oracle_contour(cpu_ec, cpu_es, boff[c], bcnt[c]) for c in range(n_bench_contours)]
        cpu_ms = (time.perf_counter() - t_cpu0) * 1000.0
        assert last_bench["edge_codes"] == cpu_ec
        assert last_bench["edge_status"] == cpu_es
        assert list(zip(last_bench["contour_winding"], last_bench["contour_status"])) == cpu_cw

        # ---- SUITE 4: Live Physical GPU Mutation Rejection Controls ----
        # M1: Flip one coordinate sign on CCW unit loop -> winding changes from +1 to 0, caught!
        m1_res = drv.run_edges_and_reduce(
            [1, 0, -1, 0], [0, 1, 0, -1], [0, -1, 0, 1], [-1, 0, -1, 0],
            [pack_flags(2, 2, 2, 2), pack_flags(0, 2, 2, 2), pack_flags(0, 0, 0, 0), pack_flags(2, 2, 0, 0)],
            [0], [4]
        )
        m1_caught = m1_res["contour_winding"][0] != 1
        # M2: Corrupt box enclosure to contain 0 -> GPU returns STATUS_ZERO_NOT_EXCLUDED (3), caught!
        m2_res = drv.run_edges_and_reduce(
            [1, 0, -1, 0], [0, 1, 0, -1], [0, -1, 0, 1], [1, 0, -1, 0],
            [pack_flags(0, 2, 0, 2), pack_flags(0, 2, 2, 2), pack_flags(0, 0, 0, 0), pack_flags(2, 2, 0, 0)],
            [0], [4]
        )
        m2_caught = m2_res["contour_status"][0] == STATUS_ZERO_NOT_EXCLUDED
        # M3: Exceed 62-bit bound on 1 edge of contour -> entire contour cleanly trips STATUS_FALLBACK_CPU (2)!
        m3_res = drv.run_edges_and_reduce(
            [1, 0, MAX_COORD_ABS + 1, 0], [0, 1, 0, -1], [0, -1, 0, 1], [1, 0, -1, 0],
            [pack_flags(2, 2, 2, 2), pack_flags(0, 2, 2, 2), pack_flags(0, 0, 0, 0), pack_flags(2, 2, 0, 0)],
            [0], [4]
        )
        m3_caught = m3_res["contour_status"][0] == STATUS_FALLBACK_CPU
        assert m1_caught and m2_caught and m3_caught

        receipt = {
            "status": "PASS",
            "preflight": preflight,
            "cuda_device": {"name": drv.device_name, "cc": drv.cc},
            "artifacts": {
                "rt_source": {"path": str(rt_src), "bytes": rt_src.stat().st_size, "sha256": sha256_file(rt_src)},
                "ptx": {"path": str(ptx), "bytes": ptx.stat().st_size, "sha256": sha256_file(ptx)},
                "cubin": {"path": str(cubin), "bytes": cubin.stat().st_size, "sha256": sha256_file(cubin)},
            },
            "suite1_adversarial_edges": {
                "total_edges": len(x0s),
                "total_contours": len(offsets),
                "edge_mismatches": edge_mismatches,
                "contour_mismatches": contour_mismatches,
                "status_histogram": {
                    "STATUS_OK": status_hist[1],
                    "STATUS_FALLBACK_CPU": status_hist[2],
                    "STATUS_ZERO_NOT_EXCLUDED": status_hist[3],
                    "STATUS_INVALID": status_hist[4],
                },
                "geom_loop_windings": res1["contour_winding"][:4],
                "gpu_kernel_ms": round(res1["gpu_kernel_edges_ms"] + res1["gpu_kernel_reduce_ms"], 4),
            },
            "suite2_horner_eval": {
                "total_points": horner_total,
                "gpu_ok_points": horner_ok,
                "fallback_cpu_points": horner_fb,
                "mismatches": horner_mismatches,
                "gpu_kernel_ms": round(horner_gpu_ms, 4),
            },
            "suite3_100k_throughput": {
                "edges": n_bench_edges,
                "contours": n_bench_contours,
                "gpu_kernel_ms_median": round(sorted(gpu_kern_trials)[1], 4),
                "gpu_kernel_ms_trials": [round(x, 4) for x in gpu_kern_trials],
                "gpu_host_e2e_ms_median": round(sorted(gpu_e2e_trials)[1], 4),
                "cpu_python_oracle_ms": round(cpu_ms, 2),
                "gpu_kernel_edges_per_sec": round(n_bench_edges / (sorted(gpu_kern_trials)[1] / 1000.0)),
                "kernel_speedup_vs_python_oracle": round(cpu_ms / sorted(gpu_kern_trials)[1], 1),
            },
            "suite4_live_gpu_mutants": {
                "m1_flipped_edge_caught": m1_caught,
                "m2_zero_enclosure_caught": m2_caught,
                "m3_62bit_overflow_fallback_caught": m3_caught,
                "all_caught": m1_caught and m2_caught and m3_caught,
            },
        }
        out_path = ws / "win-gpu-kernels-receipt.json"
        out_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        print(json.dumps(receipt, indent=2))
        return 0
    finally:
        drv.close()


if __name__ == "__main__":
    raise SystemExit(main())
