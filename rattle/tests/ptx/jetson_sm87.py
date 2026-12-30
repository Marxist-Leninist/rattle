#!/usr/bin/env python3
# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify `emit_ptx --target sm_87` PTX + `ptxas --gpu-name=sm_87` CUBIN on physical Jetson Orin hardware."""

from __future__ import annotations

import ctypes as C
import math
from fractions import Fraction

def fma_rn_bf16(a: float, b: float, c: float) -> int:
    """Exact single-rounding IEEE-754 BF16 FMA (round-to-nearest-ties-to-even)."""
    exact = Fraction(a) * Fraction(b) + Fraction(c)
    if exact == 0:
        return 0
    sign_bit = 0x8000 if exact < 0 else 0
    mag = -exact if exact < 0 else exact
    n, d = mag.numerator, mag.denominator
    e = n.bit_length() - d.bit_length()
    if e >= 0:
        if n < (d << e):
            e -= 1
    else:
        if (n << (-e)) < d:
            e -= 1
    shift = 7 - e if e >= -126 else 133
    scaled = mag * (1 << shift) if shift >= 0 else mag / (1 << (-shift))
    q, rem = divmod(scaled.numerator, scaled.denominator)
    twice_rem = rem * 2
    if twice_rem > scaled.denominator or (twice_rem == scaled.denominator and (q & 1)):
        q += 1
    if e < -126:
        if q >= 128:
            return sign_bit | (1 << 7)
        return sign_bit | q
    if q >= 256:
        q >>= 1
        e += 1
    if e > 127:
        return sign_bit | 0x7F80
    return sign_bit | ((e + 127) << 7) | (q & 0x7F)

def fma_rn_f32(a: float, b: float, c: float) -> float:
    """Exact IEEE-754 binary32 fused multiply-add (round-to-nearest-ties-to-even), Python 3.10+."""
    if hasattr(math, "fma"):
        return struct.unpack("<f", struct.pack("<f", math.fma(a, b, c)))[0]
    exact = Fraction(a) * Fraction(b) + Fraction(c)
    if exact == 0:
        return 0.0
    sign = -1.0 if exact < 0 else 1.0
    mag = -exact if exact < 0 else exact
    # Find floor(log2(mag))
    n, d = mag.numerator, mag.denominator
    e = n.bit_length() - d.bit_length()
    if e >= 0:
        if n < (d << e):
            e -= 1
    else:
        if (n << (-e)) < d:
            e -= 1
    # Binary32 normal/subnormal exponent clamping
    shift = 23 - e if e >= -126 else 149
    if shift >= 0:
        scaled = mag * (1 << shift)
    else:
        scaled = mag / (1 << (-shift))
    q, rem = divmod(scaled.numerator, scaled.denominator)
    twice_rem = rem * 2
    if twice_rem > scaled.denominator or (twice_rem == scaled.denominator and (q & 1)):
        q += 1
    val = math.ldexp(float(q), -shift)
    return struct.unpack("<f", struct.pack("<f", sign * val))[0]

import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def load_cuda():
    if os.name == "nt":
        return C.WinDLL("nvcuda.dll")
    for cand in (
        "libcuda.so.1",
        "/usr/lib/aarch64-linux-gnu/libcuda.so.1",
        "/usr/lib/aarch64-linux-gnu/nvidia/libcuda.so.1",
        "/usr/lib/aarch64-linux-gnu/tegra/libcuda.so.1",
        "/opt/nvidia/l4t-gpu-libs/nvgpu/libcuda.so.1",
    ):
        try:
            return C.CDLL(cand)
        except OSError:
            pass
    raise RuntimeError("libcuda.so.1 not found")


def find_ptxas() -> str | None:
    for cand in (os.environ.get("PTXAS"), shutil.which("ptxas"), "/usr/local/cuda/bin/ptxas"):
        if cand and Path(cand).is_file():
            return cand
    return None


def f32_to_bf16(v: float) -> int:
    u = struct.unpack("<I", struct.pack("<f", v))[0]
    if (u & 0x7FFF_FFFF) > 0x7F80_0000:
        return (u >> 16) | 0x0040
    rounding = 0x7FFF + ((u >> 16) & 1)
    return ((u + rounding) >> 16) & 0xFFFF


def bf16_to_f32(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (b & 0xFFFF) << 16))[0]


def main() -> int:
    if len(sys.argv) != 2:
        sys.exit("usage: jetson_sm87.py JETSON_SM87.ptx")
    ptx_path = Path(sys.argv[1])
    ptx_bytes = ptx_path.read_bytes()
    assert b".target sm_87" in ptx_bytes, "expected .target sm_87"

    ptxas = find_ptxas()
    image_bytes = ptx_bytes + b"\0"
    mode = "PTX-JIT"
    if ptxas:
        with tempfile.TemporaryDirectory(prefix="rattle_sm87_") as td:
            cubin_path = Path(td) / "jetson_sm87.sm87.cubin"
            res = subprocess.run(
                [ptxas, "--gpu-name=sm_87", "-O3", "-v", "-o", str(cubin_path), str(ptx_path)],
                capture_output=True,
                text=True,
                check=True,
            )
            info = (res.stdout + res.stderr).strip()
            for line in info.splitlines():
                if "spill" in line.lower() or "registers" in line.lower() or "function" in line.lower():
                    print("[ptxas]", line.strip())
            if "spill stores" in info and "0 bytes spill stores" not in info:
                raise RuntimeError("unexpected register spill in sm_87 cubin:\n" + info)
            image_bytes = cubin_path.read_bytes()
            mode = f"CUBIN ({len(image_bytes)} B, 0 spills)"

    drv = load_cuda()
    def call(fn: str, *args) -> None:
        rc = getattr(drv, fn)(*args)
        if rc != 0:
            raise RuntimeError(f"{fn} failed: CUDA error {rc}")

    call("cuInit", 0)
    dev, ctx = C.c_int(), C.c_void_p()
    call("cuDeviceGet", C.byref(dev), 0)
    name = C.create_string_buffer(256)
    call("cuDeviceGetName", name, 256, dev)
    major, minor, integrated = C.c_int(), C.c_int(), C.c_int()
    call("cuDeviceGetAttribute", C.byref(major), 75, dev)
    call("cuDeviceGetAttribute", C.byref(minor), 76, dev)
    call("cuDeviceGetAttribute", C.byref(integrated), 18, dev)
    call("cuDevicePrimaryCtxRetain", C.byref(ctx), dev)
    call("cuCtxSetCurrent", ctx)

    try:
        mod = C.c_void_p()
        log = C.create_string_buffer(8192)
        opts = (C.c_int * 2)(5, 6)
        vals = (C.c_void_p * 2)(C.addressof(log), len(log))
        rc = drv.cuModuleLoadDataEx(C.byref(mod), image_bytes, 2, opts, vals)
        if rc != 0:
            raise RuntimeError(f"cuModuleLoadDataEx failed ({rc}): {log.value.decode()}")

        def alloc(data: bytes) -> C.c_uint64:
            ptr = C.c_uint64()
            call("cuMemAlloc_v2", C.byref(ptr), C.c_size_t(len(data)))
            call("cuMemcpyHtoD_v2", ptr, data, C.c_size_t(len(data)))
            return ptr

        def read(ptr: C.c_uint64, nbytes: int) -> bytes:
            buf = C.create_string_buffer(nbytes)
            call("cuMemcpyDtoH_v2", buf, ptr, C.c_size_t(nbytes))
            return buf.raw

        def launch(kname: str, args: list, n: int) -> None:
            fn = C.c_void_p()
            call("cuModuleGetFunction", C.byref(fn), mod, kname.encode())
            ptrs = (C.c_void_p * len(args))(*(C.addressof(a) for a in args))
            call("cuLaunchKernel", fn, (n + 127) // 128, 1, 1, 128, 1, 1, 0, None, ptrs, None)
            call("cuCtxSynchronize")

        # 1. sm87_fma_div (ld.global.nc.f32 + fma.rn.f32 + div.rn.f32)
        n = 256
        a_v = [float(i + 1) * 0.375 for i in range(n)]
        b_v = [float((i % 17) + 1) * 0.5 for i in range(n)]
        c_v = [float(i - 100) * 0.125 for i in range(n)]
        da, db, dc = alloc(struct.pack(f"<{n}f", *a_v)), alloc(struct.pack(f"<{n}f", *b_v)), alloc(struct.pack(f"<{n}f", *c_v))
        dfma, ddiv = alloc(bytes(4 * n)), alloc(bytes(4 * n))
        launch("sm87_fma_div", [da, db, dc, dfma, ddiv, C.c_uint32(n)], n)
        got_fma = struct.unpack(f"<{n}f", read(dfma, 4 * n))
        got_div = struct.unpack(f"<{n}f", read(ddiv, 4 * n))
        for i in range(n):
            exp_fma = fma_rn_f32(a_v[i], b_v[i], c_v[i])
            exp_fma_f32 = struct.unpack("<f", struct.pack("<f", exp_fma))[0]
            exp_div_f32 = struct.unpack("<f", struct.pack("<f", exp_fma_f32 / b_v[i]))[0]
            assert struct.pack("<f", got_fma[i]) == struct.pack("<f", exp_fma_f32), f"fma mismatch @{i}"
            assert struct.pack("<f", got_div[i]) == struct.pack("<f", exp_div_f32), f"div mismatch @{i}"

        # 2. sm87_nc_prmt_bits (ld.global.nc.{u8,u16,u32,u64} + prmt.b32 + mov.b32)
        u8s = bytes((i * 7 + 3) & 0xFF for i in range(n))
        u16s = struct.pack(f"<{n}H", *((i * 257 + 11) & 0xFFFF for i in range(n)))
        u32_vals = [(0x10203040 + i * 0x01020304) & 0xFFFF_FFFF for i in range(n)]
        u64_vals = [(0xA5A50000_12345678 + i * 0x100000003) & 0xFFFF_FFFF_FFFF_FFFF for i in range(n)]
        du8, du16 = alloc(u8s), alloc(u16s)
        du32, du64 = alloc(struct.pack(f"<{n}I", *u32_vals)), alloc(struct.pack(f"<{n}Q", *u64_vals))
        dout = alloc(bytes(16 * n))
        launch("sm87_nc_prmt_bits", [du8, du16, du32, du64, dout, C.c_uint32(n)], n)
        got_words = struct.unpack(f"<{4 * n}I", read(dout, 16 * n))
        for i in range(n):
            b0 = (i * 7 + 3) & 0xFF
            h0 = (i * 257 + 11) & 0xFFFF
            w0 = u32_vals[i]
            q0 = u64_vals[i]
            swapped = int.from_bytes(w0.to_bytes(4, "little")[::-1], "little")
            assert got_words[4 * i] == ((b0 + (h0 << 8)) & 0xFFFF_FFFF)
            assert got_words[4 * i + 1] == swapped
            assert got_words[4 * i + 2] == w0
            assert got_words[4 * i + 3] == ((q0 ^ (q0 >> 32)) & 0xFFFF_FFFF)

        # 3. sm87_bf16_sfu (fma.rn.bf16 + bf16<->f32 + rsqrt.approx.f32 + ex2.approx.f32)
        bx = [f32_to_bf16(0.25 + 0.25 * (i % 32)) for i in range(n)]
        by = [f32_to_bf16(-2.0 + 0.125 * (i % 32)) for i in range(n)]
        bz = [f32_to_bf16(1.0) for _ in range(n)]
        dbx, dby, dbz = alloc(struct.pack(f"<{n}H", *bx)), alloc(struct.pack(f"<{n}H", *by)), alloc(struct.pack(f"<{n}H", *bz))
        dob, dos = alloc(bytes(2 * n)), alloc(bytes(8 * n))
        launch("sm87_bf16_sfu", [dbx, dby, dbz, dob, dos, C.c_uint32(n)], n)
        got_bf = struct.unpack(f"<{n}H", read(dob, 2 * n))
        got_sfu = struct.unpack(f"<{2 * n}f", read(dos, 8 * n))
        max_rsqrt_rel = 0.0
        max_ex2_rel = 0.0
        for i in range(n):
            xf, yf, zf = bf16_to_f32(bx[i]), bf16_to_f32(by[i]), bf16_to_f32(bz[i])
            exp_bf = fma_rn_bf16(xf, yf, zf)
            assert got_bf[i] == exp_bf, f"bf16 fma mismatch @{i}: got {got_bf[i]:#x} != {exp_bf:#x}"
            ref_rsqrt = 1.0 / math.sqrt(xf)
            ref_ex2 = 2.0 ** yf
            max_rsqrt_rel = max(max_rsqrt_rel, abs(got_sfu[2 * i] - ref_rsqrt) / abs(ref_rsqrt))
            max_ex2_rel = max(max_ex2_rel, abs(got_sfu[2 * i + 1] - ref_ex2) / abs(ref_ex2))
        assert max_rsqrt_rel < 1e-5, f"rsqrt rel err {max_rsqrt_rel}"
        assert max_ex2_rel < 1e-5, f"ex2 rel err {max_ex2_rel}"

        print(
            f"{name.value.decode()} (sm_{major.value}{minor.value}, integrated={bool(integrated.value)}) [{mode}]: "
            f"ALL PASS — fma_div 256/256 bit-exact, nc_prmt_bits 256/256 bit-exact, "
            f"bf16_fma 256/256 bit-exact, rsqrt max_rel={max_rsqrt_rel:.2e}, ex2 max_rel={max_ex2_rel:.2e}"
        )
    finally:
        drv.cuDevicePrimaryCtxRelease_v2(dev)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
