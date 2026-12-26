#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check the exact Rattle cubin on an idle sm_75 device using the CUDA driver."""
import ctypes as C
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

EXPECTED = "3cdd88b4d1e5d18bc8907fbb28e39e17c565596044e54afdc32b3abb7323158d"
P, I, U, D, S = C.c_void_p, C.c_int, C.c_uint, C.c_uint64, C.c_size_t
PTR = C.POINTER


def bind(cuda, name, *types):
    fn = getattr(cuda, name)
    fn.argtypes = types
    fn.restype = I

    def checked(*args):
        rc = fn(*args)
        if rc:
            raise RuntimeError(f"{name} returned CUDA error {rc}")
    return checked


def check_driver(cubin):
    cuda = C.CDLL("libcuda.so.1")
    bind(cuda, "cuInit", U)(0)
    device = I()
    bind(cuda, "cuDeviceGet", PTR(I), I)(C.byref(device), 0)
    gpu = C.create_string_buffer(128)
    bind(cuda, "cuDeviceGetName", C.c_char_p, I, I)(gpu, len(gpu), device)
    cc = []
    for attr in (75, 76):
        v = I()
        bind(cuda, "cuDeviceGetAttribute", PTR(I), I, I)(C.byref(v), attr, device)
        cc.append(v.value)
    if cc != [7, 5]:
        raise RuntimeError("This image is restricted to compute capability 7.5")
    ctx, mod, fn = P(), P(), P()
    alloc = bind(cuda, "cuMemAlloc_v2", PTR(D), S)
    upload = bind(cuda, "cuMemcpyHtoD_v2", D, P, S)
    download = bind(cuda, "cuMemcpyDtoH_v2", P, D, S)
    launch = bind(cuda, "cuLaunchKernel", P, U, U, U, U, U, U, U, P, PTR(P), PTR(P))
    sync = bind(cuda, "cuCtxSynchronize")
    bind(cuda, "cuCtxCreate_v2", PTR(P), U, I)(C.byref(ctx), 0, device)
    try:
        buf = C.create_string_buffer(cubin)
        bind(cuda, "cuModuleLoadData", PTR(P), P)(C.byref(mod), buf)
        bind(cuda, "cuModuleGetFunction", PTR(P), P, C.c_char_p)(C.byref(fn), mod, b"rgpu_tensor_f32")
        rng = np.random.default_rng(12345)
        lengths = (1, 2, 7, 31, 32, 33, 127, 128, 129, 255, 256, 257, 1025, 8191, 65537)
        deltas = (0.125, 0.75, 1.0, 4.0, 2.0**-145)
        threads = 128
        guard = 32
        size = max(lengths) + guard * 2 + threads
        dx, dz, dy = D(), D(), D()
        for arr in (dx, dz, dy):
            alloc(C.byref(arr), 4 * size)
        tests = points = canaries = mismatches = damaged = 0
        for delta in deltas:
            for n in lengths:
                blocks = (n + threads - 1) // threads
                span = blocks * threads
                x = rng.uniform(-4, 4, span).astype(np.float32)
                z = rng.uniform(-4, 4, span).astype(np.float32)
                if n >= 7:
                    x[:7] = 0
                    d = np.float32(delta)
                    z[:7] = [0, d, -d, np.nextafter(d, np.float32(0)), np.nextafter(-d, np.float32(0)),
                             np.nextafter(d, np.float32(8)), np.nextafter(-d, np.float32(-8))]
                if n >= 31:
                    # Subnormal operands, normal operands with a subnormal difference, signed zero.
                    tiny = np.float32(2.0**-149)
                    normal = np.float32(2.0**-126)
                    x[7:15] = [0, 0, tiny, -tiny, normal, -normal, 0, -0.0]
                    z[7:15] = [tiny, -tiny, 0, 0, normal + tiny, -normal - tiny, -0.0, 0]
                expected = np.clip(z[:n] - x[:n], -delta, delta)
                y = np.full(span + 2 * guard, 0x7FC0A5A5, np.uint32)
                for dest, values in ((dx, x), (dz, z), (dy, y)):
                    upload(dest, values.ctypes.data, values.nbytes)
                vals = (D(dy.value + guard * 4), dx, dz, C.c_float(-delta), C.c_float(delta), U(n))
                args = (P * len(vals))(*(C.addressof(value) for value in vals))
                launch(fn, blocks, 1, 1, threads, 1, 1, 0, None, args, None)
                sync()
                download(y.ctypes.data, dy, y.nbytes)
                mismatches += int(np.count_nonzero(y[guard:guard+n] != expected.view(np.uint32)))
                for region in (y[:guard], y[guard+n:]):
                    damaged += int(np.count_nonzero(region != 0x7FC0A5A5))
                    canaries += len(region)
                tests += 1
                points += n
        if mismatches or damaged:
            raise RuntimeError(f"mismatches={mismatches}, canary damage={damaged}")
        return dict(gpu=gpu.value.decode(), sm=75, lengths=lengths, deltas=deltas, tests=tests,
                    fp32_values=points, bitwise_mismatches=mismatches,
                    canary_words=canaries, damaged_canaries=damaged)
    finally:
        bind(cuda, "cuCtxDestroy_v2", P)(ctx)


def main(path):
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != EXPECTED:
        raise ValueError("Unexpected cubin SHA-256")
    disasm = subprocess.check_output(["cuobjdump", "-sass", str(path)], text=True)
    lines = [" ".join(s.split()) for s in disasm.splitlines() if re.search(r"FADD|FMNMX|@P0 EXIT|STG\.E", s)]
    if not re.search(r"FADD\s+R0,\s*R4,\s*-R3", disasm) or disasm.count("FMNMX") != 2 or "FMNMX.FTZ" in disasm:
        raise ValueError(f"Unexpected SASS arithmetic: {lines}")
    result = check_driver(blob)
    result.update(cubin_sha256=EXPECTED, disassembly=lines)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
