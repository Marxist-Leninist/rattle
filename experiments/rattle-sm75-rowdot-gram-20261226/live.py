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
from itertools import product
import random
import struct

BATCH = 2048
GUARD = 64
THREADS = 128
SENTINEL = 0x7FC0A5A5


def corpus():
    # Same order and values as finite-moments-gram/oracle.py (493211f966bd).
    rng = random.Random(20261226)
    small = [x for n in range(4) for x in product((-256, -1, 0, 1, 256), repeat=n)]
    cases = [(a, b) for a in small for b in small if len(a) == len(b)]
    cases += [(tuple(rng.randint(-256, 256) for _ in range(n)),
               tuple(rng.randint(-256, 256) for _ in range(n)))
              for n in range(1, 65) for _ in range(24)]
    cases += [(a, b) for n in (1, 2, 32, 64)
              for a in [(0,)*n, tuple(256 if i % 2 else -256 for i in range(n))]
              for b in [(0,)*n, tuple(-x for x in a)]]
    if len(cases) != 17828:
        raise RuntimeError("Corpus size changed")
    return cases


def pack(pairs):
    """Build six pairs of FP32 rows per input. Padding represents absent observations."""
    if not 1 <= len(pairs) <= BATCH:
        raise ValueError("Batch size outside 1..2048")
    for x, y in pairs:
        if len(x) != len(y) or len(x) > 64:
            raise ValueError("Mismatched lengths or >64 observations")
        if any(type(v) is not int or abs(v) > 256 for row in (x, y) for v in row):
            raise ValueError("Expected Python integers between -256 and 256")
    width = max(1, max(len(x) for x, y in pairs))
    a = np.zeros((len(pairs), 6, width), np.float32)
    b = np.zeros_like(a)
    for i, (x, y) in enumerate(pairs):
        n = len(x)
        u = [v+256 for v in x]
        v = [w+256 for w in y]
        ones = [1]*n
        a[i, :, :n] = (ones, u, v, u, u, v)
        b[i, :, :n] = (ones, ones, ones, u, v, v)
    return a.reshape(-1, width), b.reshape(-1, width)


def check_digest(blob):
    if hashlib.sha256(blob).hexdigest() != EXPECTED:
        raise ValueError("Unexpected cubin SHA-256")


def expected(x, y):
    u, v = [[t+256 for t in row] for row in (x, y)]
    return (len(x), sum(u), sum(v), sum(t*t for t in u),
            sum(t*w for t, w in zip(u, v)), sum(t*t for t in v))


def pairwise(x, y):
    return sum((x[i]-x[j])*(y[i]-y[j]) for i in range(len(x)) for j in range(i))


def validate(x, y, row):
    # Do not round/truncate GPU results before comparing them to exact integers.
    ref = expected(x, y)
    if tuple(map(float, row)) != ref:
        raise ValueError("Raw moment mismatch")
    n, sx, sy, xx, xy, yy = map(int, row)
    gram = (n*xx - sx*sx, n*xy - sx*sy, n*yy - sy*sy)
    if gram != (pairwise(x, x), pairwise(x, y), pairwise(y, y)):
        raise ValueError("Centred Gram mismatch")
    dx, c, dy = gram
    if dx < 0 or dy < 0 or c*c > dx*dy:
        raise ValueError("PSD violation")
    return gram


def negative_tests(blob):
    bad = bytearray(blob)
    bad[1859] ^= 8
    tests = [(check_digest, (bad,))]
    for pair in [((0,), ()), ((0,)*65, (1,)*65), ((257,), (0,)),
                 ((0,), (-257,)), ((0,), (1.0,)), ((False,), (1,))]:
        tests.append((pack, ([pair],)))
    x, y = (256, -256), (-256, 256)
    for i in range(6):
        altered = list(expected(x, y))
        altered[i] += 1
        tests.append((validate, (x, y, altered)))
    for f, args in tests:
        try:
            f(*args)
        except ValueError:
            continue
        raise RuntimeError(f"Corruption accepted by {f.__name__}")
    return len(tests)


def qualify(submit):
    cases = corpus()
    results = {}
    for name, data in [('oracle', cases), ('bounds', [
            ((256,)*64, (256,)*64), ((-256,)*64, (-256,)*64),
            ((256,)*64, (-256,)*64), ((256,)*63+(255,), (256,)*64),
            ((-256, 256)*32, (256, -256)*32), ((), ()),
            ((0,)*64, (1,)*64)])]:
        digest = hashlib.sha256()
        calls = fmas = peak = nrows = 0
        for start in range(0, len(data), BATCH):
            batch = data[start:start+BATCH]
            a, b = pack(batch)
            answer = submit(a, b)
            if answer.shape != (len(batch)*6,) or answer.dtype != np.float32:
                raise RuntimeError("Wrong launch output type or dimensions")
            for (x, y), row in zip(batch, answer.reshape(-1, 6)):
                gram = validate(x, y, row)
                digest.update(struct.pack('<6I3q', *map(int, row), *gram))
            calls += 1
            fmas += a.size
            nrows += a.shape[0]
            peak = max(peak, int(answer.max()))
        results[name] = dict(pairs=len(data), calls=calls, raw_moments=nrows,
                             centred_checks=3*len(data), psd_checks=len(data), padded_fmas=fmas,
                             peak_raw_integer=peak, mismatches=0, result_sha256=digest.hexdigest())
    if results['bounds']['peak_raw_integer'] != 2**24:
        raise RuntimeError("Missing inclusive FP32 limit test")
    return results



EXPECTED = "00017864dc3a4ac835c247207d31d3ec68a074a0223bfaf455b601d5b2f22cb9"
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
        dx, dz, dy = D(), D(), D()
        for arr in (dx, dz):
            alloc(C.byref(arr), 4 * BATCH * 6 * 64)
        alloc(C.byref(dy), 4 * (BATCH * 6 + 2*GUARD + 2*THREADS))
        guards = 0

        def submit(a, b):
            nonlocal guards
            m, k = a.shape
            if b.shape != a.shape or not (1 <= m <= BATCH*6 and 1 <= k <= 64):
                raise ValueError("Shape outside allocated bounds")
            for ptr, host in ((dx, a), (dz, b)):
                if not host.flags.c_contiguous or host.dtype != np.float32:
                    raise ValueError("Expected contiguous FP32")
                upload(ptr, host.ctypes.data, host.nbytes)
            blocks = (m+THREADS-1)//THREADS + 1
            y = np.full(blocks*THREADS + GUARD*2, SENTINEL, np.uint32)
            upload(dy, y.ctypes.data, y.nbytes)
            vals = (D(dy.value + GUARD*4), dx, dz, U(k), C.c_float(0), U(m))
            args = (P * len(vals))(*(C.addressof(v) for v in vals))
            launch(fn, blocks, 1, 1, THREADS, 1, 1, 0, None, args, None)
            sync()
            download(y.ctypes.data, dy, y.nbytes)
            for region in (y[:GUARD], y[GUARD+m:]):
                if np.any(region != SENTINEL):
                    raise RuntimeError("Out-of-range write")
                guards += len(region)
            return y[GUARD:GUARD+m].view(np.float32)

        results = qualify(submit)
        return dict(results, gpu=gpu.value.decode(), sm=75, checked_canary_words=guards,
                    damaged_canaries=0, driver='libcuda', fallback_rows=0)
    finally:
        bind(cuda, "cuCtxDestroy_v2", P)(ctx)


def main(path, cpu_only):
    blob = path.read_bytes()
    check_digest(blob)
    rejected = negative_tests(blob)
    if cpu_only:
        result = qualify(lambda a, b: np.sum(a*b, axis=1, dtype=np.float32))
        result.update(driver='NumPy layout check only', gpu=None)
    else:
        disasm = subprocess.check_output(["cuobjdump", "-sass", str(path)], text=True)
        lines = [" ".join(s.split()) for s in disasm.splitlines()
                 if re.search(r"IMAD\.WIDE|FFMA|@P0 EXIT|STG\.E|BRA|LDG\.E", s)]
        if not re.search(r"IMAD\.WIDE\S*\s+R4,\s*R8,\s*R7,", disasm) or disasm.count('FFMA') != 1:
            raise ValueError(f"Unexpected row address or arithmetic: {lines}")
        result = check_driver(blob)
        result.update(disassembly=lines)
    result.update(cubin_sha256=EXPECTED, negative_checks=rejected)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    if len(sys.argv) != 2 and not (len(sys.argv) == 3 and sys.argv[2] == "--cpu-only"):
        raise SystemExit("usage: live.py rowdot.cubin [--cpu-only]")
    main(Path(sys.argv[1]), len(sys.argv) == 3)
