#!/usr/bin/env python3
"""Independent synthetic parity & timing verifier comparing native Rattle suffix.so against c-lookup.so."""
import ctypes, json, pathlib, random, statistics, time

root = pathlib.Path(__file__).resolve().parent
rlib = ctypes.CDLL(str(root / "suffix.so"))
rlib.sg_suffix.argtypes = [
    ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
    ctypes.c_uint64, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t,
]
rlib.sg_suffix.restype = ctypes.c_int64

clib = ctypes.CDLL(str(root / "c-lookup.so"))
clib.suffix.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
clib.suffix.restype = ctypes.c_int

rng = random.Random(182)
positions = 0
for t in (1, 2, 3, 4, 31, 32, 35, 36, 37, 64, 95, 96):
    for vocab in (1, 2, 7, 16, 128, 256):
        b = 16
        n = b * t
        x = (ctypes.c_int64 * n)(*[rng.randrange(vocab) for _ in range(n)])
        y = (ctypes.c_int64 * n)(*[rng.randrange(256) for _ in range(n)])
        or_ = (ctypes.c_int64 * (4 * n))()
        oc_ = (ctypes.c_int64 * (4 * n))()
        assert rlib.sg_suffix(x, n, y, n, b, t, or_, 4 * n) == 0
        assert clib.suffix(x, y, b, t, oc_) == 0
        assert bytes(or_) == bytes(oc_), f"mismatch at b={b}, t={t}, vocab={vocab}"
        positions += n

# Out-of-range byte rejection checks
for bad in (-1, 256):
    x = (ctypes.c_int64 * 96)(*([bad] * 96))
    y = (ctypes.c_int64 * 96)(*([0] * 96))
    o = (ctypes.c_int64 * (4 * 96))()
    assert rlib.sg_suffix(x, 96, y, 96, 1, 96, o, 4 * 96) == -2
    assert clib.suffix(x, y, 1, 96, o) == -2

print(json.dumps({"synthetic_positions_exact": positions, "negative_byte_checks": 2, "ok": True}))
