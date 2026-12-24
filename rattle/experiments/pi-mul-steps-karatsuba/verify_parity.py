#!/usr/bin/env python3
import ctypes
import pathlib as P
import random

root = P.Path(__file__).resolve().parent

def load_libs():
    mul_fast = ctypes.CDLL(str(root / "mul_fast.so"))
    c_lib = ctypes.CDLL(str(root / "c.so"))
    kara = ctypes.CDLL(str(root / "karatsuba.so"))
    sb_c = ctypes.CDLL(str(root / "schoolbook_c.so"))

    u64p = ctypes.POINTER(ctypes.c_uint64)
    for fn in (mul_fast.sg_mul3, c_lib.sg_mul3):
        fn.argtypes = [u64p, ctypes.c_size_t, u64p, ctypes.c_size_t, ctypes.c_uint64]
        fn.restype = ctypes.c_int64
    for fn in (kara.sg_mul_karatsuba, kara.sg_mul_schoolbook):
        fn.argtypes = [u64p, ctypes.c_size_t, ctypes.c_uint64]
        fn.restype = ctypes.c_int64
    sb_c.c_mul_schoolbook.argtypes = [u64p, ctypes.c_uint64]
    sb_c.c_mul_schoolbook.restype = ctypes.c_int64
    return mul_fast, c_lib, kara, sb_c

def verify_mul3(mul_fast, c_lib):
    rng = random.Random(20261224)
    M32 = (1 << 32) - 1
    edges = [
        (0, 0, 0, 0, 0, 0),
        (1, 0, 0, 1, 0, 0),
        (M32, M32, M32, M32, M32, M32),
        (M32, 0, M32, 0, M32, M32),
        (M32, M32, 0, M32, M32, 0),
        (1 << 31, 1 << 31, 1 << 31, 1 << 31, 1 << 31, 1 << 31),
    ]
    rows_list = list(edges) + [
        tuple(rng.getrandbits(32) for _ in range(6)) for _ in range(2000)
    ]
    for row in rows_list[:200]:
        inp = (ctypes.c_uint64 * 6)(*row)
        out_r = (ctypes.c_uint64 * 6)()
        out_c = (ctypes.c_uint64 * 6)()
        assert mul_fast.sg_mul3(inp, 6, out_r, 6, 1) == 0
        assert c_lib.sg_mul3(inp, 6, out_c, 6, 1) == 0
        got_r = [out_r[i] for i in range(6)]
        got_c = [out_c[i] for i in range(6)]
        assert got_r == got_c, f"single mismatch: {got_r} != {got_c}"
        a = row[0] + (row[1] << 32) + (row[2] << 64)
        b = row[3] + (row[4] << 32) + (row[5] << 64)
        prod = a * b
        exp = [(prod >> (32 * k)) & M32 for k in range(6)]
        assert got_r == exp, f"math mismatch: {got_r} != {exp}"

    bad = (ctypes.c_uint64 * 6)(0, 0, 1 << 32, 1, 0, 0)
    out6 = (ctypes.c_uint64 * 6)()
    assert mul_fast.sg_mul3(bad, 6, out6, 6, 1) == -2
    assert c_lib.sg_mul3(bad, 6, out6, 6, 1) == -2
    assert mul_fast.sg_mul3(bad, 6, out6, 6, 0) == -1
    assert c_lib.sg_mul3(bad, 6, out6, 6, 0) == -1
    assert mul_fast.sg_mul3(bad, 5, out6, 6, 1) == -1
    assert c_lib.sg_mul3(bad, 5, out6, 6, 1) == -1

    nrows = len(rows_list)
    flat = [x for r in rows_list for x in r]
    inp_b = (ctypes.c_uint64 * (nrows * 6))(*flat)
    out_rb = (ctypes.c_uint64 * (nrows * 6))()
    out_cb = (ctypes.c_uint64 * (nrows * 6))()
    assert mul_fast.sg_mul3(inp_b, nrows * 6, out_rb, nrows * 6, nrows) == 0
    assert c_lib.sg_mul3(inp_b, nrows * 6, out_cb, nrows * 6, nrows) == 0
    assert bytes(out_rb) == bytes(out_cb), "batch mismatch"
    print(f"MUL3_PARITY_OK rows={nrows} errors_ok=True")

def limbs_to_int(limbs):
    v = 0
    for i in range(len(limbs) - 1, -1, -1):
        v = (v << 64) | int(limbs[i])
    return v

def verify_karatsuba(kara, sb_c):
    rng = random.Random(2026122401)
    M64 = (1 << 64) - 1
    for n in (16, 32, 64, 128, 256, 512, 1024):
        cases = [
            ([M64] * n, [M64] * n),
            ([rng.getrandbits(64) for _ in range(n)], [rng.getrandbits(64) for _ in range(n)]),
        ]
        for a, b in cases:
            wk = (ctypes.c_uint64 * (8 * n))()
            ws = (ctypes.c_uint64 * (4 * n))()
            wc = (ctypes.c_uint64 * (4 * n))()
            for i in range(n):
                wk[i] = ws[i] = wc[i] = a[i]
                wk[n + i] = ws[n + i] = wc[n + i] = b[i]
            assert kara.sg_mul_karatsuba(wk, 8 * n, n) == 0
            assert kara.sg_mul_schoolbook(ws, 4 * n, n) == 0
            assert sb_c.c_mul_schoolbook(wc, n) == 0
            ok = [wk[2 * n + i] for i in range(2 * n)]
            os_ = [ws[2 * n + i] for i in range(2 * n)]
            oc = [wc[2 * n + i] for i in range(2 * n)]
            assert ok == oc and os_ == oc, f"karatsuba/schoolbook mismatch at n={n}"
            if n <= 512:
                assert limbs_to_int(ok) == limbs_to_int(a) * limbs_to_int(b), f"int mismatch at n={n}"
    print("KARATSUBA_PARITY_OK sizes=16..1024")

if __name__ == "__main__":
    libs = load_libs()
    verify_mul3(libs[0], libs[1])
    verify_karatsuba(libs[2], libs[3])
    print("ALL_VERIFY_PARITY_PASS")
