import ctypes as C, numpy as np, json
f = np.float32; PF = C.POINTER(C.c_float); PU = C.POINTER(C.c_uint32)
def load(path):
    u = C.CDLL(path).scatter_add_rows; u.argtypes = [PF, PF, PU, C.c_uint64, C.c_uint64, C.c_uint64]; u.restype = C.c_uint64; return u
libs = {'rattle': load('./librattle_scatter.so'), 'c': load('./libc_scatter.so')}
rng = np.random.default_rng(20261226); words = 0; cases = 0
for rows in (1, 3, 64, 256, 1000):
    for cols in (1, 7, 64, 256):
        for n in (1, 5, 512, 4096):
            for zero in (True, False):
                idx = rng.integers(0, rows, size=n).astype(np.uint32)
                if n > 4: idx[: n // 2] = idx[0]
                src = (rng.normal(0, 1, (n, cols)) * rng.choice([1e-6, 1.0, 1e6], size=(n, 1))).astype(f)
                init = np.zeros((rows, cols), f) if zero else rng.normal(0, 3, (rows, cols)).astype(f)
                ref = init.copy(); np.add.at(ref, idx.astype(np.int64), src)
                for name, u in libs.items():
                    dst = init.copy()
                    got = u(dst.ctypes.data_as(PF), src.ctypes.data_as(PF), idx.ctypes.data_as(PU), n, rows, cols)
                    assert got == n * cols, (name, got)
                    assert np.array_equal(dst.view(np.uint32), ref.view(np.uint32)), (name, rows, cols, n, zero)
                    words += dst.size
                cases += 1
rej = 0
for name, u in libs.items():
    dst = np.ones((8, 4), f); src = np.ones((5, 4), f)
    for badv in (8, 9, 4294967295):
        idx = np.array([0, 1, badv, 2, 3], np.uint32)
        assert u(dst.ctypes.data_as(PF), src.ctypes.data_as(PF), idx.ctypes.data_as(PU), 5, 8, 4) == 0 and (dst == 1).all(); rej += 1
    assert u(dst.ctypes.data_as(PF), src.ctypes.data_as(PF), idx.ctypes.data_as(PU), 0, 8, 4) == 0; rej += 1
print(json.dumps({'cases': cases, 'exact_words': words, 'malformed_rejected': rej, 'scope': 'bitwise equality with numpy.add.at, float32, both libraries; not a proof'}))
