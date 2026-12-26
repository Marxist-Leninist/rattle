import ctypes as C, numpy as np, json, time, statistics
f = np.float32; PF = C.POINTER(C.c_float); PU = C.POINTER(C.c_uint32)
def load(path):
    u = C.CDLL(path).scatter_add_rows; u.argtypes = [PF, PF, PU, C.c_uint64, C.c_uint64, C.c_uint64]; u.restype = C.c_uint64; return u
R = load('./librattle_scatter.so'); Cc = load('./libc_scatter.so')
out = []
for n, rows, cols, reps in ((512, 256, 256, 300), (512, 256, 64, 300), (4096, 1000, 256, 60), (65536, 4096, 64, 12)):
    rng = np.random.default_rng(7); idx = rng.integers(0, rows, size=n).astype(np.uint32); idx64 = idx.astype(np.int64); src = rng.normal(0, 1, (n, cols)).astype(f)
    t = {'numpy': [], 'c': [], 'rattle': []}
    for r in range(reps):
        for arm in (('numpy', 'c', 'rattle'), ('rattle', 'numpy', 'c'), ('c', 'rattle', 'numpy'))[r % 3]:
            dst = np.zeros((rows, cols), f); s = time.perf_counter()
            if arm == 'numpy': np.add.at(dst, idx64, src)
            else: (R if arm == 'rattle' else Cc)(dst.ctypes.data_as(PF), src.ctypes.data_as(PF), idx.ctypes.data_as(PU), n, rows, cols)
            t[arm].append(time.perf_counter() - s)
    med = {k: statistics.median(v) for k, v in t.items()}
    out.append({'n': n, 'rows': rows, 'cols': cols, 'median_us': {k: round(v * 1e6, 2) for k, v in med.items()}, 'rattle_vs_numpy': round(med['numpy'] / med['rattle'], 1), 'rattle_vs_c': round(med['c'] / med['rattle'], 3)})
print(json.dumps(out))
