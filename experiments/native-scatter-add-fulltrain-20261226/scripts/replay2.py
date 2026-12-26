# Same training loop as the published replay.py (factor mode, pairrows optimizer kernel); only the embedding-gradient scatter is switchable.
import os, sys, time, json, math, resource, hashlib, ctypes as C
import numpy as np
import base as b
P = C.POINTER(C.c_float); PU = C.POINTER(C.c_uint32); ptr = lambda x: x.ctypes.data_as(P); f = np.float32
arm, seed, lr, steps = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
root = os.environ.get('PAIRROWS_DIR', '.')  # folder of the pairrows kernel build (path redacted for publication)
assert hashlib.sha256(open(root + '/librattle_factor.so', 'rb').read()).hexdigest() == '917999be042799979b08123f19df3bb44a8ae898d9d75c48d24b45d9eb1d1321'
factor = C.CDLL(root + '/librattle_factor.so').factor_update; factor.argtypes = [P]*6 + [C.c_uint64]*2 + [C.c_float]*7; factor.restype = C.c_uint64
lib = b.lib('rattle')
SC = None
if arm in ('rattle', 'c'):
    SC = C.CDLL('./librattle_scatter.so' if arm == 'rattle' else './libc_scatter.so').scatter_add_rows
    SC.argtypes = [P, P, PU, C.c_uint64, C.c_uint64, C.c_uint64]; SC.restype = C.c_uint64
T, W, MASK = b.T, b.W, b.MASK
scat = [0.0]
def forward(p, a):
    inp = a[:, :-1]; target = a[:, 1:]; x = p['E'][inp]; q = x @ p['Q']; k = x @ p['K']; v = x @ p['V']
    z = (q @ k.transpose(0, 2, 1)) / math.sqrt(W); z[:, MASK] = -1e9; att = b.softmax(z); mix = att @ v
    h = np.tanh(x + mix @ p['O']); pred = b.softmax(h @ p['Y'] + p['bias']); ii = np.arange(len(a))[:, None]; jj = np.arange(T)[None, :]
    loss = -np.log(np.maximum(pred[ii, jj, target], 1e-12)).mean()
    d = pred.copy(); d[ii, jj, target] -= 1; d /= len(a) * T; fl = lambda t: t.reshape(-1, t.shape[-1])
    gr = {}; gr['Y'] = fl(h).T @ fl(d); gr['bias'] = d.sum((0, 1)); dh = (d @ p['Y'].T) * (1 - h * h); gr['O'] = fl(mix).T @ fl(dh); dm = dh @ p['O'].T
    da = dm @ v.transpose(0, 2, 1); dv = att.transpose(0, 2, 1) @ dm; ds = att * (da - (da * att).sum(-1, keepdims=True)) / math.sqrt(W); dq = ds @ k; dk = ds.transpose(0, 2, 1) @ q
    dx = dh + dq @ p['Q'].T + dk @ p['K'].T + dv @ p['V'].T
    for key, t in [('Q', dq), ('K', dk), ('V', dv)]: gr[key] = fl(x).T @ fl(t)
    s0 = time.perf_counter()
    gr['E'] = np.zeros_like(p['E'])
    if SC is None:
        np.add.at(gr['E'], inp.ravel(), fl(dx))
    else:
        idx = np.ascontiguousarray(inp.ravel(), dtype=np.uint32); src = np.ascontiguousarray(fl(dx), dtype=f)
        assert SC(ptr(gr['E']), ptr(src), idx.ctypes.data_as(PU), idx.size, gr['E'].shape[0], gr['E'].shape[1]) == src.size
    scat[0] += time.perf_counter() - s0
    return float(loss), gr
p = b.init(seed); m = {k: np.zeros_like(x) for k, x in p.items()}; v = {}; scratch = {}
for k, x in p.items():
    if x.ndim == 2 and sum(x.shape) < x.size:
        v[k + '_row'] = np.zeros(x.shape[0], f); v[k + '_col'] = np.zeros(x.shape[1], f); scratch[k] = np.zeros(x.shape[1], f)
    else: v[k] = np.zeros_like(x)
rng = np.random.default_rng(seed + 414); ev = b.evset('test'); t = 0; train = 0.; opt = 0.
def state(): return {**{'p_' + k: x for k, x in p.items()}, **{'m_' + k: x for k, x in m.items()}, **{'v_' + k: x for k, x in v.items()}}
while t < steps:
    start = time.perf_counter(); a = b.batch(rng); loss, g = forward(p, a); t += 1; st = time.perf_counter()
    for k, x in p.items():
        gg = np.ascontiguousarray(g[k], dtype=f); assert np.isfinite(gg).all() and np.isfinite(x).all(); sc = [float(f(z)) for z in (lr, .01 if k != 'bias' else 0, .9, .999, 1 - .9**t, 1 - .999**t, 1e-8)]
        if k in scratch:
            r, c, s = v[k + '_row'], v[k + '_col'], scratch[k]; assert all(np.isfinite(z).all() for z in (r, c, m[k])) and (r >= 0).all() and (c >= 0).all(); assert factor(ptr(x), ptr(gg), ptr(m[k]), ptr(r), ptr(c), ptr(s), *x.shape, *sc) == x.size
        else:
            y = v[k]; assert np.isfinite(y).all() and (y >= 0).all(); assert lib(ptr(x), ptr(gg), ptr(m[k]), ptr(y), x.size, *sc) == x.size
    end = time.perf_counter(); train += end - start; opt += end - st; assert np.isfinite(loss)
sha = hashlib.sha256(b''.join(x.tobytes() for x in state().values())).hexdigest()
print(json.dumps({'arm': arm, 'seed': seed, 'steps': t, 'seconds': train, 'optimizer_seconds': opt, 'scatter_seconds': scat[0], 'loss': b.score(p, ev), 'state_sha': sha, 'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}), flush=True)
