import os, sys, time, json, math, ctypes as C
import numpy as np
import base as b
f = np.float32; P = C.POINTER(C.c_float); ptr = lambda x: x.ctypes.data_as(P)
root = os.environ.get('PAIRROWS_DIR', '.')  # folder of the pairrows kernel build (path redacted for publication)
factor = C.CDLL(root + '/librattle_factor.so').factor_update
factor.argtypes = [P]*6 + [C.c_uint64]*2 + [C.c_float]*7; factor.restype = C.c_uint64
lib = b.lib('rattle')
T = b.T; W = b.W; MASK = b.MASK
acc = {}
def tick(name, t0):
    t1 = time.perf_counter(); acc[name] = acc.get(name, 0.0) + (t1 - t0); return t1
fl = lambda t_: t_.reshape(-1, t_.shape[-1])
def fwd(p, a):
    t = time.perf_counter()
    inp = a[:, :-1]; target = a[:, 1:]; x = p['E'][inp]; t = tick('f gather E[inp]', t)
    q = x @ p['Q']; k = x @ p['K']; v = x @ p['V']; t = tick('f x@Q,K,V (3 gemm)', t)
    z = (q @ k.transpose(0, 2, 1)) / math.sqrt(W); z[:, MASK] = -1e9; t = tick('f attention scores', t)
    att = b.softmax(z); t = tick('f attention softmax', t)
    mix = att @ v; t = tick('f att@v', t)
    h = np.tanh(x + mix @ p['O']); t = tick('f mix@O + tanh (1 gemm)', t)
    logits = h @ p['Y'] + p['bias']; t = tick('f h@Y (1 gemm)', t)
    pred = b.softmax(logits); t = tick('f output softmax', t)
    ii = np.arange(len(a))[:, None]; jj = np.arange(T)[None, :]
    loss = -np.log(np.maximum(pred[ii, jj, target], 1e-12)).mean(); t = tick('f loss', t)
    dd = pred.copy(); dd[ii, jj, target] -= 1; dd /= len(a) * T; t = tick('b dlogits', t)
    gr = {}; gr['Y'] = fl(h).T @ fl(dd); t = tick('b grad Y (1 gemm)', t)
    gr['bias'] = dd.sum((0, 1)); t = tick('b grad bias', t)
    dh = (dd @ p['Y'].T) * (1 - h * h); t = tick('b dh (1 gemm)', t)
    gr['O'] = fl(mix).T @ fl(dh); t = tick('b grad O (1 gemm)', t)
    dm = dh @ p['O'].T; t = tick('b dm (1 gemm)', t)
    da = dm @ v.transpose(0, 2, 1); dv = att.transpose(0, 2, 1) @ dm; t = tick('b da,dv', t)
    ds = att * (da - (da * att).sum(-1, keepdims=True)) / math.sqrt(W); t = tick('b ds', t)
    dq = ds @ k; dk = ds.transpose(0, 2, 1) @ q; t = tick('b dq,dk', t)
    dx = dh + dq @ p['Q'].T + dk @ p['K'].T + dv @ p['V'].T; t = tick('b dx (3 gemm)', t)
    for key, tt in [('Q', dq), ('K', dk), ('V', dv)]:
        gr[key] = fl(x).T @ fl(tt)
    t = tick('b grad Q,K,V (3 gemm)', t)
    gr['E'] = np.zeros_like(p['E']); np.add.at(gr['E'], inp.ravel(), fl(dx)); t = tick('b grad E (np.add.at)', t)
    return float(loss), gr

seed, lr, steps, warm = 15321, 0.003, 220, 20
p = b.init(seed); m = {k: np.zeros_like(x) for k, x in p.items()}; v = {}; scratch = {}
for k, x in p.items():
    if x.ndim == 2 and sum(x.shape) < x.size:
        v[k + '_row'] = np.zeros(x.shape[0], f); v[k + '_col'] = np.zeros(x.shape[1], f); scratch[k] = np.zeros(x.shape[1], f)
    else:
        v[k] = np.zeros_like(x)
rng = np.random.default_rng(seed + 414)
# parity of the instrumented forward with the original
a0 = b.batch(np.random.default_rng(1)); l1, g1 = b.forward(p, a0, True); l2, g2 = fwd(p, a0)
assert l1 == l2 and all(np.array_equal(g1[k], g2[k]) for k in g1), 'instrumented forward differs'
uniq = []
total = 0.0; t = 0
while t < steps:
    if t == warm:
        acc.clear(); total = 0.0
    s0 = time.perf_counter(); a = b.batch(rng); s1 = tick('batch sampling', s0)
    loss, g = fwd(p, a); t += 1; uniq.append(len(np.unique(a[:, :-1])))
    s = time.perf_counter()
    for k, x in p.items():
        c0 = time.perf_counter()
        gg = np.ascontiguousarray(g[k], dtype=f); assert np.isfinite(gg).all() and np.isfinite(x).all()
        sc = [float(f(z)) for z in (lr, .01 if k != 'bias' else 0, .9, .999, 1 - .9**t, 1 - .999**t, 1e-8)]
        if k in scratch:
            r, c, sx = v[k + '_row'], v[k + '_col'], scratch[k]
            assert all(np.isfinite(z).all() for z in (r, c, m[k])) and (r >= 0).all() and (c >= 0).all()
            c1 = tick('o python checks', c0)
            assert factor(ptr(x), ptr(gg), ptr(m[k]), ptr(r), ptr(c), ptr(sx), *x.shape, *sc) == x.size
            tick('o native factored update (6 tensors)', c1)
        else:
            y = v[k]; assert np.isfinite(y).all() and (y >= 0).all()
            c1 = tick('o python checks', c0)
            assert lib(ptr(x), ptr(gg), ptr(m[k]), ptr(y), x.size, *sc) == x.size
            tick('o native dense update (bias)', c1)
    total += time.perf_counter() - s0
n = steps - warm
rows = sorted(acc.items(), key=lambda kv: -kv[1])
print('steps timed', n, '| ms/step', round(1000 * total / n, 3), '| unique tokens per batch: mean %.1f min %d max %d of %d positions' % (np.mean(uniq), min(uniq), max(uniq), b.B * b.T))
for name, sec in rows:
    print('%6.3f ms  %5.1f%%  %s' % (1000 * sec / n, 100 * sec / total, name))
grp = {}
for name, sec in acc.items():
    key = 'gemm-dominated' if 'gemm' in name else ('optimizer' if name.startswith('o ') else 'other numpy')
    grp[key] = grp.get(key, 0.0) + sec
print({k: '%.1f%%' % (100 * s / total) for k, s in grp.items()}, 'unaccounted %.1f%%' % (100 * (total - sum(acc.values())) / total))
