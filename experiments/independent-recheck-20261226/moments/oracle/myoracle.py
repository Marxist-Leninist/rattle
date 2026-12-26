#!/usr/bin/env python3
"""Independent exact oracle and native parity harness for the 14 finite-moment / Gram functions.
Written for the independent recheck; no code shared with the authors' oracle.py except the three lines that
regenerate their 17,828 vector pairs (data only). Exact arithmetic: Python int, fractions.Fraction, and
statistics.pvariance / statistics.variance on Fractions as a library reference.

  myoracle.py pure                      transcription of the published bodies (checked u64) vs reference
  myoracle.py selftest                  planted faults in a Python model must each be detected
  myoracle.py native LIB.so [PREFIX]    C-ABI exports PREFIX<name> through ctypes vs reference
"""
import sys, json, random, ctypes, hashlib, itertools, statistics, time
from fractions import Fraction as F
from math import isqrt
from collections import Counter

NAMES = ['append_count', 'append_sum', 'append_square_sum', 'append_product_sum', 'merge_count', 'merge_sum',
         'merge_square_sum', 'scatter_nonnegative', 'scatter_numerator', 'population_denominator',
         'sample_denominator', 'covariance_magnitude', 'covariance_sign', 'gram_psd_gate']
ARITY = dict(zip(NAMES, [1, 2, 2, 3, 2, 2, 2, 3, 3, 1, 1, 4, 4, 3]))
U64 = 1 << 64; SHIFT = 256; G = 1 << 30
MAXES = {'append_count': [63], 'append_sum': [32256, 512], 'append_square_sum': [16515072, 512],
         'append_product_sum': [16515072, 512, 512], 'merge_count': [64, 64], 'merge_sum': [32768, 32768],
         'merge_square_sum': [16777216, 16777216], 'scatter_nonnegative': [64, 32768, 16777216],
         'scatter_numerator': [64, 32768, 16777216], 'population_denominator': [64], 'sample_denominator': [64],
         'covariance_magnitude': [64, 32768, 32768, 16777216], 'covariance_sign': [64, 32768, 32768, 16777216],
         'gram_psd_gate': [G, G, G]}
# preconditions transcribed from the published `requires` clauses (natural numbers)
DOM = {
    'append_count': lambda n: n <= 63,
    'append_sum': lambda s, x: s <= 32256 and x <= 512,
    'append_square_sum': lambda q, x: q <= 16515072 and x <= 512,
    'append_product_sum': lambda p, x, y: p <= 16515072 and x <= 512 and y <= 512,
    'merge_count': lambda a, b: a + b <= 64,
    'merge_sum': lambda a, b: a + b <= 32768,
    'merge_square_sum': lambda a, b: a + b <= 16777216,
    'scatter_nonnegative': lambda n, s, q: n <= 64 and s <= 32768 and q <= 16777216,
    'scatter_numerator': lambda n, s, q: n <= 64 and s <= 32768 and q <= 16777216 and s * s <= n * q,
    'population_denominator': lambda n: 1 <= n <= 64,
    'sample_denominator': lambda n: 2 <= n <= 64,
    'covariance_magnitude': lambda n, sx, sy, p: n <= 64 and sx <= 32768 and sy <= 32768 and p <= 16777216,
    'covariance_sign': lambda n, sx, sy, p: n <= 64 and sx <= 32768 and sy <= 32768 and p <= 16777216,
    'gram_psd_gate': lambda dx, dy, c: dx <= G and dy <= G and c <= G,
}
def monus(a, b): return a - b if a >= b else 0
# postconditions transcribed from the published `ensures` clauses (naturals, truncated subtraction)
ENS = {
    'append_count': lambda r, n: r == n + 1,
    'append_sum': lambda r, s, x: r == s + x,
    'append_square_sum': lambda r, q, x: r == q + x * x,
    'append_product_sum': lambda r, p, x, y: r == p + x * y,
    'merge_count': lambda r, a, b: r == a + b,
    'merge_sum': lambda r, a, b: r == a + b,
    'merge_square_sum': lambda r, a, b: r == a + b,
    'scatter_nonnegative': lambda r, n, s, q: (r == 1 and s * s <= n * q) or (r == 0 and n * q + 1 <= s * s),
    'scatter_numerator': lambda r, n, s, q: r == monus(n * q, s * s),
    'population_denominator': lambda r, n: r == n * n and 1 <= r,
    'sample_denominator': lambda r, n: r == n * monus(n, 1) and 1 <= r,
    'covariance_magnitude': lambda r, n, sx, sy, p: (sx * sy <= n * p and r == monus(n * p, sx * sy)) or (n * p + 1 <= sx * sy and r == monus(sx * sy, n * p)),
    'covariance_sign': lambda r, n, sx, sy, p: (r == 0 and n * p == sx * sy) or (r == 1 and sx * sy + 1 <= n * p) or (r == 2 and n * p + 1 <= sx * sy),
    'gram_psd_gate': lambda r, dx, dy, c: (r == 1 and c * c <= dx * dy) or (r == 0 and dx * dy + 1 <= c * c),
}
# reference meaning, computed in exact rationals / signed integers (a different route than the code's u64 formulas)
def _scaled_var(n, s, q):            # n^2 * (q/n - (s/n)^2); for n = 0 the empty aggregate gives -s^2
    if n == 0: return -s * s
    v = (F(q, n) - F(s, n) ** 2) * n * n
    assert v.denominator == 1; return int(v)
def _scaled_cov(n, sx, sy, p):       # n^2 * (p/n - (sx/n)(sy/n))
    if n == 0: return -sx * sy
    v = (F(p, n) - F(sx, n) * F(sy, n)) * n * n
    assert v.denominator == 1; return int(v)
def _sgn(v): return 0 if v == 0 else (1 if v > 0 else 2)
REF = {
    'append_count': lambda n: n + 1,
    'append_sum': lambda s, x: s + x,
    'append_square_sum': lambda q, x: q + x ** 2,
    'append_product_sum': lambda p, x, y: p + x * y,
    'merge_count': lambda a, b: a + b,
    'merge_sum': lambda a, b: a + b,
    'merge_square_sum': lambda a, b: a + b,
    'scatter_nonnegative': lambda n, s, q: 1 if _scaled_var(n, s, q) >= 0 else 0,
    'scatter_numerator': lambda n, s, q: _scaled_var(n, s, q),
    'population_denominator': lambda n: n ** 2,
    'sample_denominator': lambda n: n ** 2 - n,
    'covariance_magnitude': lambda n, sx, sy, p: abs(_scaled_cov(n, sx, sy, p)),
    'covariance_sign': lambda n, sx, sy, p: _sgn(_scaled_cov(n, sx, sy, p)),
    'gram_psd_gate': lambda dx, dy, c: 1 if F(dx) * F(dy) - F(c) ** 2 >= 0 else 0,
}
# transcription of the published Rattle bodies with checked u64 arithmetic (a model, NOT native code)
class Trap(Exception): pass
def uadd(a, b):
    if a + b >= U64: raise Trap('add')
    return a + b
def umul(a, b):
    if a * b >= U64: raise Trap('mul')
    return a * b
def usub(a, b):
    if a < b: raise Trap('sub')
    return a - b
def _t_covmag(n, sx, sy, p):
    l = umul(n, p); r = umul(sx, sy)
    return usub(l, r) if l >= r else usub(r, l)
def _t_covsign(n, sx, sy, p):
    l = umul(n, p); r = umul(sx, sy)
    return 0 if l == r else (1 if l > r else 2)
MODEL = {
    'append_count': lambda n: uadd(n, 1),
    'append_sum': lambda s, x: uadd(s, x),
    'append_square_sum': lambda q, x: uadd(q, umul(x, x)),
    'append_product_sum': lambda p, x, y: uadd(p, umul(x, y)),
    'merge_count': lambda a, b: uadd(a, b),
    'merge_sum': lambda a, b: uadd(a, b),
    'merge_square_sum': lambda a, b: uadd(a, b),
    'scatter_nonnegative': lambda n, s, q: 1 if umul(s, s) <= umul(n, q) else 0,
    'scatter_numerator': lambda n, s, q: usub(umul(n, q), umul(s, s)),
    'population_denominator': lambda n: umul(n, n),
    'sample_denominator': lambda n: umul(n, usub(n, 1)),
    'covariance_magnitude': _t_covmag,
    'covariance_sign': _t_covsign,
    'gram_psd_gate': lambda dx, dy, c: 1 if umul(c, c) <= umul(dx, dy) else 0,
}
def edge_vals(m):
    return sorted({v for v in (0, 1, 2, 3, m // 2 - 1, m // 2, m // 2 + 1, m - 3, m - 2, m - 1, m, 255, 256, 257, 511, 512, 513) if 0 <= v <= m})
def rb(rng, m):
    return rng.choice(edge_vals(m)) if rng.random() < 0.25 else rng.randint(0, m)
def rvec(rng, n, lo=0, hi=512): return [rng.randint(lo, hi) for _ in range(n)]
def exhaustive(name):
    if name == 'append_count': return [(n,) for n in range(64)]
    if name == 'population_denominator': return [(n,) for n in range(1, 65)]
    if name == 'sample_denominator': return [(n,) for n in range(2, 65)]
    if name == 'merge_count': return [(a, b) for a in range(65) for b in range(65 - a)]
    if name in ('merge_sum', 'merge_square_sum', 'append_sum', 'append_square_sum'): return [(a, b) for a in range(40) for b in range(40)]
    if name == 'append_product_sum': return [(p, x, y) for p in range(6) for x in range(24) for y in range(24)]
    if name in ('scatter_nonnegative', 'scatter_numerator'):
        return [(n, s, q) for n in range(65) for s in range(26) for q in range(26) if DOM[name](n, s, q)]
    if name in ('covariance_magnitude', 'covariance_sign'):
        return [(n, sx, sy, p) for n in range(7) for sx in range(11) for sy in range(11) for p in range(21)]
    if name == 'gram_psd_gate': return [(dx, dy, c) for dx in range(34) for dy in range(34) for c in range(34)]
    raise KeyError(name)
def edge_cases(name):
    return [t for t in itertools.product(*[edge_vals(m) for m in MAXES[name]]) if DOM[name](*t)]
def _clip(v, m): return max(0, min(m, v))
def rand_case(name, rng):
    if name == 'append_count': return (rng.randint(0, 63),)
    if name in ('population_denominator',): return (rng.randint(1, 64),)
    if name in ('sample_denominator',): return (rng.randint(2, 64),)
    if name in ('append_sum', 'append_square_sum', 'append_product_sum'): return tuple(rb(rng, m) for m in MAXES[name])
    if name in ('merge_count', 'merge_sum', 'merge_square_sum'):
        M = MAXES[name][0]; a = rb(rng, M); b = (M - a) if rng.random() < 0.2 else rb(rng, M - a); return (a, b)
    if name in ('scatter_nonnegative', 'scatter_numerator'):
        while True:
            k = rng.randrange(5)
            if k == 0: t = (rb(rng, 64), rb(rng, 32768), rb(rng, 16777216))
            elif k == 1:                                   # all observations equal: scatter exactly 0, then nudged
                n = rng.randint(1, 64); v = rng.randint(0, 512)
                t = (n, _clip(n * v + rng.choice((0, 0, -1, 1)), 32768), _clip(n * v * v + rng.choice((0, 0, -1, 1)), 16777216))
            elif k == 2:                                   # aggregates of real observations, q nudged
                x = rvec(rng, rng.randint(0, 64)); t = (len(x), sum(x), _clip(sum(v * v for v in x) + rng.choice((0, 0, 0, -2, -1, 1, 2)), 16777216))
            elif k == 3:                                   # the exact boundary q = ceil(s^2 / n) and its neighbours
                n = rng.randint(1, 64); s = rb(rng, 32768); q0 = -(-s * s // n); t = (n, s, _clip(q0 + rng.choice((-1, 0, 0, 1)), 16777216))
            else: t = (rng.randint(0, 3), rng.randint(0, 6), rng.randint(0, 12))
            if DOM[name](*t): return t
    if name in ('covariance_magnitude', 'covariance_sign'):
        k = rng.randrange(5)
        if k == 0: return (rb(rng, 64), rb(rng, 32768), rb(rng, 32768), rb(rng, 16777216))
        if k == 1:                                         # aggregates of real pairs, product sum nudged
            n = rng.randint(0, 64); x = rvec(rng, n); y = rvec(rng, n)
            return (n, sum(x), sum(y), _clip(sum(u * v for u, v in zip(x, y)) + rng.choice((0, 0, 0, -2, -1, 1, 2)), 16777216))
        if k == 2:                                         # exact tie n*p == sx*sy and its neighbours
            n = rng.randint(1, 64); sx = rb(rng, 32768); sy = n * rng.randint(0, 32768 // n)
            return (n, sx, sy, _clip(sx * sy // n + rng.choice((0, 0, -1, 1)), 16777216))
        if k == 3: return (0, rb(rng, 32768), rb(rng, 32768), rb(rng, 16777216))
        return (rng.randint(0, 4), rng.randint(0, 9), rng.randint(0, 9), rng.randint(0, 30))
    if name == 'gram_psd_gate':
        k = rng.randrange(6)
        if k == 0: return (rb(rng, G), rb(rng, G), rb(rng, G))
        if k == 1:                                         # c exactly at floor(sqrt(dx*dy)) and neighbours
            dx = rb(rng, G); dy = rb(rng, G); return (dx, dy, _clip(isqrt(dx * dy) + rng.choice((-1, 0, 0, 1, 1, 2)), G))
        if k == 2:                                         # perfect squares: equality c^2 == dx*dy
            a = rng.randint(0, 181); b = rng.randint(0, 181); m = rng.randint(1, 32768)
            return (_clip(m * a * a, G), _clip(m * b * b, G), _clip(m * a * b + rng.choice((0, 0, -1, 1)), G))
        if k == 3:                                         # scatter / covariance of real pairs, c nudged
            n = rng.randint(0, 64); x = rvec(rng, n); y = rvec(rng, n); sx = sum(x); sy = sum(y)
            dx = n * sum(v * v for v in x) - sx * sx; dy = n * sum(v * v for v in y) - sy * sy; c = abs(n * sum(u * v for u, v in zip(x, y)) - sx * sy)
            return (dx, dy, _clip(c + rng.choice((0, 0, 0, -1, 1)), G))
        if k == 4: return (rng.randint(0, 12), rng.randint(0, 12), rng.randint(0, 12))
        hi = lambda: G - rng.randint(0, 3)                 # everything near 2^30: products near 2^60
        return (hi(), hi(), hi())
    raise KeyError(name)
def call(impl, name, t):
    assert DOM[name](*t), ('out of domain', name, t)       # never call outside the published precondition
    try: return impl[name](*t)
    except Trap as e: return 'trap:' + str(e)
def check_functions(impl, n_random, seed, out):
    rng = random.Random(seed)
    for name in NAMES:
        seen = 0; bad = 0; ex = []
        for src in (exhaustive(name), edge_cases(name), (rand_case(name, rng) for _ in range(n_random))):
            for t in src:
                exp = REF[name](*t)
                assert 0 <= exp < U64 and ENS[name](exp, *t), ('reference breaks contract', name, t, exp)
                got = call(impl, name, t); seen += 1
                if got != exp or not ENS[name](got, *t):
                    bad += 1
                    if len(ex) < 3: ex.append([list(t), str(got), exp])
        out['function_cases'][name] = seen; out['function_mismatches'][name] = bad
        if ex: out['examples'][name] = ex
def authors_pairs():
    """The 17,828 signed-vector pairs of the published oracle.py, regenerated with its construction (data only)."""
    rng = random.Random(20261226); product = itertools.product
    small = [tuple(x) for n in range(4) for x in product((-256, -1, 0, 1, 256), repeat=n)]
    cases = [(a, b) for a in small for b in small if len(a) == len(b)]
    cases += [(tuple(rng.randint(-256, 256) for _ in range(n)), tuple(rng.randint(-256, 256) for _ in range(n))) for n in range(1, 65) for _ in range(24)]
    cases += [(a, b) for n in (1, 2, 32, 64) for a in [(0,) * n, tuple(256 if i % 2 else -256 for i in range(n))] for b in [(0,) * n, tuple(-x for x in a)]]
    return cases
def my_pairs(count, seed):
    rng = random.Random(seed); out = []
    for _ in range(count):
        n = rng.choice((0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 31, 32, 33, 62, 63, 64)) if rng.random() < 0.5 else rng.randint(0, 64)
        k = rng.randrange(9); u = lambda lo=-256, hi=256: [rng.randint(lo, hi) for _ in range(n)]
        if k == 0: a = u(); b = u()
        elif k == 1: a = u(); b = list(a)
        elif k == 2: a = u(); b = [-v for v in a]
        elif k == 3: a = [rng.randint(-256, 256)] * n; b = u()
        elif k == 4: a = [rng.choice((-256, 256)) for _ in range(n)]; b = [rng.choice((-256, 256)) for _ in range(n)]
        elif k == 5: a = u(-128, 128); s = rng.choice((-2, 2)); b = [s * v for v in a]
        elif k == 6: a = u(-1, 1); b = u(-1, 1)
        elif k == 7: a = u(); b = [max(-256, min(256, v + rng.randint(-1, 1))) for v in a]
        else: a = [256] * n; b = [-256] * n
        out.append((tuple(a), tuple(b)))
    return out
def check_vectors(impl, pairs, seed, out, tag, lib_stats=True):
    rng = random.Random(seed); C = Counter(); B = Counter(); ex = []
    def cmp(key, ok, info=None):
        C[key] += 1
        if not ok:
            B[key] += 1
            if len(ex) < 5: ex.append([key, info])
    f = lambda name, *t: call(impl, name, t)
    def agg(a, b):
        X = [v + SHIFT for v in a]; Y = [v + SHIFT for v in b]
        return (len(X), sum(X), sum(Y), sum(v * v for v in X), sum(v * v for v in Y), sum(p * q for p, q in zip(X, Y)))
    for a, b in pairs:
        n = len(a); assert n == len(b) and n <= 64 and all(-256 <= v <= 256 for v in a + b)
        # moments accumulated by the implementation's own append functions, one observation at a time
        m = [0, 0, 0, 0, 0, 0]
        for u, v in zip(a, b):
            x, y = u + SHIFT, v + SHIFT
            m[1] = f('append_sum', m[1], x); m[2] = f('append_sum', m[2], y)
            m[3] = f('append_square_sum', m[3], x); m[4] = f('append_square_sum', m[4], y)
            m[5] = f('append_product_sum', m[5], x, y); m[0] = f('append_count', m[0])
            if any(isinstance(z, str) for z in m): break
        n_, sx, sy, qx, qy, p = agg(a, b)
        cmp('moments_by_append', tuple(m) == (n_, sx, sy, qx, qy, p), [a[:4], b[:4], m])
        # independent truth from the unshifted signed data: pairwise differences
        pxx = sum((a[i] - a[j]) ** 2 for i in range(n) for j in range(i))
        pyy = sum((b[i] - b[j]) ** 2 for i in range(n) for j in range(i))
        pxy = sum((a[i] - a[j]) * (b[i] - b[j]) for i in range(n) for j in range(i))
        cmp('scatter_nonnegative_real_data', f('scatter_nonnegative', n, sx, qx) == 1 and f('scatter_nonnegative', n, sy, qy) == 1)
        dx = f('scatter_numerator', n, sx, qx); dy = f('scatter_numerator', n, sy, qy)
        cmp('scatter_vs_pairwise_differences', dx == pxx, [n, sx, qx, str(dx), pxx]); cmp('scatter_vs_pairwise_differences', dy == pyy)
        cm = f('covariance_magnitude', n, sx, sy, p); cs = f('covariance_sign', n, sx, sy, p)
        cmp('covariance_magnitude_vs_pairwise', cm == abs(pxy), [n, sx, sy, p, str(cm), pxy]); cmp('covariance_sign_vs_pairwise', cs == _sgn(pxy), [n, sx, sy, p, str(cs), pxy])
        if isinstance(dx, str) or isinstance(dy, str) or isinstance(cm, str): continue
        signed = cm if cs == 1 else (-cm if cs == 2 else 0)
        Sa, Sb = sum(a), sum(b)
        if n >= 1:
            pd = f('population_denominator', n)
            cmp('population_variance_fraction', F(dx, pd) == F(sum((n * v - Sa) ** 2 for v in a), n ** 3) and F(dy, pd) == F(sum((n * v - Sb) ** 2 for v in b), n ** 3))
            cmp('population_covariance_fraction', F(signed, pd) == F(sum((n * u - Sa) * (n * v - Sb) for u, v in zip(a, b)), n ** 3))
            if lib_stats: cmp('population_variance_statistics_module', F(dx, pd) == statistics.pvariance([F(v) for v in a]))
        if n >= 2:
            sd = f('sample_denominator', n)
            cmp('sample_variance_fraction', F(dx, sd) == F(sum((n * v - Sa) ** 2 for v in a), n * n * (n - 1)))
            cmp('sample_covariance_fraction', F(signed, sd) == F(sum((n * u - Sa) * (n * v - Sb) for u, v in zip(a, b)), n * n * (n - 1)))
            if lib_stats: cmp('sample_variance_statistics_module', F(dx, sd) == statistics.variance([F(v) for v in a]))
        # Gram gate: real data must pass; the first impossible magnitude just past sqrt(dx*dy) must fail
        cmp('gram_real_data_admissible', f('gram_psd_gate', dx, dy, cm) == 1, [dx, dy, cm])
        r = isqrt(dx * dy)
        if r <= G: cmp('gram_largest_admissible', f('gram_psd_gate', dx, dy, r) == 1, [dx, dy, r])
        if r + 1 <= G: cmp('gram_smallest_impossible_rejected', f('gram_psd_gate', dx, dy, r + 1) == 0, [dx, dy, r + 1])
        # merges of two disjoint groups
        for k in sorted({0, n // 2, n, rng.randint(0, n)}):
            A = agg(a[:k], b[:k]); Bm = agg(a[k:], b[k:])
            cmp('merge_count', f('merge_count', A[0], Bm[0]) == n)
            cmp('merge_sum', f('merge_sum', A[1], Bm[1]) == sx and f('merge_sum', A[2], Bm[2]) == sy)
            cmp('merge_square_sum', f('merge_square_sum', A[3], Bm[3]) == qx and f('merge_square_sum', A[4], Bm[4]) == qy)
            if A[0] and Bm[0]:
                da = f('scatter_numerator', A[0], A[1], A[3]); db = f('scatter_numerator', Bm[0], Bm[1], Bm[3])
                na, nb = A[0], Bm[0]; cross = (nb * A[1] - na * Bm[1]) ** 2
                cmp('pooled_scatter_identity', na * nb * dx == n * (nb * da + na * db) + cross)
                C['pooled_identity_without_cross_term_evaluated'] += 1
                if na * nb * dx != n * (nb * da + na * db): C['pooled_identity_without_cross_term_is_false'] += 1
    out['vector_pairs'][tag] = len(pairs); out['vector_checks'][tag] = dict(C); out['vector_mismatches'][tag] = dict(B)
    if ex: out['examples']['vectors_' + tag] = [str(e)[:300] for e in ex]
def run_all(impl, n_random, n_mine, out, lib_stats=True):
    check_functions(impl, n_random, 911, out)
    check_vectors(impl, authors_pairs(), 1, out, 'authors_17828', lib_stats)
    check_vectors(impl, my_pairs(n_mine, 20261226 + 7), 2, out, 'mine', lib_stats)
def blank(): return {'function_cases': {}, 'function_mismatches': {}, 'vector_pairs': {}, 'vector_checks': {}, 'vector_mismatches': {}, 'examples': {}}
def totals(out):
    fm = sum(out['function_mismatches'].values()); vm = sum(sum(v.values()) for v in out['vector_mismatches'].values())
    out['total_function_cases'] = sum(out['function_cases'].values()); out['total_function_mismatches'] = fm
    out['total_vector_checks'] = sum(sum(v for k, v in d.items() if not k.startswith('pooled_identity_without')) for d in out['vector_checks'].values())
    out['total_vector_mismatches'] = vm; out['total_mismatches'] = fm + vm
    return out
FAULTS = [
    ('square_adds_x', 'append_square_sum', lambda q, x: q + x),
    ('scatter_drops_s2', 'scatter_numerator', lambda n, s, q: n * q),
    ('gram_strict', 'gram_psd_gate', lambda dx, dy, c: 1 if c * c < dx * dy else 0),
    ('cov_sign_swapped', 'covariance_sign', lambda n, sx, sy, p: {0: 0, 1: 2, 2: 1}[_t_covsign(n, sx, sy, p)]),
    ('cov_mag_plus', 'covariance_magnitude', lambda n, sx, sy, p: n * p + sx * sy if n * p >= sx * sy else sx * sy - n * p),
    ('scatter_nonneg_strict', 'scatter_nonnegative', lambda n, s, q: 1 if s * s < n * q else 0),
    ('sample_den_is_population', 'sample_denominator', lambda n: n * n),
    ('product_wrong_cross', 'append_product_sum', lambda p, x, y: p + x * x),
    ('merge_sum_drops_b', 'merge_sum', lambda a, b: a),
    ('pop_den_is_sample', 'population_denominator', lambda n: n * (n - 1)),
    ('count_wrong_at_63', 'append_count', lambda n: 0 if n == 63 else n + 1),
    ('gram_inverted', 'gram_psd_gate', lambda dx, dy, c: 0 if c * c <= dx * dy else 1),
    ('gram_c_not_squared', 'gram_psd_gate', lambda dx, dy, c: 1 if c <= dx * dy else 0),
    ('scatter_off_by_one', 'scatter_numerator', lambda n, s, q: n * q - s * s + 1),
    ('cov_mag_drops_cross', 'covariance_magnitude', lambda n, sx, sy, p: abs(n * p - sx * sx)),
    ('merge_square_off_at_max', 'merge_square_sum', lambda a, b: a + b - 1 if a + b == 16777216 else a + b),
    ('append_sum_wrong_at_512', 'append_sum', lambda s, x: s + 511 if x == 512 else s + x),
    ('cov_sign_wrong_on_tie', 'covariance_sign', lambda n, sx, sy, p: 1 if n * p == sx * sy else _t_covsign(n, sx, sy, p)),
    ('gram_32bit_truncation', 'gram_psd_gate', lambda dx, dy, c: 1 if ((c * c) & 0xFFFFFFFF) <= dx * dy else 0),
    ('gram_wrong_only_at_2pow30', 'gram_psd_gate', lambda dx, dy, c: 0 if (dx == G and dy == G and c == G) else (1 if c * c <= dx * dy else 0)),
    ('merge_count_wrong_at_64', 'merge_count', lambda a, b: 0 if a + b == 64 else a + b),
    ('sample_den_wrong_at_2', 'sample_denominator', lambda n: 1 if n == 2 else n * (n - 1)),
]
if __name__ == '__main__':
    mode = sys.argv[1]; t0 = time.time()
    if mode == 'pure':
        out = blank(); run_all(MODEL, 25000, 3000, out); totals(out); out['mode'] = 'pure: Python transcription vs reference; NOT native'
    elif mode == 'selftest':
        base = blank(); run_all(MODEL, 4000, 400, base, False); totals(base)
        res = {}
        for fname, target, fn in FAULTS:
            impl = dict(MODEL); impl[target] = fn; o = blank(); run_all(impl, 4000, 400, o, False); totals(o)
            res[fname] = {'function_mismatches': o['total_function_mismatches'], 'vector_mismatches': o['total_vector_mismatches'], 'detected': o['total_mismatches'] > 0}
        cross = base['vector_checks']['authors_17828']
        out = {'mode': 'selftest', 'baseline_mismatches': base['total_mismatches'], 'faults': res, 'faults_planted': len(FAULTS),
               'faults_detected': sum(1 for v in res.values() if v['detected']),
               'pooled_identity_without_cross_term_false_in': [cross.get('pooled_identity_without_cross_term_is_false', 0), cross.get('pooled_identity_without_cross_term_evaluated', 0)]}
    elif mode == 'native':
        path = sys.argv[2]; prefix = sys.argv[3] if len(sys.argv) > 3 else 'fm_'
        n_random = int(sys.argv[4]) if len(sys.argv) > 4 else 25000; n_mine = int(sys.argv[5]) if len(sys.argv) > 5 else 21000
        lib = ctypes.CDLL(path); impl = {}
        for name in NAMES:
            fn = getattr(lib, prefix + name); fn.argtypes = [ctypes.c_uint64] * ARITY[name]; fn.restype = ctypes.c_uint64; impl[name] = fn
        out = blank(); run_all(impl, n_random, n_mine, out); totals(out)
        out['mode'] = 'native: ctypes calls into ' + path; out['library_sha256'] = hashlib.sha256(open(path, 'rb').read()).hexdigest(); out['symbol_prefix'] = prefix
    out['seconds'] = round(time.time() - t0, 2)
    print(json.dumps(out, indent=1))
