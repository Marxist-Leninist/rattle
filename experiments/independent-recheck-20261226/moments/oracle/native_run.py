#!/usr/bin/env python3
"""Split native parity runner around myoracle.py (each part kept short).
  native_run.py LIB.so A            functions (exhaustive+edges+25,000 random each), the 17 published self-test
                                    comparisons one by one, out-of-domain sentinel probes, authors' 17,828 pairs
  native_run.py LIB.so B SEED COUNT my own random signed-vector pairs
"""
import sys, json, ctypes, hashlib, time, random, itertools
import myoracle as O
path, part = sys.argv[1], sys.argv[2]; t0 = time.time()
lib = ctypes.CDLL(path); impl = {}
for name in O.NAMES:
    fn = getattr(lib, 'fm_' + name); fn.argtypes = [ctypes.c_uint64] * O.ARITY[name]; fn.restype = ctypes.c_uint64; impl[name] = fn
out = O.blank(); out['library'] = path; out['library_sha256'] = hashlib.sha256(open(path, 'rb').read()).hexdigest(); out['part'] = part
if part == 'A':
    O.check_functions(impl, 25000, 911, out)
    # the 17 comparisons of the published main(), each evaluated separately through the native exports
    T = [('append_count', (2,), 3), ('append_sum', (3, 3), 6), ('append_square_sum', (5, 3), 14), ('append_product_sum', (11, 3, 1), 14),
         ('merge_count', (1, 2), 3), ('merge_sum', (1, 5), 6), ('merge_square_sum', (1, 13), 14), ('scatter_nonnegative', (3, 6, 14), 1),
         ('scatter_nonnegative', (3, 7, 14), 0), ('scatter_numerator', (3, 6, 14), 6), ('scatter_numerator', (3, 9, 35), 24),
         ('population_denominator', (3,), 9), ('sample_denominator', (3,), 6), ('covariance_magnitude', (3, 6, 9, 14), 12),
         ('covariance_sign', (3, 6, 9, 14), 2), ('gram_psd_gate', (6, 24, 12), 1), ('gram_psd_gate', (6, 24, 13), 0)]
    rows = [[n, list(a), e, O.call(impl, n, a)] for n, a, e in T]
    out['published_selftests'] = {'count': len(rows), 'passed': sum(1 for r in rows if r[2] == r[3]), 'functions_covered': len({r[0] for r in rows}), 'rows': rows}
    # outside the published precondition the guarded wrapper (my code, proved total) must return 2^64-1
    rng = random.Random(4242); S = (1 << 64) - 1; probes = 0; bad = 0; indom = 0
    big = [0, 1, 2, 63, 64, 65, 512, 513, 32256, 32257, 32768, 32769, 16515072, 16515073, 16777216, 16777217, O.G, O.G + 1, 1 << 31, 1 << 32, (1 << 32) + 1, 1 << 62, 1 << 63, S - 1, S]
    for name in O.NAMES:
        ts = set(itertools.islice(itertools.product(big, repeat=O.ARITY[name]), 0, None)) if O.ARITY[name] <= 2 else set()
        while len(ts) < 6000: ts.add(tuple(rng.choice(big) if rng.random() < 0.7 else rng.randrange(1 << 64) for _ in range(O.ARITY[name])))
        for t in ts:
            got = impl[name](*t)
            if O.DOM[name](*t):
                indom += 1; bad += got != O.REF[name](*t)
            else:
                probes += 1; bad += got != S
    out['out_of_domain_probes'] = {'out_of_domain_calls': probes, 'in_domain_calls': indom, 'mismatches': bad}
    O.check_vectors(impl, O.authors_pairs(), 1, out, 'authors_17828', True)
else:
    seed, count = int(sys.argv[3]), int(sys.argv[4])
    O.check_vectors(impl, O.my_pairs(count, seed), seed + 1, out, f'mine_seed{seed}', True)
O.totals(out); out['seconds'] = round(time.time() - t0, 2)
print(json.dumps(out, indent=1))
