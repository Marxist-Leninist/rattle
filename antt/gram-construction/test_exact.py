# SPDX-License-Identifier: Apache-2.0
"""Independent determinant enumeration, exact witness tests and malformed controls."""
from collections import Counter
from dataclasses import replace
from fractions import Fraction as Q
from hashlib import sha256
from itertools import combinations, permutations, product
import json
from pathlib import Path
import random

from exact import (Factor, Negative, Samples, Impossible, factor, check, rational_rows,
                   samples, check_samples)

if not __debug__:
    raise RuntimeError("assertions required")
counts = Counter()
rng = random.Random(20261226)


def minors(a):
    # Direct Leibniz expansion. No pivots, divisions or call into factor().
    for size in range(1, len(a) + 1):
        for ix in combinations(range(len(a)), size):
            value = 0
            for perm in permutations(ix):
                term = 1
                for j, k in enumerate(perm):
                    term *= a[ix[j]][k] * (-1) ** sum(p > k for p in perm[:j])
                value += term
            if value < 0:
                return False
    return True


def gram(rows, d):
    return tuple(tuple(sum((v[i] * v[j] for v in rows), Q(0)) for j in range(d))
                 for i in range(d))


def exercise(a, expect):
    cert = factor(a)
    assert check(a, cert)
    assert isinstance(cert, Factor) == expect
    if expect:
        counts["gram_factors"] += 1
        assert gram(list(rational_rows(cert)), len(a)) == a
        if cert.terms:
            bad = replace(cert, terms=cert.terms[1:], pivots=cert.pivots[1:])
            assert not check(a, bad)
            counts["dropped_terms_rejected"] += 1
    else:
        counts["negative_directions"] += 1
        assert not check(a, Negative((0,) * len(a)))
        counts["zero_directions_rejected"] += 1


for d in range(4):
    for vals in product(range(-2, 3), repeat=d * (d+1) // 2):
        a = [[0] * d for _ in range(d)]
        for (i, j), x in zip(((i, j) for i in range(d) for j in range(i+1)), vals):
            a[i][j] = a[j][i] = x
        a = tuple(map(tuple, a))
        exercise(a, minors(a))
        counts["exhaustive_principal_minor_checks"] += 1


def sample_test(n, s, t, expect):
    cert = samples(n, s, t)
    assert check_samples(n, s, t, cert)
    assert isinstance(cert, Samples) == expect
    if expect:
        counts["real_sample_constructions"] += 1
        if cert.scales:
            bad = replace(cert, scales=(cert.scales[0] * 2,) + cert.scales[1:])
            assert not check_samples(n, s, t, bad)
            counts["wrong_radicals_rejected"] += 1
    else:
        assert isinstance(cert, Impossible)
        counts[cert.reason] += 1
        assert not check_samples(n, s, t, replace(cert, reason="forged"))


for d in range(1, 9):
    for n in range(11):
        rows = [[Q(rng.randint(-15, 15), rng.randint(1, 9)) for j in range(d)]
                for i in range(n)]
        t = gram(rows, d)
        s = [sum(v[i] for v in rows) for i in range(d)]
        exercise(t, True)
        sample_test(n, s, t, True)
    eye = tuple(tuple(int(i == j) for i in range(d)) for j in range(d))
    sample_test(d, [0] * d, eye, False)
    sample_test(d + 1, [0] * d, eye, True)
    sample_test(0, [0] * d, eye, False)
    sample_test(5, [3] * d, [[0] * d for i in range(d)], False)

# Positive scatter permits real data even though nonnegative integer data fail.
sample_test(2, [1], [[2]], True)
assert not any(x+y == 1 and x*x+y*y == 2 for x, y in product(range(3), repeat=2))
exercise(((Q(2**257 - 1, 3**43),),), True)
exercise(((1, 1, 1), (1, 1, 2), (1, 2, 3)), False)
for f, args in [(factor, ([[1.0]],)), (factor, ([[True]],)), (factor, ([[1, 2]],)),
                (factor, ([[1, 2], [1, 2]],)), (samples, (-1, [], [])),
                (samples, (0, [], [[0]])), (samples, (True, [], []))]:
    try:
        f(*args)
    except (ValueError, TypeError):
        counts["malformed_inputs_rejected"] += 1
    else:
        raise AssertionError(args)
print(json.dumps({"counts": dict(counts), "sha256": {
    p: sha256((Path(__file__).parent / p).read_bytes()).hexdigest()
    for p in ("exact.py", "test_exact.py")}}, indent=2, sort_keys=True))
