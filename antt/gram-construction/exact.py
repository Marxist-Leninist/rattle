# SPDX-License-Identifier: Apache-2.0
"""Exact witnesses for symmetric rational matrices and fixed-size real samples."""
from dataclasses import dataclass
from fractions import Fraction as Q
from itertools import chain


def rational(x):
    if type(x) not in (int, Q):
        raise TypeError("exact int or fractions.Fraction required")
    return Q(x)


def symmetric(rows):
    a = tuple(tuple(map(rational, row)) for row in rows)
    if any(len(row) != len(a) for row in a):
        raise ValueError("square matrix required")
    if any(row[j] != a[j][i] for i, row in enumerate(a) for j in range(i)):
        raise ValueError("symmetric matrix required")
    return a


def bilinear(a, x, y):
    return sum((x[i] * c * y[j] for i, r in enumerate(a) for j, c in enumerate(r)), Q(0))


@dataclass(frozen=True)
class Factor:
    # G = sum_i w_i v_i v_i^T. Distinct unit pivots certify independence.
    terms: tuple
    pivots: tuple


@dataclass(frozen=True)
class Negative:
    direction: tuple


def factor(matrix):
    """Exact symmetric elimination. Also returns a witness in the indefinite case."""
    a = symmetric(matrix)
    active = list(range(len(a)))
    rows = []
    pivots = []
    while active:
        i = min(active, key=lambda j: a[j][j])
        if a[i][i] <= 0:
            x = [Q(0)] * len(a)
            if a[i][i] < 0:
                x[i] = Q(1)
            else:
                j = next((j for j in active if a[i][j]), None)
                if j is None:
                    active.remove(i)
                    continue
                x[j] = Q(1)
                x[i] = -(a[j][j] + 1) / (2 * a[i][j])
            # Lift through all eliminated squares, making each vanish.
            for p, (_, v) in reversed(list(zip(pivots, rows))):
                x[p] = -sum(u * t for u, t in zip(v, x))
            return Negative(tuple(x))
        w = a[i][i]
        v = tuple(c / w for c in a[i])
        rows.append((w, v))
        pivots.append(i)
        active.remove(i)
        a = tuple(tuple(c - w * v[j] * v[k] for k, c in enumerate(row))
                  for j, row in enumerate(a))
    return Factor(tuple(rows), tuple(pivots))


def check(matrix, witness):
    """Independent witness validation uses no elimination or numerical tolerances."""
    a = symmetric(matrix)
    n = len(a)
    if isinstance(witness, Negative):
        x = tuple(map(rational, witness.direction))
        return len(x) == n and bilinear(a, x, x) < 0
    if not isinstance(witness, Factor):
        return False
    rows, pivots = witness.terms, witness.pivots
    if len(rows) != len(pivots) or len(set(pivots)) != len(pivots):
        return False
    if any(type(j) is not int or not 0 <= j < n for j in pivots):
        return False
    for i, (w, v) in enumerate(rows):
        if rational(w) <= 0 or len(v) != n or any(type(c) not in (int, Q) for c in v):
            return False
        if v[pivots[i]] != 1 or any(v[p] for p in pivots[:i]):
            return False
    return all(sum(w * v[j] * v[k] for w, v in rows) == a[j][k]
               for j in range(n) for k in range(n))


def rational_rows(proof):
    """Split each weight p/q into squares via base four, avoiding p*q copies."""
    for w, row in proof.terms:
        num = w.numerator * w.denominator
        scale = Q(1, w.denominator)
        while num:
            num, count = divmod(num, 4)
            for _ in range(count):
                yield tuple(scale * v for v in row)
            scale *= 2


@dataclass(frozen=True)
class Samples:
    # Row j = mean + sum_i h_i[j] sqrt(scale_i) v_i, using i = 1,...,rank.
    count: int
    mean: tuple
    proof: Factor
    scales: tuple


@dataclass(frozen=True)
class Impossible:
    reason: str
    proof: object


def scatter(n, sums, products):
    if type(n) is not int or n < 0:
        raise ValueError("nonnegative integer sample count required")
    s = tuple(map(rational, sums))
    t = symmetric(products)
    if len(s) != len(t):
        raise ValueError("mean and matrix dimensions differ")
    a = tuple(tuple(n * c - s[i] * s[j] for j, c in enumerate(row))
              for i, row in enumerate(t))
    return s, t, a


def samples(n, sums, products):
    """Exact real-valued sample construction with prescribed n, first and second sums."""
    s, t, a = scatter(n, sums, products)
    if n == 0 and any(chain(s, *t)):
        return Impossible("nonzero empty moments", None)
    proof = factor(a)
    if isinstance(proof, Negative):
        return Impossible("negative scatter direction", proof)
    if len(proof.terms) > max(0, n - 1):
        return Impossible("centred rank exceeds n - 1", proof)
    return Samples(n, tuple(v / max(1, n) for v in s), proof,
                   tuple(w / (n * i * (i + 1)) for i, (w, _) in enumerate(proof.terms, 1)))


def contrast(i, j):
    """Entry j (zero based) of contrast i (one based)."""
    return 1 if j < i else -i if j == i else 0


def check_samples(n, sums, products, cert):
    s, t, a = scatter(n, sums, products)
    if n == 0 and any(chain(s, *t)):
        return cert == Impossible("nonzero empty moments", None)
    if not isinstance(cert, (Impossible, Samples)) or not check(a, cert.proof):
        return False
    if isinstance(cert.proof, Negative):
        return cert == Impossible("negative scatter direction", cert.proof)
    rank = len(cert.proof.terms)
    if rank > max(0, n - 1):
        return cert == Impossible("centred rank exceeds n - 1", cert.proof)
    if not isinstance(cert, Samples) or cert.count != n or len(cert.scales) != rank:
        return False
    if len(cert.mean) != len(s) or tuple(max(n, 1) * rational(v) for v in cert.mean) != s:
        return False
    if n == 0:
        return True
    # Only the first rank+1 rows have nonzero contrast. Check their orthogonality.
    h = [tuple(contrast(i, j) for j in range(rank + 1)) for i in range(1, rank + 1)]
    if any(sum(row) != 0 for row in h):
        return False
    if any(sum(u * v for u, v in zip(row, other)) for i, row in enumerate(h) for other in h[:i]):
        return False
    if any(rational(z) <= 0 for z in cert.scales):
        return False
    coeff = tuple(sum(v * v for v in row) * z for row, z in zip(h, cert.scales))
    return all(n * cert.mean[i] * cert.mean[j] +
               sum(k * v[i] * v[j] for k, (_, v) in zip(coeff, cert.proof.terms)) == value
               for i, row in enumerate(t) for j, value in enumerate(row))
