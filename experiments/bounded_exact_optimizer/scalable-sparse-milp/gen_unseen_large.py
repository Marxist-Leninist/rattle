#!/usr/bin/env python3
"""Generate 36 brand-new unseen large-scale sparse LP/MILP benchmark instances (60..200 vars).
Completely disjoint from all 120 frozen models (general-sparse-60, rational-simplex-48, fresh-12).
Tests removal of all small-instance caps:
  - n in [60, 80, 100, 120, 150, 200] variables
  - m up to 205 sparse constraints
  - large exact integer/rational coefficients |a| up to 250, |b| up to 50000
  - signed variable bounds [-50, 50], fractional objectives, continuous + binary + general integer
  - 6 families: exact KKT sparse LP, Farkas infeasible sparse LP, sparse multi-knapsack,
    sparse set cover, fixed-charge capacitated network/facility MILP, signed sparse MILP.
"""
from fractions import Fraction as F
import hashlib
import json
import pathlib
import random


def gen_kkt_sparse_lp(rng, n, m_extra, name):
    """Sparse LP with exact analytically constructed primal x* and nonnegative dual y* (strong duality)."""
    # Choose exact rational x* with denominators in {1, 2, 3, 4} inside signed bounds [-20, 20]
    bounds = []
    x_star = []
    for j in range(n):
        lo = rng.randint(-15, -2)
        hi = rng.randint(5, 20)
        bounds.append([lo, hi])
        mode = rng.random()
        if mode < 0.25:
            x_star.append(F(lo))
        elif mode < 0.50:
            x_star.append(F(hi))
        else:
            den = rng.choice([1, 2, 3, 4])
            num = rng.randint(lo * den + 1, hi * den - 1)
            x_star.append(F(num, den))

    A = []
    b = []
    y_row = []
    # Active tight sparse rows (approx 60% of n) with strictly positive dual multipliers
    n_active = max(10, int(0.6 * n))
    for i in range(n_active):
        k = rng.randint(3, min(7, n))
        cols = sorted(rng.sample(range(n), k))
        row = {str(col): rng.choice([-9, -7, -5, -3, -2, -1, 1, 2, 3, 5, 7, 9]) for col in cols}
        rhs = sum(F(v) * x_star[int(col)] for col, v in row.items())
        # Ensure integer rhs by scaling row by rhs.denominator
        sc = rhs.denominator
        if sc > 1:
            row = {col: v * sc for col, v in row.items()}
            rhs = rhs * sc
        A.append(row)
        b.append(int(rhs))
        y_row.append(F(rng.randint(1, 5), rng.choice([1, 2, 3])))

    # Inactive slack rows (strictly satisfied at x*)
    for i in range(m_extra):
        k = rng.randint(3, min(7, n))
        cols = sorted(rng.sample(range(n), k))
        row = {str(col): rng.choice([-8, -4, -2, -1, 1, 2, 4, 8]) for col in cols}
        val = sum(F(v) * x_star[int(col)] for col, v in row.items())
        slack = F(rng.randint(2, 15))
        rhs = val + slack
        sc = rhs.denominator
        if sc > 1:
            row = {col: v * sc for col, v in row.items()}
            rhs = rhs * sc
        A.append(row)
        b.append(int(rhs))
        y_row.append(F(0))

    # Construct exact c = A^T y_row + y_ub - y_lb obeying complementary slackness!
    c = [F(0)] * n
    for row, yi in zip(A, y_row):
        if yi != 0:
            for col, v in row.items():
                c[int(col)] += yi * v
    for j in range(n):
        lo, hi = bounds[j]
        if x_star[j] == hi:
            c[j] += F(rng.randint(1, 4), rng.choice([1, 2]))
        elif x_star[j] == lo:
            c[j] -= F(rng.randint(1, 4), rng.choice([1, 2]))

    obj = sum(cj * xj for cj, xj in zip(c, x_star))
    return {
        "family": name,
        "kind": "unseen_kkt_lp",
        "c": [str(cj) for cj in c],
        "A": A,
        "b": b,
        "bounds": bounds,
        "integer": [False] * n,
        "known_objective": str(obj),
    }


def gen_farkas_infeasible_lp(rng, n, name):
    """Sparse LP with exact hidden Farkas infeasibility witness over a subset of rows + bounds."""
    bounds = [[rng.randint(-10, 0), rng.randint(5, 25)] for _ in range(n)]
    c = [rng.randint(-20, 20) for _ in range(n)]
    A = []
    b = []
    # Pick a sparse subset of 6..12 rows whose positive combination sums to 0 in A, with sum(y*b) < 0!
    k_rows = min(10, max(6, n // 10))
    # Build k_rows - 1 random sparse rows on a shared subset of ~20 columns, then closing row = -sum(weights * rows)
    active_cols = sorted(rng.sample(range(n), min(n, max(12, n // 3))))
    weights = [rng.randint(1, 3) for _ in range(k_rows - 1)]
    acc = {col: 0 for col in active_cols}
    b_sum = 0
    for r_idx in range(k_rows - 1):
        sub = sorted(rng.sample(active_cols, min(len(active_cols), rng.randint(4, 8))))
        row = {}
        for col in sub:
            v = rng.choice([-7, -5, -3, -2, -1, 1, 2, 3, 5, 7])
            row[str(col)] = v
            acc[col] += weights[r_idx] * v
        bi = rng.randint(-15, 25)
        A.append(row)
        b.append(bi)
        b_sum += weights[r_idx] * bi
    # Closing row: sum_j (-acc[j]) x_j <= -b_sum - gap (strict contradiction!)
    close_row = {str(col): -v for col, v in sorted(acc.items()) if v != 0}
    gap = rng.randint(1, 7)
    A.append(close_row)
    b.append(-b_sum - gap)

    # Add decoy sparse rows and shuffle row order
    n_decoy = max(15, n // 2)
    for _ in range(n_decoy):
        cols = sorted(rng.sample(range(n), rng.randint(3, 7)))
        row = {str(col): rng.choice([-6, -3, -1, 1, 3, 6]) for col in cols}
        A.append(row)
        b.append(rng.randint(20, 120))
    perm = list(range(len(A)))
    rng.shuffle(perm)
    A = [A[i] for i in perm]
    b = [b[i] for i in perm]
    return {
        "family": name,
        "kind": "unseen_farkas_infeasible",
        "c": c,
        "A": A,
        "b": b,
        "bounds": bounds,
        "integer": [False] * n,
        "known_objective": None,
    }


def gen_multi_knapsack(rng, n, m_res, name):
    """Sparse multi-dimensional binary knapsack with large exact coefficients."""
    c = [rng.randint(15, 250) for _ in range(n)]
    A = []
    b = []
    for _ in range(m_res):
        k = max(6, n // 4)
        cols = sorted(rng.sample(range(n), k))
        row = {str(col): rng.randint(5, 80) for col in cols}
        rhs = int(0.45 * sum(row.values()))
        A.append(row)
        b.append(rhs)
    return {
        "family": name,
        "kind": "unseen_milp_knapsack",
        "c": c,
        "A": A,
        "b": b,
        "bounds": [[0, 1] for _ in range(n)],
        "integer": [True] * n,
        "known_objective": None,
    }


def gen_set_cover(rng, n, m_cov, name):
    """Sparse set-cover binary minimization (encoded as max -cost^T x, -A x <= -1)."""
    c = [-rng.randint(10, 150) for _ in range(n)]
    A = []
    b = []
    for i in range(m_cov):
        k = rng.randint(4, min(10, n))
        cols = sorted(rng.sample(range(n), k))
        row = {str(col): -1 for col in cols}
        A.append(row)
        b.append(-1)
    return {
        "family": name,
        "kind": "unseen_milp_setcover",
        "c": c,
        "A": A,
        "b": b,
        "bounds": [[0, 1] for _ in range(n)],
        "integer": [True] * n,
        "known_objective": None,
    }


def gen_fixed_charge(rng, n_fac, name):
    """Fixed-charge capacitated facility/flow MILP: n_fac binaries y_i + n_fac continuous x_i."""
    n = 2 * n_fac
    caps = [rng.randint(20, 60) for _ in range(n_fac)]
    # Maximize profit * x_i - fixed_cost * y_i
    c = [-rng.randint(30, 120) for _ in range(n_fac)] + [rng.randint(5, 18) for _ in range(n_fac)]
    bounds = [[0, 1] for _ in range(n_fac)] + [[0, caps[i]] for i in range(n_fac)]
    integer = [True] * n_fac + [False] * n_fac
    A = []
    b = []
    # Coupling: x_i - cap_i * y_i <= 0
    for i in range(n_fac):
        A.append({str(i): -caps[i], str(n_fac + i): 1})
        b.append(0)
    # Sparse demand / resource constraints linking subsets of continuous flows
    n_res = max(6, n_fac // 4)
    for _ in range(n_res):
        sub = sorted(rng.sample(range(n_fac), min(n_fac, rng.randint(5, 10))))
        row = {str(n_fac + i): rng.randint(1, 5) for i in sub}
        rhs = int(0.55 * sum(caps[i] * row[str(n_fac + i)] for i in sub))
        A.append(row)
        b.append(rhs)
    # Budget constraint on open facilities: sum y_i <= max_open
    max_open = max(3, int(0.5 * n_fac))
    A.append({str(i): 1 for i in range(n_fac)})
    b.append(max_open)
    return {
        "family": name,
        "kind": "unseen_milp_fixed_charge",
        "c": c,
        "A": A,
        "b": b,
        "bounds": bounds,
        "integer": integer,
        "known_objective": None,
    }


def gen_signed_mixed(rng, n, n_int, name):
    """Signed sparse mixed-integer LP with general integer vars in [-8, 8] and continuous in [-50, 50]."""
    bounds = []
    integer = []
    for j in range(n):
        if j < n_int:
            bounds.append([-rng.randint(2, 6), rng.randint(2, 6)])
            integer.append(True)
        else:
            bounds.append([-rng.randint(10, 50), rng.randint(10, 50)])
            integer.append(False)
    c = [rng.randint(-25, 25) for _ in range(n)]
    # Pick a guaranteed feasible anchor point x0 so problem is feasible
    x0 = [rng.randint(lo // 2, hi // 2) for lo, hi in bounds]
    m = max(12, n // 2)
    A = []
    b = []
    for _ in range(m):
        k = rng.randint(3, min(8, n))
        cols = sorted(rng.sample(range(n), k))
        row = {str(col): rng.choice([-7, -5, -3, -2, -1, 1, 2, 3, 5, 7]) for col in cols}
        val0 = sum(v * x0[int(col)] for col, v in row.items())
        A.append(row)
        b.append(val0 + rng.randint(0, 12))
    return {
        "family": name,
        "kind": "unseen_milp_signed",
        "c": c,
        "A": A,
        "b": b,
        "bounds": bounds,
        "integer": integer,
        "known_objective": None,
    }


def main():
    rng = random.Random(2026122599)
    cases = []
    # 8 KKT Sparse LPs (n = 80, 100, 120, 150, 180, 200)
    for n, ext, tag in [
        (80, 25, "unseen_kkt_80_0"),
        (80, 30, "unseen_kkt_80_1"),
        (100, 35, "unseen_kkt_100_0"),
        (100, 40, "unseen_kkt_100_1"),
        (120, 45, "unseen_kkt_120_0"),
        (150, 55, "unseen_kkt_150_0"),
        (180, 65, "unseen_kkt_180_0"),
        (200, 75, "unseen_kkt_200_0"),
    ]:
        cases.append(gen_kkt_sparse_lp(rng, n, ext, tag))

    # 6 Farkas Infeasible Sparse LPs (n = 80..200)
    for n, tag in [
        (80, "unseen_farkas_80_0"),
        (100, "unseen_farkas_100_0"),
        (120, "unseen_farkas_120_0"),
        (150, "unseen_farkas_150_0"),
        (180, "unseen_farkas_180_0"),
        (200, "unseen_farkas_200_0"),
    ]:
        cases.append(gen_farkas_infeasible_lp(rng, n, tag))

    # 6 Sparse Multi-Knapsack Binary MILPs (n = 60, 80, 100, 120)
    for n, mr, tag in [
        (60, 6, "unseen_mknap_60_0"),
        (60, 8, "unseen_mknap_60_1"),
        (80, 6, "unseen_mknap_80_0"),
        (80, 8, "unseen_mknap_80_1"),
        (100, 6, "unseen_mknap_100_0"),
        (120, 6, "unseen_mknap_120_0"),
    ]:
        cases.append(gen_multi_knapsack(rng, n, mr, tag))

    # 6 Sparse Set Cover Binary MILPs (n = 60, 80, 100, 120)
    for n, mc, tag in [
        (60, 20, "unseen_setcover_60_0"),
        (60, 25, "unseen_setcover_60_1"),
        (80, 25, "unseen_setcover_80_0"),
        (80, 30, "unseen_setcover_80_1"),
        (100, 30, "unseen_setcover_100_0"),
        (120, 35, "unseen_setcover_120_0"),
    ]:
        cases.append(gen_set_cover(rng, n, mc, tag))

    # 6 Fixed-Charge Capacitated Facility MILPs (n = 60, 80, 100, 120)
    for nf, tag in [
        (30, "unseen_fixedcharge_60_0"),
        (30, "unseen_fixedcharge_60_1"),
        (40, "unseen_fixedcharge_80_0"),
        (40, "unseen_fixedcharge_80_1"),
        (50, "unseen_fixedcharge_100_0"),
        (60, "unseen_fixedcharge_120_0"),
    ]:
        cases.append(gen_fixed_charge(rng, nf, tag))

    # 4 Signed Sparse Mixed-Integer Models (n = 60, 80, 100, 120)
    for n, ni, tag in [
        (60, 6, "unseen_signed_mixed_60_0"),
        (80, 6, "unseen_signed_mixed_80_0"),
        (100, 8, "unseen_signed_mixed_100_0"),
        (120, 8, "unseen_signed_mixed_120_0"),
    ]:
        cases.append(gen_signed_mixed(rng, n, ni, tag))

    out_path = pathlib.Path(__file__).resolve().parent / "UNSEEN_LARGE_36.json"
    raw = json.dumps(cases, indent=2)
    out_path.write_text(raw)
    print(f"Wrote {len(cases)} unseen large sparse LP/MILP fixtures -> {out_path} (sha256={hashlib.sha256(raw.encode()).hexdigest()[:16]})")


if __name__ == "__main__":
    main()
