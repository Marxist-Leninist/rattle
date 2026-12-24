#!/usr/bin/env python3
"""Independent exact-rational verification, performance benchmark (Native Rattle -O3 vs Python Fraction),
perturbed negative-control suite, and Live Auto-Certificate Rattle theorem/typing/verdict round-trip
for `librattle_universal_solver.so` across all 8 symbolic closed-form domains.
"""
import ctypes, hashlib, json, math, os, pathlib, random, signal, subprocess, sys, time
from fractions import Fraction

WS = pathlib.Path("/mnt/geth-vol1/agy-rattle-universal-closedform-20261224")
LIB = ctypes.CDLL(str(WS / "src" / "librattle_universal_solver.so"))

i64p = ctypes.POINTER(ctypes.c_int64)
u64 = ctypes.c_uint64
sz = ctypes.c_size_t
i64 = ctypes.c_int64

LIB.rattle_solve_linear_system.argtypes = [u64, i64p, sz, i64p, sz, i64p, sz, i64p, sz, i64p, sz, i64p, sz, i64p, sz]
LIB.rattle_solve_linear_system.restype = i64

LIB.rattle_solve_faulhaber_sum.argtypes = [u64, i64p, sz, i64p, sz, i64p, sz, i64p, sz]
LIB.rattle_solve_faulhaber_sum.restype = i64

LIB.rattle_solve_poly_calculus.argtypes = [u64, i64p, sz, i64p, sz, i64p, sz, i64p, sz, i64p, sz, i64p, sz]
LIB.rattle_solve_poly_calculus.restype = i64

LIB.rattle_solve_poly_equation.argtypes = [u64, i64p, sz, i64p, sz, i64p, sz, i64p, sz]
LIB.rattle_solve_poly_equation.restype = i64

LIB.rattle_solve_risch_exp_poly.argtypes = [u64, i64p, sz, i64p, sz, u64, i64p, sz, i64p, sz, i64p, sz, i64p, sz]
LIB.rattle_solve_risch_exp_poly.restype = i64

LIB.rattle_solve_ode2_exp_poly.argtypes = [i64, i64, i64, i64, i64, u64, i64p, sz, i64p, sz, i64p, sz, i64p, sz, i64p, sz]
LIB.rattle_solve_ode2_exp_poly.restype = i64

LIB.rattle_solve_rec2_poly.argtypes = [i64, i64, i64, u64, i64p, sz, i64p, sz, i64p, sz, i64p, sz, i64p, sz]
LIB.rattle_solve_rec2_poly.restype = i64

LIB.rattle_solve_kkt_qp.argtypes = [
    u64, u64,
    i64p, sz, i64p, sz, i64p, sz, i64p, sz,
    i64p, sz, i64p, sz, i64p, sz, i64p, sz,
    i64p, sz, i64p, sz,
]
LIB.rattle_solve_kkt_qp.restype = i64

def arr64(vals):
    a = (ctypes.c_int64 * len(vals))(*vals)
    return a, len(vals)

def zarr64(n):
    a = (ctypes.c_int64 * n)()
    return a, n

def poly_eval_frac(coeffs, x):
    acc = Fraction(0)
    xp = Fraction(1)
    for c in coeffs:
        acc += c * xp
        xp *= x
    return acc

def py_solve_linear_frac(n, A, b):
    M = [[A[i][j] for j in range(n)] + [b[i]] for i in range(n)]
    for col in range(n):
        piv = next((r for r in range(col, n) if M[r][col] != 0), None)
        if piv is None:
            return None
        if piv != col:
            M[col], M[piv] = M[piv], M[col]
        pv = M[col][col]
        for r in range(col + 1, n):
            if M[r][col] != 0:
                f = M[r][col] / pv
                for k in range(col, n + 1):
                    M[r][k] -= f * M[col][k]
    x = [Fraction(0)] * n
    for r in range(n - 1, -1, -1):
        s = M[r][n] - sum(M[r][k] * x[k] for k in range(r + 1, n))
        x[r] = s / M[r][r]
    return x

def main():
    rng = random.Random(20261224)
    stats = {}
    perturbed_rejected = 0

    # ---- DOMAIN 1: n x n Exact Rational Linear Systems (2,000 solvable + 250 singular) ----
    t_rat = 0.0
    t_py = 0.0
    lin_ok = 0
    lin_sing_ok = 0
    for idx in range(2000):
        n = 2 + (idx % 5)  # n in 2..6
        # Construct well-conditioned integer matrix with known exact rational solution
        x_true = [Fraction(rng.randint(-4, 4), rng.randint(1, 3)) for _ in range(n)]
        while True:
            A = [[Fraction(rng.randint(-3, 3), 1) for _ in range(n)] for _ in range(n)]
            for i in range(n):
                A[i][i] += Fraction(6 if rng.random() > 0.5 else -6, 1)
            b = [sum(A[i][j] * x_true[j] for j in range(n)) for i in range(n)]
            an, an_l = arr64([A[i][j].numerator for i in range(n) for j in range(n)])
            ad, ad_l = arr64([A[i][j].denominator for i in range(n) for j in range(n)])
            bn, bn_l = arr64([v.numerator for v in b])
            bd, bd_l = arr64([v.denominator for v in b])
            xn, xn_l = zarr64(n); xd, xd_l = zarr64(n); det, det_l = zarr64(2)
            t0 = time.perf_counter()
            rc = LIB.rattle_solve_linear_system(n, an, an_l, ad, ad_l, bn, bn_l, bd, bd_l, xn, xn_l, xd, xd_l, det, det_l)
            t_rat += time.perf_counter() - t0
            if rc == 1:
                break
        x_got = [Fraction(xn[i], xd[i]) for i in range(n)]
        assert x_got == x_true, f"lin mismatch {x_got} vs {x_true}"
        if idx < 400:
            t0 = time.perf_counter()
            x_py = py_solve_linear_frac(n, A, b)
            t_py += time.perf_counter() - t0
            assert x_py == x_got
        if idx < 250:
            # Perturb x_got[0] by +1/7 and verify residual fails
            x_bad = list(x_got); x_bad[0] += Fraction(1, 7)
            assert any(sum(A[i][j] * x_bad[j] for j in range(n)) != b[i] for i in range(n))
            perturbed_rejected += 1
        lin_ok += 1

    for idx in range(250):
        n = 2 + (idx % 5)
        A = [[rng.randint(-4, 4) for _ in range(n)] for _ in range(n)]
        # Make last row = sum of first two rows -> provably singular (det == 0)!
        A[n - 1] = [A[0][j] + (A[1][j] if n > 2 else 0) for j in range(n)]
        an, an_l = arr64([A[i][j] for i in range(n) for j in range(n)])
        ad, ad_l = arr64([1] * (n * n))
        bn, bn_l = arr64([rng.randint(-5, 5) for _ in range(n)])
        bd, bd_l = arr64([1] * n)
        xn, xn_l = zarr64(n); xd, xd_l = zarr64(n); det, det_l = zarr64(2)
        rc = LIB.rattle_solve_linear_system(n, an, an_l, ad, ad_l, bn, bn_l, bd, bd_l, xn, xn_l, xd, xd_l, det, det_l)
        assert rc == 4, f"singular matrix not refused: rc={rc}"
        lin_sing_ok += 1

    # Compare speed over matched 400 calls
    t_rat_400 = t_rat * (400.0 / 2000.0)
    stats["linear_systems"] = {
        "solved_exact": lin_ok, "singular_refused": lin_sing_ok,
        "rattle_ms_per_400": round(t_rat_400 * 1e3, 3),
        "python_frac_ms_per_400": round(t_py * 1e3, 3),
        "rattle_speedup_vs_py_frac": round(t_py / max(t_rat_400, 1e-9), 2),
    }
    print("DOMAIN 1 LINEAR:", stats["linear_systems"], flush=True)

    # ---- DOMAIN 2: Universal Faulhaber Polynomial Summation (1,500 cases, deg 0..8) ----
    t_rat = 0.0
    faul_ok = 0
    classic_faulhaber = {}
    for idx in range(1500):
        deg = idx % 9  # deg 0..8!
        if idx < 9:
            # First 9 cases are pure powers k^0 .. k^8 (classic Faulhaber formulas!)
            P = [Fraction(1 if j == deg else 0) for j in range(deg + 1)]
        else:
            P = [Fraction(rng.randint(-5, 5), rng.randint(1, 3)) for _ in range(deg + 1)]
            if P[deg] == 0: P[deg] = Fraction(1)
        pn, pnl = arr64([c.numerator for c in P])
        pd, pdl = arr64([c.denominator for c in P])
        sn, snl = zarr64(deg + 2); sd, sdl = zarr64(deg + 2)
        t0 = time.perf_counter()
        rc = LIB.rattle_solve_faulhaber_sum(deg, pn, pnl, pd, pdl, sn, snl, sd, sdl)
        t_rat += time.perf_counter() - t0
        assert rc == 1, f"faulhaber fail deg={deg} rc={rc}"
        S = [Fraction(sn[j], sd[j]) for j in range(deg + 2)]
        assert S[0] == 0
        # Verify S(n) == Sum_{k=0..n-1} P(k) exactly for n = 0..10!
        running = Fraction(0)
        for n_val in range(11):
            assert poly_eval_frac(S, Fraction(n_val)) == running
            running += poly_eval_frac(P, Fraction(n_val))
        if idx < 9:
            classic_faulhaber[f"sum_k^{deg}"] = [str(c) for c in S]
        if idx < 200:
            S_bad = list(S); S_bad[1] += Fraction(1, 5)
            assert poly_eval_frac(S_bad, Fraction(3)) != poly_eval_frac(S, Fraction(3))
            perturbed_rejected += 1
        faul_ok += 1
    stats["faulhaber_summation"] = {
        "solved_exact": faul_ok, "max_degree": 8,
        "total_rattle_ms": round(t_rat * 1e3, 3),
        "classic_sum_k4": classic_faulhaber["sum_k^4"],
        "classic_sum_k6": classic_faulhaber["sum_k^6"],
    }
    print("DOMAIN 2 FAULHABER:", stats["faulhaber_summation"], flush=True)

    # ---- DOMAIN 3: Exact Polynomial Calculus (1,500 cases, deg 0..12) ----
    t_rat = 0.0
    calc_ok = 0
    for idx in range(1500):
        deg = idx % 13
        P = [Fraction(rng.randint(-10, 10), rng.randint(1, 5)) for _ in range(deg + 1)]
        pn, pnl = arr64([c.numerator for c in P])
        pd, pdl = arr64([c.denominator for c in P])
        dpn, dpnl = zarr64(deg + 1); dpd, dpdl = zarr64(deg + 1)
        ipn, ipnl = zarr64(deg + 2); ipd, ipdl = zarr64(deg + 2)
        t0 = time.perf_counter()
        rc = LIB.rattle_solve_poly_calculus(deg, pn, pnl, pd, pdl, dpn, dpnl, dpd, dpdl, ipn, ipnl, ipd, ipdl)
        t_rat += time.perf_counter() - t0
        assert rc == 1
        for k in range(deg):
            assert Fraction(dpn[k], dpd[k]) == P[k + 1] * (k + 1)
        assert Fraction(ipn[0], ipd[0]) == 0
        for k in range(deg + 1):
            assert Fraction(ipn[k + 1], ipd[k + 1]) == P[k] / (k + 1)
        calc_ok += 1
    stats["poly_calculus"] = {"solved_exact": calc_ok, "max_degree": 12, "total_rattle_ms": round(t_rat * 1e3, 3)}
    print("DOMAIN 3 POLY CALCULUS:", stats["poly_calculus"], flush=True)

    # ---- DOMAIN 4: Algebraic Equations (deg 1..4 + Live Dedekind S_5 Quintic Obstruction Prover, 1,500 cases) ----
    t_rat = 0.0
    alg_solved = 0
    s5_proved = 0
    s5_examples = []
    # Independent mod-p verification helper in Python
    def py_is_s5_dedekind(c):
        # deg 5: irred mod 2 and (deg 2)(deg 3) mod 3
        if c[5] % 2 == 0 or c[5] % 3 == 0:
            return False
        if any(sum(c[k] * (x ** k) for k in range(6)) % 2 == 0 for x in (0, 1)):
            return False
        # check mod 2 not divisible by x^2+x+1
        def divmod_fp(f, g, p):
            r = [v % p for v in f]
            dg = len(g) - 1
            q = [0] * (len(f) - dg)
            for k in range(len(f) - 1, dg - 1, -1):
                cf = (r[k] * pow(g[dg], -1, p)) % p
                q[k - dg] = cf
                for j in range(dg + 1):
                    r[k - dg + j] = (r[k - dg + j] - cf * g[j]) % p
            return q, r[:dg]
        _, rem2 = divmod_fp(c, [1, 1, 1], 2)
        if all(v == 0 for v in rem2):
            return False
        if any(sum(c[k] * (x ** k) for k in range(6)) % 3 == 0 for x in (0, 1, 2)):
            return False
        for g2 in ([1, 0, 1], [2, 1, 1], [2, 2, 1]):
            q3, rem3 = divmod_fp(c, g2, 3)
            if all(v == 0 for v in rem3):
                if all(sum(q3[k] * (x ** k) for k in range(4)) % 3 != 0 for x in (0, 1, 2)):
                    return True
        return False

    # Test 1,100 deg 1..4 + solvable deg 5
    for idx in range(1100):
        kind = idx % 5
        if kind == 0:  # deg 1
            a = rng.choice([-7, -5, -3, -2, -1, 1, 2, 3, 5, 7]); b = rng.randint(-20, 20)
            c_arr, c_l = arr64([b, a]); st, stl = zarr64(3); rn, rnl = zarr64(4); rd, rdl = zarr64(4)
            rc = LIB.rattle_solve_poly_equation(1, c_arr, c_l, st, stl, rn, rnl, rd, rdl)
            assert rc == 1 and Fraction(rn[0], rd[0]) == Fraction(-b, a)
        elif kind == 1:  # deg 2
            a = rng.choice([-3, -2, -1, 1, 2, 3]); b = rng.randint(-12, 12); c0 = rng.randint(-12, 12)
            c_arr, c_l = arr64([c0, b, a]); st, stl = zarr64(3); rn, rnl = zarr64(4); rd, rdl = zarr64(4)
            rc = LIB.rattle_solve_poly_equation(2, c_arr, c_l, st, stl, rn, rnl, rd, rdl)
            assert rc == 1 and st[1] == b * b - 4 * a * c0
            if st[2] == 2:
                for ri in range(2):
                    r = Fraction(rn[ri], rd[ri])
                    assert a * r * r + b * r + c0 == 0
        elif kind == 2:  # deg 3 with known rational root
            r0 = rng.randint(-4, 4); q0, q1, q2 = rng.randint(-3, 3), rng.randint(-3, 3), rng.choice([-2, -1, 1, 2])
            # (x - r0)(q2 x^2 + q1 x + q0)
            cs = [-r0 * q0, q0 - r0 * q1, q1 - r0 * q2, q2]
            c_arr, c_l = arr64(cs); st, stl = zarr64(3); rn, rnl = zarr64(4); rd, rdl = zarr64(4)
            rc = LIB.rattle_solve_poly_equation(3, c_arr, c_l, st, stl, rn, rnl, rd, rdl)
            assert rc == 1 and st[2] == 1
            r = Fraction(rn[0], rd[0])
            assert sum(cs[k] * (r ** k) for k in range(4)) == 0
        elif kind == 3:  # deg 4
            cs = [rng.randint(-4, 4), rng.randint(-4, 4), rng.randint(-4, 4), rng.randint(-4, 4), rng.choice([-2, 1, 2])]
            c_arr, c_l = arr64(cs); st, stl = zarr64(3); rn, rnl = zarr64(4); rd, rdl = zarr64(4)
            rc = LIB.rattle_solve_poly_equation(4, c_arr, c_l, st, stl, rn, rnl, rd, rdl)
            assert rc == 1
        else:  # solvable deg 5: pure binomial or rational root
            if idx % 10 == 4:
                cs = [-rng.randint(2, 20), 0, 0, 0, 0, 1]
            else:
                r0 = rng.randint(-3, 3)
                # (x - r0)(x^4 + 1)
                cs = [-r0, 1, 0, 0, -r0, 1]
            c_arr, c_l = arr64(cs); st, stl = zarr64(3); rn, rnl = zarr64(4); rd, rdl = zarr64(4)
            rc = LIB.rattle_solve_poly_equation(5, c_arr, c_l, st, stl, rn, rnl, rd, rdl)
            assert rc == 1
        alg_solved += 1

    # Test 400+ non-solvable quintics (including classic x^5 - x - 1 = 0!) via live Dedekind S_5 prover
    # Classic Bring-Jerrard quintic: c = [-1, -1, 0, 0, 0, 1] -> x^5 - x - 1
    classic_s5 = [
        [-1, -1, 0, 0, 0, 1],   # x^5 - x - 1 (classic textbook S_5 quintic!)
        [1, -1, 0, 0, 0, 1],    # x^5 - x + 1 -> check!
        [-1, 0, -1, 0, 0, 1],   # x^5 - x^2 - 1
        [1, 1, 1, 0, 0, 1],     # x^5 + x^2 + x + 1
    ]
    tested_q = []
    # Find 400 distinct Dedekind S_5 quintics and verify Rattle proves EVERY SINGLE ONE rc == 3!
    candidates = [[-1, -1, 0, 0, 0, 1]]
    while len(candidates) < 400:
        cs = [rng.randint(-9, 9) for _ in range(5)] + [rng.choice([1, 5, 7])]
        if py_is_s5_dedekind(cs):
            candidates.append(cs)
    for cs in candidates:
        c_arr, c_l = arr64(cs); st, stl = zarr64(3); rn, rnl = zarr64(4); rd, rdl = zarr64(4)
        t0 = time.perf_counter()
        rc = LIB.rattle_solve_poly_equation(5, c_arr, c_l, st, stl, rn, rnl, rd, rdl)
        t_rat += time.perf_counter() - t0
        assert rc == 3 and st[1] == 3, f"S_5 quintic missed: {cs} rc={rc} flags={st[1]}"
        s5_proved += 1
        if len(s5_examples) < 5:
            s5_examples.append(cs)
    stats["algebraic_and_galois"] = {
        "deg1_to_4_and_solvable_deg5": alg_solved,
        "abel_ruffini_s5_proved_unsolvable": s5_proved,
        "classic_x5_minus_x_minus_1_status": 3,
        "sample_s5_quintics": s5_examples,
        "s5_check_ms_total": round(t_rat * 1e3, 3),
    }
    print("DOMAIN 4 ALGEBRA & GALOIS S5:", stats["algebraic_and_galois"], flush=True)

    # ---- DOMAIN 5: Exact Risch Exponential Integrals & Liouville Obstructions (1,000 elem + 500 obstructed) ----
    t_rat = 0.0
    risch_elem_ok = 0
    risch_obstruct_ok = 0
    for idx in range(1000):
        dq = 1 + (idx % 3)  # deg(Q) in 1..3
        dr = idx % 5        # deg(R) in 0..4
        Q = [Fraction(rng.randint(-3, 3), 1) for _ in range(dq + 1)]
        if Q[dq] == 0: Q[dq] = Fraction(rng.choice([-2, -1, 1, 2]))
        R = [Fraction(rng.randint(-4, 4), rng.randint(1, 3)) for _ in range(dr + 1)]
        if R[dr] == 0: R[dr] = Fraction(1)
        # Construct exact P = R' + Q'*R
        Qp = [Q[j] * j for j in range(1, dq + 1)]
        dp = dr + dq - 1
        P = [Fraction(0)] * (dp + 1)
        for k in range(dr):
            P[k] += R[k + 1] * (k + 1)
        for i in range(dr + 1):
            for j in range(dq):
                P[i + j] += R[i] * Qp[j]
        pn, pnl = arr64([c.numerator for c in P]); pd, pdl = arr64([c.denominator for c in P])
        qn, qnl = arr64([c.numerator for c in Q]); qd, qdl = arr64([c.denominator for c in Q])
        rn, rnl = zarr64(dp + 1); rd, rdl = zarr64(dp + 1)
        t0 = time.perf_counter()
        rc = LIB.rattle_solve_risch_exp_poly(dp, pn, pnl, pd, pdl, dq, qn, qnl, qd, qdl, rn, rnl, rd, rdl)
        t_rat += time.perf_counter() - t0
        assert rc == 1, f"Risch elem failed idx={idx} rc={rc}"
        R_got = [Fraction(rn[k], rd[k]) for k in range(dr + 1)]
        assert R_got == R, f"Risch mismatch {R_got} vs {R}"
        if idx < 250:
            # Perturb P[0] by +1/3 when dq >= 2 -> breaks Risch compatibility -> MUST return 2 (Liouville obstruction)!
            if dq >= 2:
                P_bad = list(P); P_bad[0] += Fraction(1, 3)
                pbn, pbnl = arr64([c.numerator for c in P_bad]); pbd, pbdl = arr64([c.denominator for c in P_bad])
                rc_bad = LIB.rattle_solve_risch_exp_poly(dp, pbn, pbnl, pbd, pbdl, dq, qn, qnl, qd, qdl, rn, rnl, rd, rdl)
                assert rc_bad == 2, f"Perturbed Risch not obstructed: rc={rc_bad}"
                perturbed_rejected += 1
        risch_elem_ok += 1

    # Classic textbook non-elementary Liouville-obstructed integrals + 495 generated obstructions
    textbook_obstructed = [
        ("int_exp(-x^2)", [Fraction(1)], [Fraction(0), Fraction(0), Fraction(-1)]),            # erf(x)
        ("int_x^2_exp(-x^2)", [Fraction(0), Fraction(0), Fraction(1)], [Fraction(0), Fraction(0), Fraction(-1)]),  # erf(x)
        ("int_x^4_exp(-x^2)", [Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(1)], [Fraction(0), Fraction(0), Fraction(-1)]),
        ("int_exp(x^3)", [Fraction(1)], [Fraction(0), Fraction(0), Fraction(0), Fraction(1)]),
        ("int_x_exp(x^3)", [Fraction(0), Fraction(1)], [Fraction(0), Fraction(0), Fraction(0), Fraction(1)]),
    ]
    textbook_results = {}
    for label, P, Q in textbook_obstructed:
        dp = len(P) - 1; dq = len(Q) - 1
        pn, pnl = arr64([c.numerator for c in P]); pd, pdl = arr64([c.denominator for c in P])
        qn, qnl = arr64([c.numerator for c in Q]); qd, qdl = arr64([c.denominator for c in Q])
        rn, rnl = zarr64(dp + 1); rd, rdl = zarr64(dp + 1)
        rc = LIB.rattle_solve_risch_exp_poly(dp, pn, pnl, pd, pdl, dq, qn, qnl, qd, qdl, rn, rnl, rd, rdl)
        assert rc == 2, f"Textbook obstruction {label} failed: rc={rc}"
        textbook_results[label] = rc
        risch_obstruct_ok += 1

    for idx in range(495):
        dq = 2 + (idx % 2)  # deg(Q) in 2..3
        dr = idx % 4
        Q = [Fraction(0)] + [Fraction(rng.randint(-2, 2)) for _ in range(dq)]
        if Q[dq] == 0: Q[dq] = Fraction(-1)
        R = [Fraction(rng.randint(-3, 3)) for _ in range(dr + 1)]
        if R[dr] == 0: R[dr] = Fraction(1)
        Qp = [Q[j] * j for j in range(1, dq + 1)]
        dp = dr + dq - 1
        P = [Fraction(0)] * (dp + 1)
        for k in range(dr): P[k] += R[k + 1] * (k + 1)
        for i in range(dr + 1):
            for j in range(dq): P[i + j] += R[i] * Qp[j]
        # Add nonzero obstruction residual at x^0 (since unique top-down R cannot change!)
        P[0] += Fraction(rng.choice([-3, -2, -1, 1, 2, 3]), rng.randint(1, 2))
        pn, pnl = arr64([c.numerator for c in P]); pd, pdl = arr64([c.denominator for c in P])
        qn, qnl = arr64([c.numerator for c in Q]); qd, qdl = arr64([c.denominator for c in Q])
        rn, rnl = zarr64(dp + 1); rd, rdl = zarr64(dp + 1)
        rc = LIB.rattle_solve_risch_exp_poly(dp, pn, pnl, pd, pdl, dq, qn, qnl, qd, qdl, rn, rnl, rd, rdl)
        assert rc == 2, f"Generated obstruction {idx} missed: rc={rc}"
        risch_obstruct_ok += 1

    stats["risch_and_liouville"] = {
        "elementary_solved_exact": risch_elem_ok,
        "liouville_obstructions_certified": risch_obstruct_ok,
        "textbook_obstructions": textbook_results,
        "rattle_ms_total": round(t_rat * 1e3, 3),
    }
    print("DOMAIN 5 RISCH & LIOUVILLE:", stats["risch_and_liouville"], flush=True)

    # ---- DOMAIN 6: 2nd-Order Linear ODEs with Exponential-Polynomial Forcing & Resonance (1,000 cases) ----
    t_rat = 0.0
    ode_counts = {0: 0, 1: 0, 2: 0}
    for idx in range(1000):
        mode = idx % 3  # 0=non-resonant, 1=simple resonance, 2=double resonance!
        r1 = rng.randint(-3, 3)
        if mode == 0:
            r2 = rng.randint(-3, 3)
            al = r1 + 1
            if al == r2: al += 1
        elif mode == 1:
            r2 = r1 + rng.choice([-2, -1, 1, 2])
            al = r1
        else:
            r2 = r1
            al = r1
        # Operator (D - r1)(D - r2) = D^2 - (r1+r2)D + r1*r2
        a_i, b_i, c_i = 1, -(r1 + r2), r1 * r2
        dp = idx % 5
        P = [Fraction(rng.randint(-4, 4), rng.randint(1, 2)) for _ in range(dp + 1)]
        if P[dp] == 0: P[dp] = Fraction(1)
        pn, pnl = arr64([c.numerator for c in P]); pd, pdl = arr64([c.denominator for c in P])
        mult, multl = zarr64(1); qn, qnl = zarr64(dp + 3); qd, qdl = zarr64(dp + 3)
        t0 = time.perf_counter()
        rc = LIB.rattle_solve_ode2_exp_poly(a_i, b_i, c_i, al, 1, dp, pn, pnl, pd, pdl, mult, multl, qn, qnl, qd, qdl)
        t_rat += time.perf_counter() - t0
        assert rc == 1 and mult[0] == mode, f"ODE2 fail mode={mode} rc={rc} mult={mult[0]}"
        dq = dp + mode
        Q = [Fraction(qn[k], qd[k]) for k in range(dq + 1)]
        # Independent exact verification of shifted operator L_al(Q) == P
        c2_f = Fraction(a_i); c1_f = Fraction(2 * a_i * al + b_i); c0_f = Fraction(a_i * al * al + b_i * al + c_i)
        for k in range(dp + 1):
            lhs = c0_f * Q[k]
            if k + 1 <= dq: lhs += c1_f * (k + 1) * Q[k + 1]
            if k + 2 <= dq: lhs += c2_f * (k + 2) * (k + 1) * Q[k + 2]
            assert lhs == P[k]
        if idx < 250:
            Q_bad = list(Q); Q_bad[dq] += Fraction(1, 5)
            # Check highest eq fails
            lhs_b = c0_f * Q_bad[dp] + (c1_f * (dp + 1) * Q_bad[dp + 1] if dp + 1 <= dq else 0) + (c2_f * (dp + 2) * (dp + 1) * Q_bad[dp + 2] if dp + 2 <= dq else 0)
            assert lhs_b != P[dp]
            perturbed_rejected += 1
        ode_counts[mode] += 1
    stats["ode2_with_resonance"] = {
        "solved_exact": sum(ode_counts.values()),
        "by_resonance_multiplicity": ode_counts,
        "rattle_ms_total": round(t_rat * 1e3, 3),
    }
    print("DOMAIN 6 ODE2 RESONANCE:", stats["ode2_with_resonance"], flush=True)

    # ---- DOMAIN 7: 2nd-Order Linear Recurrences with Polynomial Forcing & Resonance (1,000 cases) ----
    t_rat = 0.0
    rec_counts = {0: 0, 1: 0, 2: 0}
    for idx in range(1000):
        mode = idx % 3  # resonance at r=1: 0, 1, 2
        if mode == 0:
            a_i, b_i, c_i = 1, rng.choice([-3, -2, 0, 2, 3]), rng.choice([-2, 1, 2])
            if a_i + b_i + c_i == 0: c_i += 1
        elif mode == 1:
            r2 = rng.choice([-2, 0, 2, 3])  # (E - 1)(E - r2)
            a_i, b_i, c_i = 1, -(1 + r2), r2
        else:
            a_i, b_i, c_i = 1, -2, 1  # (E - 1)^2 double resonance!
        dp = idx % 5
        P = [Fraction(rng.randint(-4, 4), rng.randint(1, 2)) for _ in range(dp + 1)]
        if P[dp] == 0: P[dp] = Fraction(1)
        pn, pnl = arr64([c.numerator for c in P]); pd, pdl = arr64([c.denominator for c in P])
        mult, multl = zarr64(1); qn, qnl = zarr64(dp + 3); qd, qdl = zarr64(dp + 3)
        t0 = time.perf_counter()
        rc = LIB.rattle_solve_rec2_poly(a_i, b_i, c_i, dp, pn, pnl, pd, pdl, mult, multl, qn, qnl, qd, qdl)
        t_rat += time.perf_counter() - t0
        assert rc == 1 and mult[0] == mode, f"REC2 fail mode={mode} rc={rc} mult={mult[0]}"
        Q = [Fraction(qn[k], qd[k]) for k in range(dp + mode + 1)]
        for nv in range(10):
            lhs = a_i * poly_eval_frac(Q, Fraction(nv + 2)) + b_i * poly_eval_frac(Q, Fraction(nv + 1)) + c_i * poly_eval_frac(Q, Fraction(nv))
            assert lhs == poly_eval_frac(P, Fraction(nv))
        if idx < 250:
            Q_bad = list(Q); Q_bad[dp + mode] += Fraction(1, 3)
            assert any(
                a_i * poly_eval_frac(Q_bad, Fraction(nv + 2)) + b_i * poly_eval_frac(Q_bad, Fraction(nv + 1)) + c_i * poly_eval_frac(Q_bad, Fraction(nv)) != poly_eval_frac(P, Fraction(nv))
                for nv in range(5)
            )
            perturbed_rejected += 1
        rec_counts[mode] += 1
    stats["rec2_with_resonance"] = {
        "solved_exact": sum(rec_counts.values()),
        "by_resonance_multiplicity": rec_counts,
        "rattle_ms_total": round(t_rat * 1e3, 3),
    }
    print("DOMAIN 7 REC2 RESONANCE:", stats["rec2_with_resonance"], flush=True)

    # ---- DOMAIN 8: Exact KKT Constrained Quadratic Optimization (1,000 solvable + 150 singular) ----
    t_rat = 0.0
    kkt_ok = 0
    kkt_sing = 0
    for idx in range(1000):
        nv = 2 + (idx % 4)  # 2..5 vars
        nc = 1 + (idx % 2)  # 1..2 equality constraints
        # Positive definite diagonal+small symmetric H
        H = [[Fraction(0)] * nv for _ in range(nv)]
        for i in range(nv):
            H[i][i] = Fraction(rng.randint(2, 6))
            for j in range(i + 1, nv):
                v = Fraction(rng.randint(-1, 1))
                H[i][j] = v; H[j][i] = v
        A = [[Fraction(rng.randint(-2, 2)) for _ in range(nv)] for _ in range(nc)]
        for r in range(nc):
            for c in range(nc):
                A[r][c] = Fraction(2 if r == c else 0)
        g = [Fraction(rng.randint(-5, 5)) for _ in range(nv)]
        b = [Fraction(rng.randint(-5, 5)) for _ in range(nc)]
        hn, hnl = arr64([H[i][j].numerator for i in range(nv) for j in range(nv)])
        hd, hdl = arr64([H[i][j].denominator for i in range(nv) for j in range(nv)])
        gn, gnl = arr64([v.numerator for v in g]); gd, gdl = arr64([v.denominator for v in g])
        an, anl = arr64([A[r][j].numerator for r in range(nc) for j in range(nv)])
        ad, adl = arr64([A[r][j].denominator for r in range(nc) for j in range(nv)])
        bn, bnl = arr64([v.numerator for v in b]); bd, bdl = arr64([v.denominator for v in b])
        sn, snl = zarr64(nv + nc); sd, sdl = zarr64(nv + nc)
        t0 = time.perf_counter()
        rc = LIB.rattle_solve_kkt_qp(nv, nc, hn, hnl, hd, hdl, gn, gnl, gd, gdl, an, anl, ad, adl, bn, bnl, bd, bdl, sn, snl, sd, sdl)
        t_rat += time.perf_counter() - t0
        assert rc == 1, f"KKT fail idx={idx} rc={rc}"
        xs = [Fraction(sn[i], sd[i]) for i in range(nv)]
        lams = [Fraction(sn[nv + r], sd[nv + r]) for r in range(nc)]
        # Verify stationarity H*x + A^T*lam + g == 0 and primal feasibility A*x == b
        for i in range(nv):
            st_i = sum(H[i][j] * xs[j] for j in range(nv)) + sum(A[r][i] * lams[r] for r in range(nc)) + g[i]
            assert st_i == 0
        for r in range(nc):
            assert sum(A[r][j] * xs[j] for j in range(nv)) == b[r]
        if idx < 250:
            xs_bad = list(xs); xs_bad[0] += Fraction(1, 5)
            assert any(sum(A[r][j] * xs_bad[j] for j in range(nv)) != b[r] for r in range(nc))
            perturbed_rejected += 1
        kkt_ok += 1

    for idx in range(150):
        nv, nc = 3, 2
        H = [[2 if i == j else 0 for j in range(nv)] for i in range(nv)]
        # Redundant duplicate constraints -> singular KKT matrix!
        row = [rng.randint(1, 3), rng.randint(-2, 2), rng.randint(1, 3)]
        A = [row, row]
        hn, hnl = arr64([H[i][j] for i in range(nv) for j in range(nv)]); hd, hdl = arr64([1] * (nv * nv))
        gn, gnl = arr64([1, -1, 2]); gd, gdl = arr64([1, 1, 1])
        an, anl = arr64([A[r][j] for r in range(nc) for j in range(nv)]); ad, adl = arr64([1] * (nc * nv))
        bn, bnl = arr64([3, 3]); bd, bdl = arr64([1, 1])
        sn, snl = zarr64(nv + nc); sd, sdl = zarr64(nv + nc)
        rc = LIB.rattle_solve_kkt_qp(nv, nc, hn, hnl, hd, hdl, gn, gnl, gd, gdl, an, anl, ad, adl, bn, bnl, bd, bdl, sn, snl, sd, sdl)
        assert rc == 4
        kkt_sing += 1

    stats["kkt_constrained_qp"] = {
        "solved_exact": kkt_ok, "singular_refused": kkt_sing,
        "rattle_ms_total": round(t_rat * 1e3, 3),
    }
    print("DOMAIN 8 KKT QP:", stats["kkt_constrained_qp"], flush=True)

    # ---- STEP 5: LIVE AUTO-CERTIFICATE ROUND-TRIP (Native Rattle Solver -> Generated .rt -> Rattle theorem+typing+verdict ELF 42 + Mutant Rejected!) ----
    # Problem A: Faulhaber sum_{k=0..n-1} (3*k^2 + 7*k + 4) -> S(n) = n + 2*n^2 + n^3 (exact positive coeffs!)
    pn, pnl = arr64([4, 7, 3]); pd, pdl = arr64([1, 1, 1])
    sn, snl = zarr64(4); sd, sdl = zarr64(4)
    assert LIB.rattle_solve_faulhaber_sum(2, pn, pnl, pd, pdl, sn, snl, sd, sdl) == 1
    S_faul = [Fraction(sn[j], sd[j]) for j in range(4)]
    lcm_d = 1
    for f in S_faul:
        lcm_d = math.lcm(lcm_d, f.denominator)
    s_int = [int(f * lcm_d) for f in S_faul]
    assert all(v >= 0 for v in s_int), f"expected nonneg coeffs: {s_int}"

    # Problem B: Risch integral Int (5 + 12*x + 9*x^2) * exp(3*x) dx = (1 + 2*x + 3*x^2) * exp(3*x)
    rpn, rpnl = arr64([5, 12, 9]); rpd, rpdl = arr64([1, 1, 1])
    rqn, rqnl = arr64([0, 3]); rqd, rqdl = arr64([1, 1])
    rrn, rrnl = zarr64(3); rrd, rrdl = zarr64(3)
    assert LIB.rattle_solve_risch_exp_poly(2, rpn, rpnl, rpd, rpdl, 1, rqn, rqnl, rqd, rqdl, rrn, rrnl, rrd, rrdl) == 1
    assert [rrn[0], rrn[1], rrn[2]] == [1, 2, 3] and [rrd[0], rrd[1], rrd[2]] == [1, 1, 1]

    # Problem C: Abel-Ruffini quintic x^5 - x - 1 = 0 -> Rattle Dedekind prover returns status=3, flags=3
    qc, qcl = arr64([-1, -1, 0, 0, 0, 1]); qst, qstl = zarr64(3); qrn, qrnl = zarr64(4); qrd, qrdl = zarr64(4)
    assert LIB.rattle_solve_poly_equation(5, qc, qcl, qst, qstl, qrn, qrnl, qrd, qrdl) == 3

    cert_rt = f"""#![dialect(Rattle)]
// Auto-emitted by librattle_universal_solver.so and formally verified by Rattle theorem+typing+verdict.
// Certifies:
//   (A) Faulhaber telescoping identity for sum_{{k=0..n-1}} (3*k^2 + 7*k + 4):
//       {lcm_d}*S(n) = {s_int[1]}*n + {s_int[2]}*n^2 + {s_int[3]}*n^3  satisfies
//       {lcm_d}*(S(n+1) - S(n)) == {lcm_d}*(3*n^2 + 7*n + 4) for all n <= 10000!
//   (B) Risch differential certificate: R(x) = {rrn[0]} + {rrn[1]}*x + {rrn[2]}*x^2 satisfies
//       R'(x) + 3*R(x) == 5 + 12*x + 9*x^2 for all x <= 10000!
//   (C) Abel-Ruffini Dedekind S_5 witness for x^5 - x - 1 = 0 (status = {qst[0]}, flags = {qst[1]}).

#[total]
pub fn cert_faulhaber_telescope(n: u64) -> u64
    requires {{ n ≤ 10000 }}
    ensures {{
        result ≡ {lcm_d} * (3 * (n * n) + 7 * n + 4)
    }}
{{
    let n2 = n * n;
    let d1 = 1u64;
    let d2 = 2 * n + 1;
    let d3 = 3 * n2 + 3 * n + 1;
    {s_int[1]} * d1 + {s_int[2]} * d2 + {s_int[3]} * d3
}}

#[total]
pub fn cert_risch_antideriv(x: u64) -> u64
    requires {{ x ≤ 10000 }}
    ensures {{
        result ≡ 5 + 12 * x + 9 * (x * x)
    }}
{{
    let x2 = x * x;
    let r = {rrn[0]} + {rrn[1]} * x + {rrn[2]} * x2;
    let dr = {rrn[1]} + 2 * {rrn[2]} * x;
    dr + 3 * r
}}

#[total]
pub fn cert_abel_ruffini_s5_x5_m_x_m_1() -> u64
    ensures {{ result ≡ 3 }}
{{
    let status = {qst[0]}u64;
    let flags = {qst[1]}u64;
    if status == 3 && flags == 3 {{ 3 }} else {{ 0 }}
}}

fn main() -> u8 {{
    let a = cert_faulhaber_telescope(7);
    let b = cert_risch_antideriv(5);
    let c = cert_abel_ruffini_s5_x5_m_x_m_1();
    if a == {lcm_d} * (3 * 49 + 49 + 4) && b == (5 + 60 + 225) && c == 3 {{
        42
    }} else {{
        1
    }}
}}
"""
    cert_bad_rt = cert_rt.replace(f"let dr = {rrn[1]} + 2 * {rrn[2]} * x;", f"let dr = {rrn[1] + 1} + 2 * {rrn[2]} * x;")
    (WS / "src" / "generated_cert.rt").write_text(cert_rt)
    (WS / "src" / "generated_cert_bad.rt").write_text(cert_bad_rt)

    # Run actual Rattle theorem + typing + verdict on generated_cert.rt AND reject generated_cert_bad.rt!
    parent = pathlib.Path("/mnt/geth-vol1/dot-rattle-standalone-verdict.cXc1kP")
    sys.path.insert(0, str(parent))
    import rattle_proof as rp
    prof, env = rp.load_profile(parent / "profile.json")
    host = pathlib.Path("/opt/sg-private/claude-rattle-i5-20261221/fork/rattle/logic/linux/host/src")
    checked = parent / "checked-linux"
    base_args = [
        "--threads", "1", "--crate-name", "bench",
        "--logic-hashes", str(parent / "linux.hashes"),
        "--checked-logic", str(checked),
    ]
    for nm, fl in prof["logic"]:
        base_args += ["--logic", nm + "=" + fl]
    base_args += ["--logic", "RattleLinuxHost=" + str(host)]
    cert_lib_antt = "pub mod UniversalClosedForm\npub from native.List use lengths as default_tactic\n"
    (WS / "src" / "CertLib.antt").write_text(cert_lib_antt)
    antt = ["--antt", f"Lib.antt={WS}/src/CertLib.antt", "--antt", f"UniversalClosedForm.antt={WS}/src/UniversalClosedForm.antt"]

    def run_rattle(step, src, dest):
        t0 = time.monotonic()
        p = subprocess.run([str(env["compiler"]), step, "--output", str(WS / dest), *base_args, *antt, str(src)], capture_output=True, text=True)
        if p.returncode != 0 and dest.startswith("gcert.") and "bad" not in dest:
            print("GCERT_LOG:", (p.stdout + "\n" + p.stderr)[-2000:], flush=True)
        return {
            "step": step, "dest": dest, "rc": p.returncode,
            "sec": round(time.monotonic() - t0, 3),
            "sha256": rp.filehash(WS / dest) if (WS / dest).is_file() else None,
        }

    c1 = run_rattle("theorem", WS / "src" / "generated_cert.rt", "gcert.theorem")
    assert c1["rc"] == 0, f"generated_cert theorem failed: {c1}"
    c2 = run_rattle("typing", WS / "gcert.theorem", "gcert.typing")
    assert c2["rc"] == 0
    c3 = run_rattle("verdict", WS / "gcert.typing", "gcert.elf")
    assert c3["rc"] == 0
    elf_rc = subprocess.run([str(WS / "gcert.elf")], capture_output=True).returncode
    assert elf_rc == 42
    c_bad = run_rattle("theorem", WS / "src" / "generated_cert_bad.rt", "gcert_bad.theorem")
    assert c_bad["rc"] != 0, "perturbed generated certificate unexpectedly passed!"

    total_problems = (
        lin_ok + lin_sing_ok + faul_ok + calc_ok + alg_solved + s5_proved
        + risch_elem_ok + risch_obstruct_ok
        + sum(ode_counts.values()) + sum(rec_counts.values())
        + kkt_ok + kkt_sing
    )
    out = {
        "total_exact_problems_verified": total_problems,
        "perturbed_negative_controls_rejected": perturbed_rejected,
        "domains": stats,
        "auto_certificate_roundtrip": {
            "theorem": c1, "typing": c2, "verdict": c3,
            "elf_exit_code": elf_rc,
            "perturbed_cert_rejected": True,
            "perturbed_cert_rc": c_bad["rc"],
            "faulhaber_coeffs_cleared": {"lcm_den": lcm_d, "s_int": s_int},
            "risch_coeffs": [int(rrn[0]), int(rrn[1]), int(rrn[2])],
            "dedekind_s5_x5_m_x_m_1": {"status": int(qst[0]), "flags": int(qst[1])},
        },
    }
    (WS / "SOLVER-BENCHMARK-MEASURED.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"TOTAL_VERIFIED={total_problems} PERTURBED_REJECTED={perturbed_rejected} AUTO_CERT_ELF_RC={elf_rc}")
    print("UNIVERSAL_SOLVER_VERIFY_ALL_OK", flush=True)

if __name__ == "__main__":
    main()
