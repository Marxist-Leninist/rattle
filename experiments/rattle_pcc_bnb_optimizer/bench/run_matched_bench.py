#!/usr/bin/env python3
"""Reproducible single-core head-to-head benchmark: Rattle pcc_bnb_proved.so vs HiGHS (scipy.optimize.milp)."""
import ctypes, json, os, pathlib, re, statistics, time
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
SO_PATH = pathlib.Path(os.environ.get("PCC_BNB_SO", str(ROOT / "pcc_bnb_proved.so")))
lib = ctypes.CDLL(str(SO_PATH))
U64P = ctypes.POINTER(ctypes.c_uint64)

ilp2_solve = lib.rattle_pcc_ilp2_solve
ilp2_solve.argtypes = [U64P, U64P, U64P, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, U64P, U64P, U64P, U64P]
ilp2_solve.restype = ctypes.c_int64

ilp2_verify = lib.rattle_pcc_ilp2_verify
ilp2_verify.argtypes = [U64P, U64P, U64P, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, U64P, ctypes.c_uint64, U64P, ctypes.c_uint64, U64P]
ilp2_verify.restype = ctypes.c_int64

cut_solve = lib.rattle_pcc_cut_solve
cut_solve.argtypes = [U64P, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, U64P, U64P, U64P, U64P]
cut_solve.restype = ctypes.c_int64

cut_verify = lib.rattle_pcc_cut_verify
cut_verify.argtypes = [U64P, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, U64P, ctypes.c_uint64, U64P, ctypes.c_uint64, U64P]
cut_verify.restype = ctypes.c_int64

def ptr(a): return a.ctypes.data_as(U64P)

def parse_binary_lp(text):
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    sec, obj_txt, cons_txt = None, [], []
    for ln in lines:
        low = ln.lower()
        if low.startswith("maximize"): sec = "obj"; continue
        elif low.startswith("subject to"): sec = "st"; continue
        elif low.startswith("bounds") or low.startswith("binary") or low.startswith("binaries") or low == "end": sec = "end"; continue
        if sec == "obj": obj_txt.append(ln)
        elif sec == "st": cons_txt.append(ln)
    def parse_lin(s):
        d = {}
        for m in re.finditer(r"([+-]?\s*\d+)\s*\*?\s*x(\d+)", s):
            d[int(m.group(2))] = d.get(int(m.group(2)), 0) + int(m.group(1).replace(" ", ""))
        return d
    obj_d = parse_lin(" ".join(obj_txt))
    c_parts = re.split(r"\b[A-Za-z_]\w*\s*:", " ".join(cons_txt))
    rows, rhs = [], []
    for part in c_parts:
        if "<=" in part:
            lhs_s, rhs_s = part.split("<=", 1)
            rows.append(parse_lin(lhs_s))
            rhs.append(int(re.search(r"\d+", rhs_s).group(0)))
    ks = sorted(obj_d.keys())
    return len(ks), [obj_d.get(k, 0) for k in ks], [[r.get(k, 0) for k in ks] for r in rows], rhs

def scipy_ilp2(n, c, A, b):
    return (-np.array(c, dtype=float), Bounds(np.zeros(n), np.ones(n)), LinearConstraint(np.array(A, dtype=float), -np.inf, np.array(b, dtype=float)), np.ones(n))

def scipy_cut(n, edges, target_ones, fix_v0=True):
    c = [0.0] * n
    A, b = [], []
    bounds = [[0.0, 1.0] for _ in range(n)]
    if fix_v0: bounds[0] = [0.0, 0.0]
    A.append([1.0] * n); b.append(float(target_ones))
    A.append([-1.0] * n); b.append(float(-target_ones))
    q_terms = []
    for u, v, w in edges:
        c[u] += w; c[v] += w; q_terms.append((u, v, -2.0 * w))
    for u, v, q in q_terms:
        k = len(c); c.append(q); bounds.append([0.0, 1.0])
        for r in A: r.append(0.0)
        z = [0.0] * len(c); z[k] = 1.0; z[u] = -1.0; A.append(z); b.append(0.0)
        z = [0.0] * len(c); z[k] = 1.0; z[v] = -1.0; A.append(z); b.append(0.0)
        z = [0.0] * len(c); z[k] = -1.0; z[u] = 1.0; z[v] = 1.0; A.append(z); b.append(1.0)
    return (-np.array(c, dtype=float), Bounds(*np.array(bounds).T), LinearConstraint(np.array(A, dtype=float), -np.inf, np.array(b, dtype=float)), np.ones(len(c)))

def summarize(vals):
    s = sorted(vals)
    q1, q3 = float(np.percentile(s, 25)), float(np.percentile(s, 75))
    return {"median_ms": round(statistics.median(s), 4), "iqr_ms": round(q3 - q1, 4), "min_ms": round(s[0], 4), "max_ms": round(s[-1], 4)}

def main():
    n1, c1_l, A1_l, b1_l = parse_binary_lp((ROOT / "fixtures/orion_public_36bin.lp").read_text())
    edges20 = [tuple(e) for e in json.loads((ROOT / "fixtures/orion_20cut_edges.json").read_text())["edges"]]
    work = np.zeros(1024, dtype=np.uint64)
    warmup, reps = 2, 15
    for name, kind in [("orion_36bin", "ilp2"), ("orion_20cut", "cut")]:
        t_rs, t_rv, t_re, t_hi = [], [], [], []
        if kind == "ilp2":
            cb = np.zeros(64, dtype=np.uint64); cb[:n1] = c1_l
            a1b = np.zeros(64, dtype=np.uint64); a1b[:n1] = A1_l[0]
            a2b = np.zeros(64, dtype=np.uint64); a2b[:n1] = A1_l[1]
            ox, oc, om = np.zeros(64, dtype=np.uint64), np.zeros(16384, dtype=np.uint64), np.zeros(8, dtype=np.uint64)
            sp = scipy_ilp2(n1, c1_l, A1_l, b1_l)
            for rep in range(warmup + reps):
                for w in (["r", "h"] if rep % 2 == 0 else ["h", "r"]):
                    if w == "r":
                        t0 = time.perf_counter()
                        assert ilp2_solve(ptr(cb), ptr(a1b), ptr(a2b), n1, b1_l[0], b1_l[1], ptr(ox), ptr(oc), ptr(om), ptr(work)) == 0
                        t1 = time.perf_counter()
                        assert ilp2_verify(ptr(cb), ptr(a1b), ptr(a2b), n1, b1_l[0], b1_l[1], ptr(ox), int(om[0]), ptr(oc), int(om[1]), ptr(work)) == 0
                        t2 = time.perf_counter()
                        if rep >= warmup:
                            t_rs.append((t1 - t0) * 1e3); t_rv.append((t2 - t1) * 1e3); t_re.append((t2 - t0) * 1e3)
                    else:
                        cc, bnds, cons, integ = sp
                        t0 = time.perf_counter()
                        res = milp(cc, integrality=integ, bounds=bnds, constraints=cons, options={"time_limit": 10.0, "mip_rel_gap": 0.0})
                        t1 = time.perf_counter()
                        assert res.status == 0 and int(round(-res.fun)) == 810
                        if rep >= warmup: t_hi.append((t1 - t0) * 1e3)
        else:
            wm = np.zeros(4096, dtype=np.uint64)
            for u, v, w in edges20: wm[u * 64 + v] = w; wm[v * 64 + u] = w
            ox, oc, om = np.zeros(64, dtype=np.uint64), np.zeros(16384, dtype=np.uint64), np.zeros(8, dtype=np.uint64)
            sp = scipy_cut(20, edges20, 10, True)
            for rep in range(warmup + reps):
                for w in (["r", "h"] if rep % 2 == 0 else ["h", "r"]):
                    if w == "r":
                        t0 = time.perf_counter()
                        assert cut_solve(ptr(wm), 20, 10, 1, ptr(ox), ptr(oc), ptr(om), ptr(work)) == 0
                        t1 = time.perf_counter()
                        assert cut_verify(ptr(wm), 20, 10, 1, ptr(ox), int(om[0]), ptr(oc), int(om[1]), ptr(work)) == 0
                        t2 = time.perf_counter()
                        if rep >= warmup:
                            t_rs.append((t1 - t0) * 1e3); t_rv.append((t2 - t1) * 1e3); t_re.append((t2 - t0) * 1e3)
                    else:
                        cc, bnds, cons, integ = sp
                        t0 = time.perf_counter()
                        res = milp(cc, integrality=integ, bounds=bnds, constraints=cons, options={"time_limit": 20.0, "mip_rel_gap": 0.0})
                        t1 = time.perf_counter()
                        assert res.status == 0 and int(round(-res.fun)) == 627
                        if rep >= warmup: t_hi.append((t1 - t0) * 1e3)
        print(name, "rattle_e2e:", summarize(t_re), "highs:", summarize(t_hi))

if __name__ == "__main__":
    main()
