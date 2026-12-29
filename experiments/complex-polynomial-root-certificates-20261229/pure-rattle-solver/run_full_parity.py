#!/usr/bin/env python3
import copy, json, subprocess, sys, time, hashlib, pathlib
from fractions import Fraction as Q

sys.path.insert(0, "/mnt/geth-vol1/agy-rattle-poly-solver-20261229/ref")
import complex_roots as py_cr

try:
    import sympy as sp
    HAS_SYMPY = True
except Exception:
    HAS_SYMPY = False

ELF = sys.argv[1]
elf_sha = hashlib.sha256(pathlib.Path(ELF).read_bytes()).hexdigest()

def run_elf(args, stdin_bytes=None, timeout=120):
    p = subprocess.run([ELF, *args], input=stdin_bytes, capture_output=True, timeout=timeout)
    return p.returncode, p.stdout, p.stderr

def to_json_coeff(c):
    if isinstance(c, py_cr.Gaussian):
        if c.im == 0:
            return str(c.re)
        return {"re": str(c.re), "im": str(c.im)}
    return str(c)

def contains(box, z):
    zr, zi = (z.re, z.im) if isinstance(z, py_cr.Gaussian) else z
    return box[0] < zr < box[1] and box[2] < zi < box[3]

# 1. Exhaustive 27 valid + 8 malformed `ray` CLI checks
ray_expected = py_cr.expected_ray_table()
for (a, b, d), exp in sorted(ray_expected.items()):
    rc, _, _ = run_elf(["ray", str(a), str(b), str(d)])
    assert rc == exp, f"ray({a},{b},{d}) got {rc} expected {exp}"
for bad_args in [[], ["0"], ["0", "1"], ["0", "1", "2", "0"], ["3", "1", "2"], ["-1", "1", "2"], ["00", "1", "2"], ["x", "1", "2"]]:
    rc, _, _ = run_elf(["ray", *bad_args])
    assert rc == 4, f"ray({bad_args}) got {rc} expected 4"
print("RAY_CLI_OK 27/27 valid + 8/8 invalid", flush=True)

# 2. All 27 polynomial test cases (19 rational + 8 Gaussian)
C = py_cr.gaussian
one = C(1)

def make_real(linear, conj):
    p = (Q(1),)
    known = []
    for a, m in linear:
        a = Q(a)
        p = py_cr.mul(p, py_cr.power((-a, Q(1)), m))
        known.append(((a, Q(0)), m))
    for a, b, m in conj:
        a, b = Q(a), Q(b)
        p = py_cr.mul(p, py_cr.power((a*a + b*b, -2*a, Q(1)), m))
        known.extend([((a, b), m), ((a, -b), m)])
    return p, known

def make_gauss(roots, leading=one):
    p = (leading,)
    for z, m in roots:
        p = py_cr.mul(p, py_cr.power((-z, one), m))
    return p

cases = []
cases.append(("constant", (Q(7),), 12, [], False, False, True))
for i in range(1, 8):
    p, k = make_real([(Q(-i, 3), 1 + i % 3), (Q(i, 5), 1)], [(Q(i - 2, 7), Q(i + 1, 4), 1 + i % 2)])
    cases.append((f"constructed-{i}", p, 6, k, False, True, True))
p, k = make_real([(Q(1), 1), (Q(1) + Q(1, 1 << 48), 2)], [])
cases.append(("cluster-48-bit", p, 50, k, False, True, True))
p, k = make_real([(Q(1 << 40), 1), (-Q(1 << 40), 1)], [(Q(1, 3), Q(1, 5), 2)])
cases.append(("wide-dynamic-range", p, 4, k, False, True, True))
for n in (4, 7, 12, 16):
    p = (Q(-1),) + (Q(0),) * (n - 1) + (Q(1),)
    cases.append((f"roots-of-unity-{n}", p, 5, None, True, n <= 12, True))
for i, raw in enumerate(([-2, 0, 1], [2, 0, 1], [1, 0, 0, 0, 1], [3, 2, -7, 0, 1], [-2, 3, 1, -5, 0, 1])):
    cases.append((f"irrational-mixed-{i}", py_cr.poly(raw), 8, None, False, True, True))

# Gaussian cases
for i in range(1, 5):
    roots = [(C([Q(i, 3), Q(1, 7)]), i), (C([Q(-2, i + 1), Q(3, 5)]), 1), (C([Q(0), Q(-i, 3)]), 2)]
    cases.append((f"nonconjugate-{i}", make_gauss(roots, C([2, 3])), 7, roots, False, False, False))
z = C([1, 1])
q = C([1 + Q(1, 1 << 32), 1 - Q(1, 1 << 32)])
r_cl = [(z, 2), (q, 1)]
cases.append(("complex-cluster-32-bit", make_gauss(r_cl), 34, r_cl, False, False, False))
r_64 = [(C([1, 0]), 32), (C([0, -1]), 32)]
cases.append(("degree-64-repeated", make_gauss(r_64), 8, r_64, False, False, False))
cases.append(("x5-minus-i", py_cr.poly([[0, -1], 0, 0, 0, 0, 1]), 6, None, True, False, False))
cases.append(("degree-20-distinct", py_cr.poly([-1] + [0] * 19 + [1]), 4, None, True, False, False))

rows = []
total_distinct = 0
total_mult = 0
mutants_rejected = 0
sympy_boxes = 0
py_cross_verified = 0
t_all = time.monotonic()

for name, p_coeffs, bits, known, unit_circle, use_sympy, is_rat in cases:
    req = {"coefficients": [to_json_coeff(c) for c in p_coeffs], "bits": bits, "max_work": 3000000}
    req_bytes = json.dumps(req).encode("utf-8")

    # Run Pure-Rattle proved ELF solve
    t0 = time.monotonic()
    rc, out, err = run_elf(["solve", "-"], stdin_bytes=req_bytes, timeout=180)
    rattle_sec = time.monotonic() - t0
    assert rc == 0, f"{name}: ELF solve failed rc={rc} out={out[:300]} err={err[:300]}"
    obj = json.loads(out.decode("utf-8"))
    cert_raw = obj["certificate"]

    # Run Pure-Rattle proved ELF independent verify
    vrc, vout, verr = run_elf(["verify", "-"], stdin_bytes=out, timeout=120)
    assert vrc == 0 and json.loads(vout.decode("utf-8")) == {"verified": True}, f"{name}: ELF verify failed: {vrc} {vout}"

    # Cross-verify Pure-Rattle certificate with independent Python verifier!
    cert_dec = py_cr.decode(cert_raw)
    assert py_cr.verify(p_coeffs, cert_dec), f"{name}: Python independent verifier rejected Pure-Rattle certificate!"
    py_cross_verified += 1

    # Check known roots if supplied
    if known is not None:
        assert len(cert_dec["roots"]) == len(known), f"{name}: root count mismatch"
        for z_k, m_k in known:
            hits = [r for r in cert_dec["roots"] if contains(r["box"], z_k)]
            assert len(hits) == 1 and hits[0]["multiplicity"] == m_k, f"{name}: known root {z_k} mult {m_k} missed"

    # Check unit circle containment if applicable
    if unit_circle:
        for r in cert_dec["roots"]:
            a, b, c, d = r["box"]
            mn = lambda lo, hi: 0 if lo <= 0 <= hi else min(lo*lo, hi*hi)
            assert mn(a, b) + mn(c, d) <= 1 <= max(a*a, b*b) + max(c*c, d*d), f"{name}: unit circle check failed"

    # Independent SymPy check on rational cases
    if use_sympy and HAS_SYMPY:
        x = sp.Symbol("x")
        sq = lambda qv: sp.Rational(qv.numerator, qv.denominator)
        P = sp.Poly(sum(sq(a) * x**i for i, a in enumerate(p_coeffs)), x, domain=sp.QQ)
        S = P.sqf_part()
        for r in cert_dec["roots"]:
            a, b, c, d = r["box"]
            lo = sq(a) + sp.I * sq(c)
            hi = sq(b) + sp.I * sq(d)
            assert int(S.count_roots(lo, hi)) == 1, f"{name}: SymPy sqf count_roots != 1"
            mm = sum(int(f.count_roots(lo, hi)) * int(k) for f, k in P.sqf_list()[1])
            assert mm == r["multiplicity"], f"{name}: SymPy mult mismatch"
            sympy_boxes += 1

    # Corrupt certificate mutant rejection by Pure-Rattle proved ELF verify!
    if cert_raw["roots"]:
        corrupts = []
        m1 = copy.deepcopy(obj); m1["certificate"]["roots"].pop(); corrupts.append(m1)
        m2 = copy.deepcopy(obj); m2["certificate"]["roots"][0]["multiplicity"] += 1; corrupts.append(m2)
        m3 = copy.deepcopy(obj); m3["certificate"]["roots"][0]["edges"][0][0] = "1/9"; corrupts.append(m3)
        m4 = copy.deepcopy(obj); m4["certificate"]["roots"][0]["factor_edges"][0][-1] = "7/8"; corrupts.append(m4)
        m5 = copy.deepcopy(obj); m5["certificate"]["roots"][0]["box"][1] = m5["certificate"]["roots"][0]["box"][0]; corrupts.append(m5)
        m6 = copy.deepcopy(obj); m6["certificate"]["factors"][0]["multiplicity"] += 1; corrupts.append(m6)
        if len(cert_raw["roots"]) > 1:
            m7 = copy.deepcopy(obj); m7["certificate"]["roots"][1] = copy.deepcopy(m7["certificate"]["roots"][0]); corrupts.append(m7)
        for bad in corrupts:
            brc, bout, _ = run_elf(["verify", "-"], stdin_bytes=json.dumps(bad).encode("utf-8"), timeout=60)
            assert brc == 1 and json.loads(bout.decode("utf-8")) == {"verified": False}, f"{name}: ELF failed to reject corrupt cert!"
            mutants_rejected += 1

    # Time Python solver for honest wall-clock comparison
    tp0 = time.monotonic()
    py_cert = py_cr.isolate(p_coeffs, bits=bits, max_work=3000000)
    py_sec = time.monotonic() - tp0
    # Bidirectional: Pure-Rattle ELF verifies Python's generated certificate!
    py_pkg = json.dumps({"coefficients": req["coefficients"], "certificate": py_cr.jsonable(py_cert)}).encode("utf-8")
    bvrc, bvout, _ = run_elf(["verify", "-"], stdin_bytes=py_pkg, timeout=120)
    assert bvrc == 0 and json.loads(bvout.decode("utf-8")) == {"verified": True}, f"{name}: ELF failed to verify Python cert!"

    n_dist = len(cert_raw["roots"])
    n_mult = sum(r["multiplicity"] for r in cert_raw["roots"])
    total_distinct += n_dist
    total_mult += n_mult
    row = {
        "case": name,
        "degree": len(p_coeffs) - 1,
        "bits": bits,
        "distinct_roots": n_dist,
        "multiplicity_sum": n_mult,
        "work": cert_raw["work"],
        "rattle_seconds": round(rattle_sec, 4),
        "python_seconds": round(py_sec, 4),
    }
    rows.append(row)
    print(json.dumps(row), flush=True)

# 3. Explicit unsupported controls
unsupported_inputs = [
    b'{"coefficients":[0,0],"bits":12}',
    b'{"coefficients":[1.5,1],"bits":12}',
    b'{"coefficients":[1,0,1],"bits":12,"max_work":1}',
    b'{"coefficients":[1,1],"bits":-1}',
    b'{"coefficients":[true,1],"bits":12}',
    b'not json at all',
]
for u in unsupported_inputs:
    urc, uout, _ = run_elf(["solve", "-"], stdin_bytes=u)
    assert urc == 2, f"expected unsupported rc=2 for {u}, got {urc} {uout}"
print(f"UNSUPPORTED_CONTROLS_OK {len(unsupported_inputs)}/{len(unsupported_inputs)}", flush=True)

rattle_total_s = round(sum(r["rattle_seconds"] for r in rows), 4)
python_total_s = round(sum(r["python_seconds"] for r in rows), 4)
summary = {
    "elf_sha256": elf_sha,
    "cases": len(rows),
    "distinct_roots": total_distinct,
    "multiplicity_sum": total_mult,
    "python_cross_verified": py_cross_verified,
    "bidirectional_python_certs_verified_by_rattle": len(rows),
    "independent_sympy_rectangles": sympy_boxes,
    "sympy_available": HAS_SYMPY,
    "corrupt_certificates_rejected_by_rattle": mutants_rejected,
    "explicit_unsupported_controls_rejected": len(unsupported_inputs),
    "ray_cli_valid_cases": 27,
    "ray_cli_invalid_cases": 8,
    "rattle_total_solve_seconds": rattle_total_s,
    "python_total_solve_seconds": python_total_s,
    "speedup_vs_python": round(python_total_s / rattle_total_s, 2) if rattle_total_s > 0 else None,
    "wall_seconds": round(time.monotonic() - t_all, 3),
    "rows": rows,
}
out_path = "/mnt/geth-vol1/agy-rattle-poly-solver-20261229/pure-rattle-parity-receipt.json"
pathlib.Path(out_path).write_text(json.dumps(summary, indent=2) + "\n")
print("SUMMARY " + json.dumps({k: v for k, v in summary.items() if k != "rows"}), flush=True)
