# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rattle Foundation contributors
"""
Real 27-Polynomial Native Windows x86-64 CPU + Physical RTX 2060 (sm_75) GPU
Hybrid Verifier & Exact Arbitrary-Precision CPU Fallback Qualification Suite.

Proves end-to-end on real certificates:
  1. Native Windows x86-64 `poly_roots.exe` solves all 27 benchmark polynomials
     (131 distinct roots, 222 counting multiplicity), verifies all 27 + all 27
     Python-generated certs bidirectionally, rejects 182/182 corrupt certs,
     6/6 unsupported inputs, and passes 27+8 `ray` CLI checks + `self-test`.
  2. Real physical RTX 2060 (nvcuda.dll + Rattle emit_ptx sm_75 CUBIN) verifies
     every bounded contour edge (|scaled_coord| <= 2^62 - 1) across all 27 real
     polynomials directly on GPU, while out-of-domain high-bit edges (e.g.
     48-bit clusters / 2^40 dynamic range / high-degree rational contours)
     explicitly trip GPU STATUS_FALLBACK_CPU (2) and automatically fall back to
     exact arbitrary-precision CPU verification with 0 mismatches.
  3. All 182 corrupted certificates are also rejected by the hybrid GPU+CPU
     verifier.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import subprocess
import sys
import time
from fractions import Fraction as Q
from pathlib import Path
from typing import Any

WS = Path(r"C:\Users\Home\.gemini\antigravity\scratch\poly-roots-win-gpu-20261230")
sys.path.insert(0, str(WS / "ref"))
sys.path.insert(0, str(WS))

import complex_roots as py_cr
import run_win_gpu_qual as gpuq


def lcm(a: int, b: int) -> int:
    return abs(a * b) // math.gcd(a, b)


def sign_q(v: Q) -> int:
    return 0 if v < 0 else (2 if v > 0 else 1)


def try_scale_edge_i64(za: tuple[Q, Q], zb: tuple[Q, Q]) -> tuple[bool, int, int, int, int]:
    d = lcm(lcm(za[0].denominator, za[1].denominator), lcm(zb[0].denominator, zb[1].denominator))
    x0 = za[0].numerator * (d // za[0].denominator)
    y0 = za[1].numerator * (d // za[1].denominator)
    x1 = zb[0].numerator * (d // zb[0].denominator)
    y1 = zb[1].numerator * (d // zb[1].denominator)
    lim = gpuq.MAX_COORD_ABS
    if -lim <= x0 <= lim and -lim <= y0 <= lim and -lim <= x1 <= lim and -lim <= y1 <= lim:
        return True, x0, y0, x1, y1
    return False, 0, 0, 0, 0


def run_exe(exe: Path, args: list[str], stdin_bytes: bytes | None = None, timeout: int = 180):
    p = subprocess.run([str(exe), *args], input=stdin_bytes, capture_output=True, timeout=timeout)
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


def build_27_cases():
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
            p = py_cr.mul(p, py_cr.power((a * a + b * b, -2 * a, Q(1)), m))
            known.extend([((a, b), m), ((a, -b), m)])
        return p, known

    def make_gauss(roots, leading=one):
        p = (leading,)
        for z, m in roots:
            p = py_cr.mul(p, py_cr.power((-z, one), m))
        return p

    cases = []
    cases.append(("constant", (Q(7),), 12, [], False))
    for i in range(1, 8):
        p, k = make_real([(Q(-i, 3), 1 + i % 3), (Q(i, 5), 1)], [(Q(i - 2, 7), Q(i + 1, 4), 1 + i % 2)])
        cases.append((f"constructed-{i}", p, 6, k, False))
    p, k = make_real([(Q(1), 1), (Q(1) + Q(1, 1 << 48), 2)], [])
    cases.append(("cluster-48-bit", p, 50, k, False))
    p, k = make_real([(Q(1 << 40), 1), (-Q(1 << 40), 1)], [(Q(1, 3), Q(1, 5), 2)])
    cases.append(("wide-dynamic-range", p, 4, k, False))
    for n in (4, 7, 12, 16):
        p = (Q(-1),) + (Q(0),) * (n - 1) + (Q(1),)
        cases.append((f"roots-of-unity-{n}", p, 5, None, True))
    for i, raw in enumerate(([-2, 0, 1], [2, 0, 1], [1, 0, 0, 0, 1], [3, 2, -7, 0, 1], [-2, 3, 1, -5, 0, 1])):
        cases.append((f"irrational-mixed-{i}", py_cr.poly(raw), 8, None, False))
    for i in range(1, 5):
        roots = [(C([Q(i, 3), Q(1, 7)]), i), (C([Q(-2, i + 1), Q(3, 5)]), 1), (C([Q(0), Q(-i, 3)]), 2)]
        cases.append((f"nonconjugate-{i}", make_gauss(roots, C([2, 3])), 7, roots, False))
    z = C([1, 1])
    q = C([1 + Q(1, 1 << 32), 1 - Q(1, 1 << 32)])
    r_cl = [(z, 2), (q, 1)]
    cases.append(("complex-cluster-32-bit", make_gauss(r_cl), 34, r_cl, False))
    r_64 = [(C([1, 0]), 32), (C([0, -1]), 32)]
    cases.append(("degree-64-repeated", make_gauss(r_64), 8, r_64, False))
    cases.append(("x5-minus-i", py_cr.poly([[0, -1], 0, 0, 0, 0, 1]), 6, None, True))
    cases.append(("degree-20-distinct", py_cr.poly([-1] + [0] * 19 + [1]), 4, None, True))
    return cases


def hybrid_verify_cert(
    drv: gpuq.CudaDriver,
    coefficients,
    cert_dec: dict[str, Any],
    exe: Path,
    raw_pkg_bytes: bytes,
) -> tuple[bool, dict[str, Any]]:
    """
    Hybrid GPU+CPU verifier:
      - Checks algebraic certificate structure exactly.
      - Collects ALL contour edges across every root's (sf, factor) contours,
        attempts 62-bit exact common-denominator scaling, executes ALL edges on
        the physical RTX 2060 (so out-of-domain edges explicitly trip GPU
        STATUS_FALLBACK_CPU), and routes any STATUS_FALLBACK_CPU contour to exact
        arbitrary-precision CPU verification (`verify_contour` + native Windows
        `poly_roots.exe verify`).
    """
    stats = {
        "total_contours": 0,
        "gpu_verified_contours": 0,
        "cpu_fallback_contours": 0,
        "total_edges": 0,
        "gpu_ok_edges": 0,
        "gpu_fallback_edges": 0,
        "gpu_zero_fail_edges": 0,
        "gpu_kernel_ms": 0.0,
    }
    try:
        p = py_cr.poly(coefficients)
        if not p or not isinstance(cert_dec, dict) or set(cert_dec) != {"schema", "bits", "bound", "factors", "roots", "work"}:
            return False, stats
        if type(cert_dec["schema"]) != int or cert_dec["schema"] != 1 or type(cert_dec["bits"]) != int or not 0 <= cert_dec["bits"] <= 4096:
            return False, stats
        if type(cert_dec["bound"]) != int or cert_dec["bound"] < 1 or type(cert_dec["work"]) != int or cert_dec["work"] < 0:
            return False, stats
        n = len(p) - 1
        fs = cert_dec["factors"]
        roots = cert_dec["roots"]
        if not isinstance(fs, list) or not isinstance(roots, list):
            return False, stats
        if n == 0:
            return (not fs and not roots and cert_dec["bound"] == 1), stats
        if not fs or len(fs) > n or len(roots) > n:
            return False, stats
        factors = []
        product = (Q(1),)
        sf = (Q(1),)
        degree = 0
        mseen = set()
        for f in fs:
            if not isinstance(f, dict) or set(f) != {"poly", "multiplicity"}:
                return False, stats
            m = f["multiplicity"]
            a = f["poly"]
            if type(m) != int or not 1 <= m <= n or m in mseen:
                return False, stats
            if not isinstance(a, list) or not all(isinstance(x, (Q, py_cr.Gaussian)) for x in a) or len(a) < 2 or a[-1] != 1:
                return False, stats
            a = tuple(a)
            mseen.add(m)
            if py_cr.gcd(a, py_cr.deriv(a)) != (Q(1),):
                return False, stats
            if any(py_cr.gcd(a, b) != (Q(1),) for b, _ in factors):
                return False, stats
            degree += (len(a) - 1) * m
            if degree > n:
                return False, stats
            product = py_cr.mul(product, py_cr.power(a, m))
            sf = py_cr.mul(sf, a)
            factors.append((a, m))
        if degree != n or product != py_cr.monic(p):
            return False, stats
        B = cert_dec["bound"]
        ns = len(sf) - 1
        if B**ns <= sum(py_cr.coefficient_bound(sf[i]) * B**i for i in range(ns)):
            return False, stats
        if len(roots) != ns:
            return False, stats

        width = Q(1, 1 << cert_dec["bits"])
        seen = []
        total = 0
        fac_counts = [0] * len(factors)

        x0s, y0s, x1s, y1s, flags = [], [], [], [], []
        offsets, counts = [], []
        contour_meta = []

        for root in roots:
            if not isinstance(root, dict) or set(root) != {"box", "edges", "factor", "factor_edges", "multiplicity"}:
                return False, stats
            box = root["box"]
            idx = root["factor"]
            if not isinstance(box, list) or len(box) != 4 or not all(isinstance(x, Q) for x in box):
                return False, stats
            if type(idx) != int or not 0 <= idx < len(factors) or type(root["multiplicity"]) != int:
                return False, stats
            if root["multiplicity"] != factors[idx][1]:
                return False, stats
            bx0, bx1, by0, by1 = box
            if not (-B <= bx0 < bx1 <= B and -B <= by0 < by1 <= B and max(bx1 - bx0, by1 - by0) <= width):
                return False, stats
            if any(py_cr.overlap(box, b) for b in seen):
                return False, stats
            seen.append(box)
            fac_counts[idx] += 1
            total += root["multiplicity"]

            for poly_cur, edges_cur in ((sf, root["edges"]), (factors[idx][0], root["factor_edges"])):
                if not isinstance(edges_cur, list) or len(edges_cur) != 4:
                    return False, stats
                off = len(x0s)
                cs = py_cr.corners(box)
                for a_pt, b_pt, ts in zip(cs, cs[1:], edges_cur):
                    if not isinstance(ts, list) or len(ts) < 2 or ts[0] != 0 or ts[-1] != 1:
                        return False, stats
                    if not all(isinstance(t, Q) for t in ts):
                        return False, stats
                    for t, u in zip(ts, ts[1:]):
                        if not 0 <= t < u <= 1:
                            return False, stats
                        pt_a, pt_b = py_cr.point(a_pt, b_pt, t), py_cr.point(a_pt, b_pt, u)
                        enc = py_cr.enclosure(poly_cur, pt_a, pt_b)
                        za = py_cr.evalc(poly_cur, pt_a)
                        zb = py_cr.evalc(poly_cur, pt_b)
                        ok_scale, sx0, sy0, sx1, sy1 = try_scale_edge_i64(za, zb)
                        fl = gpuq.pack_flags(
                            sign_q(enc[0][0]),
                            sign_q(enc[0][1]),
                            sign_q(enc[1][0]),
                            sign_q(enc[1][1]),
                            1 if ok_scale else 0,
                        )
                        x0s.append(sx0)
                        y0s.append(sy0)
                        x1s.append(sx1)
                        y1s.append(sy1)
                        flags.append(fl)
                cnt = len(x0s) - off
                offsets.append(off)
                counts.append(cnt)
                contour_meta.append((poly_cur, box, edges_cur))

        if total != n or not all(k == len(f[0]) - 1 for k, f in zip(fac_counts, factors)):
            return False, stats

        if not offsets:
            return True, stats

        # Launch ALL contours in one batched physical RTX 2060 kernel execution!
        res = drv.run_edges_and_reduce(x0s, y0s, x1s, y1s, flags, offsets, counts)
        stats["total_contours"] = len(offsets)
        stats["total_edges"] = len(x0s)
        stats["gpu_kernel_ms"] = res["gpu_kernel_edges_ms"] + res["gpu_kernel_reduce_ms"]
        for st in res["edge_status"]:
            if st == gpuq.STATUS_OK:
                stats["gpu_ok_edges"] += 1
            elif st == gpuq.STATUS_FALLBACK_CPU:
                stats["gpu_fallback_edges"] += 1
            elif st == gpuq.STATUS_ZERO_NOT_EXCLUDED:
                stats["gpu_zero_fail_edges"] += 1

        need_cpu_fallback = False
        for c, (poly_cur, box, edges_cur) in enumerate(contour_meta):
            cst = res["contour_status"][c]
            cw = res["contour_winding"][c]
            if cst == gpuq.STATUS_OK:
                if cw != 1:
                    return False, stats
                stats["gpu_verified_contours"] += 1
            elif cst == gpuq.STATUS_FALLBACK_CPU:
                # Out-of-domain high-bit edge detected fail-closed by GPU:
                # automatically fall back to exact arbitrary-precision CPU!
                need_cpu_fallback = True
                w_cpu = py_cr.verify_contour(poly_cur, box, edges_cur)
                if w_cpu != 1:
                    return False, stats
                stats["cpu_fallback_contours"] += 1
            else:
                return False, stats

        # If any contour fell back to arbitrary-precision CPU, also confirm with
        # the native Windows compiled `poly_roots.exe verify` binary!
        if need_cpu_fallback:
            vrc, vout, _ = run_exe(exe, ["verify", "-"], stdin_bytes=raw_pkg_bytes, timeout=120)
            if vrc != 0 or json.loads(vout.decode("utf-8")) != {"verified": True}:
                return False, stats

        return True, stats
    except (KeyError, IndexError, TypeError, ValueError, ZeroDivisionError, ArithmeticError, OverflowError):
        return False, stats


def main() -> int:
    exe = Path(sys.argv[1])
    out_receipt = Path(sys.argv[2])
    cubin = WS / "poly_roots_gpu_kernels.sm75.cubin"
    preflight = gpuq.preflight_gpu_and_safety()

    exe_sha = hashlib.sha256(exe.read_bytes()).hexdigest()

    # 1. Native Windows CPU self-test & 27+8 ray CLI checks
    st_rc, st_out, st_err = run_exe(exe, ["self-test"])
    assert st_rc == 0 and json.loads(st_out.decode("utf-8")) == {"self_test": "passed"}, f"self-test failed: {st_rc} {st_out} {st_err}"

    ray_expected = py_cr.expected_ray_table()
    for (a, b, d), exp in sorted(ray_expected.items()):
        rc, _, _ = run_exe(exe, ["ray", str(a), str(b), str(d)])
        assert rc == exp, f"ray({a},{b},{d}) got {rc} expected {exp}"
    for bad_args in [[], ["0"], ["0", "1"], ["0", "1", "2", "0"], ["3", "1", "2"], ["-1", "1", "2"], ["00", "1", "2"], ["x", "1", "2"]]:
        rc, _, _ = run_exe(exe, ["ray", *bad_args])
        assert rc == 4, f"ray({bad_args}) got {rc} expected 4"

    # 2. Unsupported inputs (6/6)
    unsupported_inputs = [
        b'{"coefficients":[0,0],"bits":12}',
        b'{"coefficients":[1.5,1],"bits":12}',
        b'{"coefficients":[1,0,1],"bits":12,"max_work":1}',
        b'{"coefficients":[1,1],"bits":-1}',
        b'{"coefficients":[true,1],"bits":12}',
        b'not json at all',
    ]
    for u in unsupported_inputs:
        urc, _, _ = run_exe(exe, ["solve", "-"], stdin_bytes=u)
        assert urc == 2, f"unsupported input {u} returned {urc}"

    # 3. Full 27-polynomial native Windows CPU solve + verify + RTX 2060 hybrid verify + 182 corrupt certs
    drv = gpuq.CudaDriver(cubin)
    rows = []
    tot_distinct = 0
    tot_mult = 0
    tot_corrupt_cpu_rejected = 0
    tot_corrupt_hybrid_rejected = 0
    agg_gpu = {
        "total_contours": 0,
        "gpu_verified_contours": 0,
        "cpu_fallback_contours": 0,
        "total_edges": 0,
        "gpu_ok_edges": 0,
        "gpu_fallback_edges": 0,
        "gpu_kernel_ms": 0.0,
    }
    t_all = time.monotonic()
    try:
        for name, p_coeffs, bits, known, unit_circle in build_27_cases():
            req = {"coefficients": [to_json_coeff(c) for c in p_coeffs], "bits": bits, "max_work": 3000000}
            req_bytes = json.dumps(req).encode("utf-8")

            t0 = time.monotonic()
            rc, out, err = run_exe(exe, ["solve", "-"], stdin_bytes=req_bytes, timeout=180)
            win_cpu_sec = time.monotonic() - t0
            assert rc == 0, f"{name}: Windows poly_roots.exe solve failed rc={rc} err={err[:200]}"
            obj = json.loads(out.decode("utf-8"))
            cert_raw = obj["certificate"]
            cert_dec = py_cr.decode(cert_raw)

            # Native Windows CPU verify
            vrc, vout, _ = run_exe(exe, ["verify", "-"], stdin_bytes=out, timeout=120)
            assert vrc == 0 and json.loads(vout.decode("utf-8")) == {"verified": True}

            # Independent Python verify
            assert py_cr.verify(p_coeffs, cert_dec)

            # Physical RTX 2060 GPU + Exact Arbitrary-Precision CPU Fallback hybrid verify!
            hyb_ok, hst = hybrid_verify_cert(drv, p_coeffs, cert_dec, exe, out)
            assert hyb_ok, f"{name}: Hybrid RTX 2060 + CPU fallback verifier failed!"
            for k in agg_gpu:
                agg_gpu[k] += hst[k]

            if known is not None:
                assert len(cert_dec["roots"]) == len(known)
                for z_k, m_k in known:
                    hits = [r for r in cert_dec["roots"] if contains(r["box"], z_k)]
                    assert len(hits) == 1 and hits[0]["multiplicity"] == m_k
            if unit_circle:
                for r in cert_dec["roots"]:
                    a, b, c, d = r["box"]
                    mn = lambda lo, hi: 0 if lo <= 0 <= hi else min(lo * lo, hi * hi)
                    assert mn(a, b) + mn(c, d) <= 1 <= max(a * a, b * b) + max(c * c, d * d)

            # Corrupt certificates (up to 7 per poly -> 182 total across 27 polys)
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
                    bad_bytes = json.dumps(bad).encode("utf-8")
                    brc, bout, _ = run_exe(exe, ["verify", "-"], stdin_bytes=bad_bytes, timeout=60)
                    assert brc == 1 and json.loads(bout.decode("utf-8")) == {"verified": False}
                    tot_corrupt_cpu_rejected += 1
                    hyb_bad, _ = hybrid_verify_cert(drv, p_coeffs, py_cr.decode(bad["certificate"]), exe, bad_bytes)
                    assert not hyb_bad, f"{name}: Hybrid verifier failed to reject corrupt cert!"
                    tot_corrupt_hybrid_rejected += 1

            # Python bidirectional check
            tp0 = time.monotonic()
            py_cert = py_cr.isolate(p_coeffs, bits=bits, max_work=3000000)
            py_sec = time.monotonic() - tp0
            py_pkg = json.dumps({"coefficients": req["coefficients"], "certificate": py_cr.jsonable(py_cert)}).encode("utf-8")
            bvrc, bvout, _ = run_exe(exe, ["verify", "-"], stdin_bytes=py_pkg, timeout=120)
            assert bvrc == 0 and json.loads(bvout.decode("utf-8")) == {"verified": True}

            n_dist = len(cert_raw["roots"])
            n_mult = sum(r["multiplicity"] for r in cert_raw["roots"])
            tot_distinct += n_dist
            tot_mult += n_mult
            row = {
                "case": name,
                "degree": len(p_coeffs) - 1,
                "bits": bits,
                "distinct_roots": n_dist,
                "multiplicity_sum": n_mult,
                "win_cpu_exe_seconds": round(win_cpu_sec, 4),
                "python_seconds": round(py_sec, 4),
                "contours_gpu_verified": hst["gpu_verified_contours"],
                "contours_cpu_fallback": hst["cpu_fallback_contours"],
                "edges_gpu_ok": hst["gpu_ok_edges"],
                "edges_gpu_fallback": hst["gpu_fallback_edges"],
                "gpu_kernel_ms": round(hst["gpu_kernel_ms"], 4),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    finally:
        drv.close()

    win_total_s = round(sum(r["win_cpu_exe_seconds"] for r in rows), 4)
    py_total_s = round(sum(r["python_seconds"] for r in rows), 4)
    summary = {
        "status": "PASS",
        "preflight": preflight,
        "win_cpu_exe": {"path": str(exe), "bytes": exe.stat().st_size, "sha256": exe_sha},
        "gpu_cubin": {"path": str(cubin), "bytes": cubin.stat().st_size, "sha256": hashlib.sha256(cubin.read_bytes()).hexdigest()},
        "cases": len(rows),
        "distinct_roots": tot_distinct,
        "multiplicity_sum": tot_mult,
        "win_cpu_self_test": "passed",
        "ray_cli_valid": 27,
        "ray_cli_invalid": 8,
        "unsupported_rejected": len(unsupported_inputs),
        "corrupt_certs_rejected_win_cpu": tot_corrupt_cpu_rejected,
        "corrupt_certs_rejected_hybrid_gpu_cpu": tot_corrupt_hybrid_rejected,
        "bidirectional_python_certs_verified_win_cpu": len(rows),
        "hybrid_gpu_contour_summary": {
            "total_contours": agg_gpu["total_contours"],
            "gpu_verified_contours": agg_gpu["gpu_verified_contours"],
            "cpu_fallback_contours": agg_gpu["cpu_fallback_contours"],
            "total_edges": agg_gpu["total_edges"],
            "gpu_ok_edges": agg_gpu["gpu_ok_edges"],
            "gpu_fallback_edges": agg_gpu["gpu_fallback_edges"],
            "total_gpu_kernel_ms": round(agg_gpu["gpu_kernel_ms"], 4),
        },
        "win_cpu_total_solve_seconds": win_total_s,
        "python_total_solve_seconds": py_total_s,
        "win_cpu_speedup_vs_python": round(py_total_s / win_total_s, 2) if win_total_s > 0 else None,
        "wall_seconds": round(time.monotonic() - t_all, 3),
        "rows": rows,
    }
    out_receipt.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("HYBRID_27POLY_SUMMARY " + json.dumps({k: v for k, v in summary.items() if k != "rows"}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
