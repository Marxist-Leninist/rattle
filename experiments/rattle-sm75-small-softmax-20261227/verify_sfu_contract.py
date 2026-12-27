#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exact softmax SFU error checks. Does not invoke a CUDA driver or assume a GPU proof.

Run with Python 3 and z3-solver. With --probe, NumPy is required to replay the
corrected probe's reporting code on CPU. The raw silicon responses are not replayed.
"""
import argparse
import ast
from fractions import Fraction as Q
import hashlib
import json
from pathlib import Path
import struct

import z3

M = 1 << 23
D = 2 * M * M
PATCHED_SHA = "d031207f12215248905ec9bfc295d73280b59a0cf6ef82b84ac2c5a922fe2dd5"


def require(test, message):
    if not test:
        raise ValueError(message)


def check(name, assumptions, violation, expect=z3.unsat):
    solver = z3.Solver()
    solver.set(timeout=10000)
    solver.add(*assumptions)
    require(solver.check() == z3.sat, name + ": inconsistent premises")
    solver.add(violation)
    got = solver.check()
    require(got == expect, f"{name}: expected {expect}, got {got}")
    return str(got)


def check_ulp_contract(d, min_exp, budget):
    """ULPs here count positive binary32 encoding steps from RN(real).

    m is the 24-bit significand of RN(real) with biased exponent e. Express
    the ideal real t, RN(t) and the candidate in units u=2**(e-150).
    RN(t)=m*u implies t/u lies in [m-1/2,m+1/2]. At a normal power of
    two this deliberately overapproximates the lower half-cell.
    """
    e, m, j = z3.Ints("biased_exp significand offset")
    t = z3.Real("target_scaled")
    k = m + j
    # The common-unit candidate is k inside the binade. Crossing up doubles
    # spacing, crossing down halves it except at the normal/subnormal seam.
    r = z3.If(k >= 2*M, 2*(k-M),
              z3.If(z3.And(k < M, e > 1), z3.ToReal(k + M)/2, z3.ToReal(k)))
    assumptions = [e >= min_exp, e <= 127, m >= M, m < 2*M, j >= -d, j <= d,
                   2*t >= 2*m-1, 2*t <= 2*m+1,
                   z3.Implies(e == min_exp, t >= M),
                   z3.Implies(e == 127, t <= M)]
    violation = z3.Or(r <= 0, z3.Abs(r-t)*budget.denominator > t*budget.numerator)
    return check("ULP envelope", assumptions, violation)


def verify_ftz():
    # Base-2 inputs y < -126 have exact 0 <= 2**y < 2**-126.
    # This is a premise about the weight, not a Z3 implementation of exp2.
    n, kept, lost = z3.Reals("lanes kept_weight dropped_weight")
    unit = 1 << 126
    assumptions = [n >= 1, n <= 4096, kept >= 1, lost >= 0, lost*unit <= n-1]
    # Dropping mass L from K+L and renormalising gives L1=2L/(K+L).
    # The largest visible lane weighs 1 and is retained.
    result = check("FTZ L1", assumptions, 2*lost*unit > 2*4095*(kept+lost))
    return {"L1_bound": "8190/2^126", "value": float(Q(8190,unit)), "z3": result}


def rcp_sweep():
    # Each input in [1,4096) is x = (m/M)*2**k, k=0..11.
    # Round 1/x in units 1/(2*M*2**k), so n=RN(D/m).
    # Relative error |x*(n/(2*M*2**k))-1| is exactly |m*n-D|/D.
    # At x=4096 the same calculation as m=M gives the endpoint.
    max_rn = max_neighbor = -1
    for m in range(M, 2*M):
        n, rem = divmod(D, m)
        if 2*rem > m or (2*rem == m and n & 1):
            n += 1
        err = abs(m*n-D)
        # At the upper power-of-two boundary the next larger ULP doubles.
        # RN(D/m) cannot be M here, so the lower step never halves.
        if n <= M or n > 2*M or (n == 2*M and m != M) or 2*err > m:
            raise ArithmeticError("reciprocal binade invariant failed")
        neighbor = 2*m if n == 2*M else err + m
        if err > max_rn:
            max_rn, rn_m = err, m
        if neighbor > max_neighbor:
            max_neighbor, neighbor_m = neighbor, m
    require(max_rn * (2*M-1) <= D, "RN envelope")
    require(max_neighbor * (2*M-1) <= 3*D, "one-ULP envelope")
    def summary(err, m):
        return {"exact_max_relative": str(Q(err,D)), "value": err/D,
                "witness_input_bits": hex(0x3f800000+(m-M))}
    return {"mantissas_enumerated": M, "fp32_inputs_covered": 12*M+1,
            "RN_model": summary(max_rn,rn_m),
            "one_encoding_step_model": summary(max_neighbor,neighbor_m)}


def reporting_witness():
    # 7 is present in the original 1..4096 integer sweep. No binary32
    # reciprocal result can have smaller relative error than the nearest.
    lo, hi = [Q(struct.unpack(">f", u.to_bytes(4,"big"))[0])
              for u in (0x3e124924, 0x3e124925)]
    require(lo < Q(1,7) < hi, "7 reciprocal bracket")
    floor = min(1-7*lo,7*hi-1)
    require(floor == Q(3,1<<26), "7 relative error")
    require(floor > Q("2.9837124785333086e-08"), "v1 reported upper bound")
    return {"input":7, "minimum_relative_error":str(floor), "value":float(floor),
            "v1_approx_and_RN_relative_maxima_invalid":True}


def check_probe(path):
    """Replay only pinned CPU code. No importing the GPU probe or calling CUDA."""
    import numpy as np
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == PATCHED_SHA, "unrecognised probe revision")
    src = raw.decode()
    tree = ast.parse(src)
    s = {"np": np}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "fp32_ulp_dist":
            exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),"exec"),s)
    exec(src[src.index("rcp_active = np.concatenate"):src.index("_, got_ra, got_rr")],s)
    x = s["rcp_active_sorted"]
    require(len(x)==524288 and np.any(x==7), "probe sample mismatch")
    # Exact integer RNE construction. Compare to the probe's binary64
    # reference cast back to binary32 for this particular sampled set.
    bits = x.view(np.uint32)
    m = (bits & (M-1)).astype(np.int64) + M
    k = (bits >> 23).astype(np.int64) - 127
    n, rem = np.divmod(D, m)
    n += ((2*rem > m) | ((2*rem == m) & (n % 2 == 1)))
    ideal = np.ldexp(n.astype(np.float64), -24-k).astype(np.float32)
    ref = (1.0/x.astype(np.float64)).astype(np.float32)
    require(np.array_equal(ideal,ref), "double rounding in sampled reference")
    mutant = ideal.copy()
    at = np.flatnonzero(x.view(np.uint32)==0x3f8005a9)[0]
    mutant[at] = np.nextafter(ideal[at],np.float32(0))
    s.update(got_ra=mutant,got_rr=ideal,pow2_ra_exact=True)
    exec(src[src.index("ref_r64 = 1.0 /"):src.index("pow2_vals = np.array")],s)
    report_start = src.index('"mufu_rcp_active_1_to_4096":')
    report_end = src.index('"ieee754_basic_ops_gtx1650":')
    report = eval("{"+src[report_start:report_end]+"}",s)["mufu_rcp_active_1_to_4096"]
    for k,y in (("rcp_rn",ideal),("approx_ftz",mutant)):
        relative = np.abs(x.astype(np.float64)*y.astype(np.float64)-1)
        peak = report[k+"_max_rel_err"]
        require(peak == float(np.max(relative)), k+" max")
        require(peak == abs(report[k+"_max_rel_in_val"]*report[k+"_max_rel_out_val"]-1), k+" witness")
        require(peak >= 3/2**26, k+" lower bound at 7")
    require(report["approx_ftz_max_ulp"]==1 and report["rcp_rn_max_ulp"]==0, "ULP controls")
    require(s["idx_rel_ra"] != s["idx_max_ra"] and s["idx_rel_rr"] != s["idx_max_rr"], "index controls")
    for bad in (0.0, np.inf, np.nan):
        try:
            s["rcp_relative"](np.array([1.0],np.float32),np.array([bad],np.float32))
        except ValueError:
            continue
        raise ValueError("did not reject invalid reciprocal")
    # Use the probe's libm comparator with one deliberately wrong DUT
    # result at (-inf)*(-5)+1. The previous self-reference missed it.
    import ctypes as C
    a = np.ones(4096, np.float32)
    b = a.copy()
    c = a.copy()
    a[2], b[2] = -np.inf, -5.0
    fma = np.full(4096, 2.0, np.float32)
    s.update(C=C,a_ar=a,b_ar=b,c_ar=c,g_fma=fma)
    exec(src[src.index('libm = C.CDLL'):src.index('sfu_report = {')],s)
    require(s["fma_4k_exact"]==4095 and s["fma_ref_4k"][2]==np.inf, "infinite FMA mutant")
    return {"probe_sha256":PATCHED_SHA,"cpu_replay_size":len(x),
            "infinite_fma_mutant_rejected":True,
            "integer_RN_matches_probe_reference":True,
            "synthetic_ulp_vs_relative_controls":"pass","invalid_outputs_rejected":3,
            "ideal_RN_sample_max_relative":report["rcp_rn_max_rel_err"],
            "ideal_RN_sample_input":report["rcp_rn_max_rel_in_val"]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe",type=Path,help="pinned corrected step1_silicon_probe.py")
    args=parser.parse_args()
    checks = {}
    for name,d,min_exp in [("EX2_normal",2,1),("RCP_approx",1,115),("RCP_RN",0,115)]:
        budget = Q(2*d+1,2*M-1)
        checks[name]={"assumed_max_steps_from_RN":d,"conditional_relative_bound":str(budget),
                      "value":float(budget),"z3":check_ulp_contract(d,min_exp,budget)}
    # A one-step device is permitted to return the successor of 1 at x=1.
    # That breaks the zero-step bound.
    t=z3.Real("successor")
    neg=check("one-step successor vs RN", [t == M+1], (t-M)*(2*M-1)>M, z3.sat)
    out={"z3_version":z3.get_version_string(),"ulp_contracts":checks,
         "successor_breaks_RN_bound":neg,"ftz_only_normalized_row":verify_ftz(),
         "exact_reciprocal_sweep":rcp_sweep(),"reporting_counterexample":reporting_witness(),
         "hardware_implementation_proved":False,"new_gpu_measurement":False}
    if args.probe:
        out["reporter_cpu_test"]=check_probe(args.probe)
    print(json.dumps(out,indent=2,sort_keys=True))


if __name__ == "__main__":
    main()
