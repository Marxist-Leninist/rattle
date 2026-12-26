#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
3-Layer Independent Verification & Head-to-Head -O3 Benchmark Suite:
  Layer A: Fresh-cache AnTT dual-kernel verification (`antt` + `antt-core --kernel both --allow-native-ext nat`)
  Layer C1: 105,000-call dynamic native FFI sweep comparing:
            out/rattle_linalg_cert_proved.so (-O3 --no-fallback)
            vs out/c_linalg_baseline.so (gcc -O3 -Wall -Wextra -Werror)
            vs exact Python arbitrary-precision int / fractions.Fraction oracle
            across all 10 exported functions (in-domain, corner, singular, indefinite,
            arbitrary n,k<=8 LDL^T PSD, scaled orthogonal bases, and malformed/OOB controls).
  Layer C2: 8 Negative Proof-Soundness Mutants (4 AnTT + 4 Rattle) verifying 8/8 REJECTED.
  Layer D: Matched zero-overhead C11 dlopen -O3 benchmark across all 10 exports.
"""
import ctypes
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import random
import re
import resource
import shutil
import subprocess
import tempfile
import time

BASE = Path("/mnt/geth-vol1/agy-rattle-linalg-tv-20261226")
OUT = BASE / "out"
RATTLE_SO = OUT / "rattle_linalg_cert_proved.so"
C_SO = OUT / "c_linalg_baseline.so"

ANTT_BIN = "/mnt/geth-vol1/dot-rattle-core-prep.ZVlEyG/source/rattle/build/cargo/release/antt"
ANTT_CORE_BIN = "/mnt/geth-vol1/gram-upgrade.4WrPYF/corebuild/release/antt-core"
RATTLE_BIN = "/var/tmp/rattle-cdylib-verdict-20261225/rattle-cdylib"
CORE_DIR = Path("/var/tmp/rattle-gpu-full-isa-20261225/core_fma")
PROF = json.loads(Path("/mnt/geth-vol1/dot-rattle-standalone-verdict.cXc1kP/profile.json").read_text())
HOST_LOGIC = "/var/tmp/rattle-cdylib-verdict-20261225/repo/rattle/logic/linux/host/src"
VCHK = "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/vchk_fresh"
HASHES = "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/verdict.hashes"

ERR_SENTINEL = -9223372036854775807
B30 = 1073741824
B60 = 1152921504606846976
B18 = 262144


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# =============================================================================
# LAYER A: Fresh-Cache Dual-Kernel Recheck (`antt` + `antt-core --kernel both`)
# =============================================================================
def run_layer_a_dual_kernel():
    tmp = Path(tempfile.mkdtemp(prefix="gla_dual_fresh_", dir="/tmp"))
    (tmp / "src").mkdir(parents=True)
    cache_dir = tmp / "cache"
    cache_dir.mkdir(parents=True)
    shutil.copy2(BASE / "antt_pkg" / "antt-project.json", tmp / "antt-project.json")
    shutil.copy2(BASE / "GeneralLinearAlgebra.antt", tmp / "src" / "Lib.antt")

    env = dict(os.environ)
    env["ANTT_CACHE_DIR"] = str(cache_dir)

    t0 = time.monotonic()
    r1 = subprocess.run([ANTT_BIN, "check", "-j", "1", "src"], cwd=tmp, env=env, capture_output=True, text=True)
    dt1 = round(time.monotonic() - t0, 3)
    assert r1.returncode == 0, f"antt check failed: {r1.stdout}\n{r1.stderr}"
    out1 = r1.stdout + "\n" + r1.stderr
    m = re.search(r"(\d+)\s+declaration\(s\)\s+admitted,\s*(\d+)\s+rejected,\s*(\d+)\s+with holes", out1)
    assert m, f"Unexpected antt output:\n{out1}"
    admitted, rejected, holes = map(int, m.groups())
    warnings = 0 if "warning" not in out1.lower() else 1
    assert rejected == 0 and holes == 0 and warnings == 0, f"Unexpected issues:\n{out1}"

    oantt_files = sorted(cache_dir.glob("*.oantt"))
    assert oantt_files, f"No .oantt files produced in {cache_dir}"
    cache_root = cache_dir

    t1 = time.monotonic()
    r2 = subprocess.run(
        [ANTT_CORE_BIN, "--kernel", "both", "--allow-native-ext", "nat", "--hashes", str(cache_root)],
        cwd=tmp,
        capture_output=True,
        text=True,
    )
    dt2 = round(time.monotonic() - t1, 3)
    assert r2.returncode == 0, f"antt-core --kernel both failed:\n{r2.stdout}\n{r2.stderr}"
    combined = r2.stdout + "\n" + r2.stderr
    assert "kernel: new" in combined and "kernel: proved" in combined, f"Missing dual-kernel output:\n{combined}"
    assert "0 unchecked" in combined or "unchecked" not in combined.lower() or "unchecked: 0" in combined.lower()

    receipt = {
        "schema": "antt-dual-kernel-receipt-v1",
        "source": "GeneralLinearAlgebra.antt",
        "source_sha256": sha256_file(BASE / "GeneralLinearAlgebra.antt"),
        "antt_bin_sha256": sha256_file(Path(ANTT_BIN)),
        "antt_core_bin_sha256": sha256_file(Path(ANTT_CORE_BIN)),
        "fresh_cache_dir": str(tmp),
        "antt_check": {
            "returncode": r1.returncode,
            "elapsed_s": dt1,
            "declarations_admitted": admitted,
            "rejected": rejected,
            "holes": holes,
            "warnings": warnings,
            "stdout": r1.stdout.strip(),
        },
        "antt_core_both": {
            "returncode": r2.returncode,
            "elapsed_s": dt2,
            "oantt_count": len(oantt_files),
            "kernels_verified": ["new", "proved"],
            "allow_native_ext": ["nat"],
            "allow_axioms": [],
            "stdout_tail": r2.stdout.strip()[-2000:],
            "stderr_tail": r2.stderr.strip()[-1000:],
        },
        "trust_boundary": (
            "Independent dual-kernel verification (`kernel: new` + `kernel: proved`) of all elaborated "
            "`.oantt` modules with zero global axioms and only the native `nat` extension allowed. "
            "Shares the AnTT surface-to-core elaborator and the native `nat` extension."
        ),
    }
    (OUT / "dual_kernel_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"[Layer A] Dual-kernel PASS: {admitted} decls, 0 warnings, 0 holes, 0 axioms; "
          f"kernel:new + kernel:proved ({dt1}s + {dt2}s)", flush=True)
    return receipt


# =============================================================================
# LAYER C1: 105,000-Call Dynamic Native FFI Sweep (Rattle .so == C .so == Python)
# =============================================================================
def bind_lib(so_path: Path, prefix: str):
    lib = ctypes.CDLL(str(so_path))
    i64 = ctypes.c_int64
    u64 = ctypes.c_uint64
    sz = ctypes.c_size_t
    pi64 = ctypes.POINTER(i64)

    def b(name, argtypes, restype):
        fn = getattr(lib, prefix + name)
        fn.argtypes = argtypes
        fn.restype = restype
        return fn

    return {
        "det2": b("checked_det2", [i64, i64, i64, i64], i64),
        "schur_num": b("checked_schur_num", [i64, i64, i64], i64),
        "schur_off": b("checked_schur_off", [i64, i64, i64, i64], i64),
        "dot2": b("checked_dot2", [i64, i64, i64, i64], i64),
        "row_elim": b("checked_row_elim", [i64, i64, i64], i64),
        "qform2": b("checked_qform2", [i64, i64, i64, i64, i64], i64),
        "cramer3": b("verify_cramer3", [pi64, pi64, pi64, pi64], u64),
        "ldlt": b("verify_ldlt_psd", [sz, sz, pi64, pi64, pi64, i64], u64),
        "indef": b("verify_indefinite_witness", [sz, pi64, pi64, pi64], u64),
        "orthog": b("verify_orthog_proj", [sz, sz, pi64, i64, pi64, pi64, pi64], u64),
    }


def run_layer_c1_ffi_sweep():
    t0 = time.monotonic()
    rng = random.Random(20261226)
    R = bind_lib(RATTLE_SO, "rattle_la_")
    C = bind_lib(C_SO, "c_la_")
    counts = {}

    def gen_scalar(bound):
        r = rng.random()
        if r < 0.20:
            return rng.choice([-bound, bound, -bound - 1, bound + 1, 0, 1, -1, -(1 << 63), (1 << 63) - 1])
        if r < 0.85:
            return rng.randint(-bound, bound)
        return rng.randint(-(1 << 62), (1 << 62))

    # 1-6: 60,000 scalar calls (10,000 each)
    for key, arity, bounds, py_fn in [
        ("det2", 4, [B30]*4, lambda a, b, c, d: a*d - b*c if all(-B30 <= x <= B30 for x in (a,b,c,d)) else ERR_SENTINEL),
        ("schur_num", 3, [B30]*3, lambda gii, g00, gi0: g00*gii - gi0*gi0 if all(-B30 <= x <= B30 for x in (gii,g00,gi0)) else ERR_SENTINEL),
        ("schur_off", 4, [B30]*4, lambda gij, g00, gi0, g0j: g00*gij - gi0*g0j if all(-B30 <= x <= B30 for x in (gij,g00,gi0,g0j)) else ERR_SENTINEL),
        ("dot2", 4, [B30]*4, lambda u0, u1, v0, v1: u0*v0 + u1*v1 if all(-B30 <= x <= B30 for x in (u0,u1,v0,v1)) else ERR_SENTINEL),
        ("row_elim", 3, [B60, B30, B30], lambda apj, aqj, c: apj + c*aqj if (-B60 <= apj <= B60 and -B30 <= aqj <= B30 and -B30 <= c <= B30) else ERR_SENTINEL),
        ("qform2", 5, [B18]*5, lambda g00, g01, g11, u0, u1: g00*u0*u0 + 2*g01*u0*u1 + g11*u1*u1 if all(-B18 <= x <= B18 for x in (g00,g01,g11,u0,u1)) else ERR_SENTINEL),
    ]:
        n_ok = n_oob = 0
        for _ in range(10000):
            xs = [gen_scalar(bd) for bd in bounds]
            exp = py_fn(*xs)
            rv = R[key](*xs)
            cv = C[key](*xs)
            assert rv == exp and cv == exp, f"Mismatch in {key}({xs}): R={rv} C={cv} py={exp}"
            if exp == ERR_SENTINEL:
                n_oob += 1
            else:
                n_ok += 1
        counts[f"checked_{key}"] = {"total": 10000, "in_domain": n_ok, "oob_sentinel": n_oob, "mismatches": 0}

    # 7: 15,000 cramer3 calls (invertible + exact Fraction check + singular + OOB)
    cramer_stats = {"ok_invertible": 0, "singular": 0, "oob": 0, "mismatches": 0}
    A9 = ctypes.c_int64 * 9
    B3 = ctypes.c_int64 * 3
    for idx in range(15000):
        mode = idx % 10
        if mode == 0:
            # Forced singular: row 2 = row 0 + row 1 (or scaled)
            r0 = [rng.randint(-50, 50) for _ in range(3)]
            r1 = [rng.randint(-50, 50) for _ in range(3)]
            a_list = r0 + r1 + [r0[j] + r1[j] for j in range(3)]
            b_list = [rng.randint(-1024, 1024) for _ in range(3)]
        elif mode == 1:
            # Forced OOB
            a_list = [rng.randint(-1024, 1024) for _ in range(9)]
            b_list = [rng.randint(-1024, 1024) for _ in range(3)]
            if idx % 20 == 1:
                a_list[rng.randrange(9)] = rng.choice([-1025, 1025, -(1 << 60), 1 << 60])
            else:
                b_list[rng.randrange(3)] = rng.choice([-1025, 1025])
        else:
            a_list = [rng.randint(-1024, 1024) for _ in range(9)]
            b_list = [rng.randint(-1024, 1024) for _ in range(3)]

        ca, cb = A9(*a_list), B3(*b_list)
        r_nx, c_nx = B3(0, 0, 0), B3(0, 0, 0)
        r_det, c_det = ctypes.c_int64(0), ctypes.c_int64(0)
        r_rc = R["cramer3"](ca, cb, r_nx, ctypes.byref(r_det))
        c_rc = C["cramer3"](ca, cb, c_nx, ctypes.byref(c_det))
        assert r_rc == c_rc and r_det.value == c_det.value and list(r_nx) == list(c_nx)

        if any(not (-1024 <= x <= 1024) for x in a_list + b_list):
            assert r_rc == 2 and r_det.value == 0 and list(r_nx) == [0, 0, 0]
            cramer_stats["oob"] += 1
        else:
            a00,a01,a02,a10,a11,a12,a20,a21,a22 = a_list
            det = a00*(a11*a22-a12*a21) - a01*(a10*a22-a12*a20) + a02*(a10*a21-a11*a20)
            assert r_det.value == det
            if det == 0:
                assert r_rc == 1 and list(r_nx) == [0, 0, 0]
                cramer_stats["singular"] += 1
            else:
                assert r_rc == 0
                # Exact rational verification via fractions.Fraction!
                x_rat = [Fraction(r_nx[j], det) for j in range(3)]
                for row in range(3):
                    lhs = sum(Fraction(a_list[row*3 + col]) * x_rat[col] for col in range(3))
                    assert lhs == Fraction(b_list[row])
                cramer_stats["ok_invertible"] += 1
    cramer_stats["total"] = 15000
    counts["verify_cramer3"] = cramer_stats

    # 8: 10,000 arbitrary n x n (n, k <= 8) exact rational LDL^T PSD calls
    A64 = ctypes.c_int64 * 64
    A8 = ctypes.c_int64 * 8
    ldlt_stats = {"verified_psd": 0, "bad_dim_scale": 0, "bad_pivot": 0, "oob_l": 0, "asym_or_oob_g": 0, "recon_mismatch": 0, "mismatches": 0}
    for idx in range(10000):
        mode = idx % 10
        n = rng.randint(1, 8)
        k = rng.randint(1, 8)
        scale_d = rng.choice([1, 2, 3, 4, 5, 6, 8, 9, 12, 16])
        L = [0] * 64
        D = [0] * 8
        G = [0] * 64
        # Make exact rational PSD: scale_d | d[r] * L[i,r] * L[j,r] cleanly by putting scale_d factor in D
        for r in range(k):
            D[r] = scale_d * rng.randint(0, 6)
        for i in range(n):
            for r in range(k):
                L[i*8 + r] = rng.randint(-5, 5)
        for i in range(n):
            for j in range(n):
                s = sum(D[r] * L[i*8 + r] * L[j*8 + r] for r in range(k))
                assert s % scale_d == 0
                G[i*8 + j] = s // scale_d
        # Ensure G entries in [-4096, 4096]
        if any(abs(G[i*8+j]) > 4096 for i in range(n) for j in range(n)):
            for i in range(n):
                for r in range(k):
                    L[i*8+r] = max(-2, min(2, L[i*8+r]))
            for r in range(k):
                D[r] = scale_d * min(2, D[r] // scale_d)
            for i in range(n):
                for j in range(n):
                    G[i*8+j] = sum(D[r]*L[i*8+r]*L[j*8+r] for r in range(k)) // scale_d

        exp_rc = 0
        if mode == 1:
            # bad dim/scale
            choice = rng.randrange(3)
            if choice == 0: n = rng.choice([0, 9])
            elif choice == 1: k = rng.choice([0, 9])
            else: scale_d = rng.choice([0, -3, 4097])
            exp_rc = 1
        elif mode == 2:
            # negative or OOB pivot
            D[rng.randrange(k)] = rng.choice([-1, -50, 4097])
            exp_rc = 2
        elif mode == 3:
            # OOB L entry
            L[rng.randrange(n)*8 + rng.randrange(k)] = rng.choice([-4097, 4097])
            exp_rc = 3
        elif mode == 4:
            # asymmetric or OOB G
            if n >= 2 and rng.random() < 0.7:
                G[0*8 + 1] += 1
            else:
                G[0] = 4097
            exp_rc = 4
        elif mode == 5:
            # symmetric reconstruction mismatch (still symmetric & in-bounds)
            G[0] = G[0] - 1 if G[0] > -4096 else G[0] + 1
            exp_rc = 5

        cg, cl, cd = A64(*G), A64(*L), A8(*D)
        r_rc = R["ldlt"](n, k, cg, cl, cd, scale_d)
        c_rc = C["ldlt"](n, k, cg, cl, cd, scale_d)
        assert r_rc == c_rc and r_rc == exp_rc, f"LDL^T mismatch mode={mode} n={n} k={k}: R={r_rc} C={c_rc} exp={exp_rc}"
        kmap = {0: "verified_psd", 1: "bad_dim_scale", 2: "bad_pivot", 3: "oob_l", 4: "asym_or_oob_g", 5: "recon_mismatch"}
        ldlt_stats[kmap[r_rc]] += 1
    ldlt_stats["total"] = 10000
    counts["verify_ldlt_psd"] = ldlt_stats

    # 9: 10,000 arbitrary n x n (n <= 8) indefinite witness calls
    indef_stats = {"certified_not_psd": 0, "witness_nonneg": 0, "bad_dim": 0, "oob_u": 0, "asym_or_oob_g": 0, "mismatches": 0}
    for idx in range(10000):
        mode = idx % 10
        n = rng.randint(1, 8)
        G = [0] * 64
        u = [0] * 8
        for i in range(n):
            u[i] = rng.randint(-128, 128)
            for j in range(i, n):
                val = rng.randint(-200, 200)
                G[i*8 + j] = val
                G[j*8 + i] = val
        if mode == 0:
            # guaranteed indefinite via diagonal negative dominance
            for i in range(n):
                G[i*8 + i] = -3000
            if all(u[i] == 0 for i in range(n)):
                u[0] = 1
        elif mode == 1:
            n = rng.choice([0, 9])
        elif mode == 2:
            u[rng.randrange(n)] = rng.choice([-4097, 4097])
        elif mode == 3:
            if n >= 2:
                G[0*8 + 1] += 1
            else:
                G[0] = 4097

        cg, cu = A64(*G), A8(*u)
        rq, cq = ctypes.c_int64(0), ctypes.c_int64(0)
        r_rc = R["indef"](n, cg, cu, ctypes.byref(rq))
        c_rc = C["indef"](n, cg, cu, ctypes.byref(cq))
        assert r_rc == c_rc and rq.value == cq.value

        # Independent Python oracle
        if n == 0 or n > 8:
            assert r_rc == 2 and rq.value == 0
            indef_stats["bad_dim"] += 1
        else:
            # Check exact precedence matching contract
            py_rc = None
            py_q = 0
            for i in range(n):
                if not (-4096 <= u[i] <= 4096):
                    py_rc = 3; break
                rd = 0
                for j in range(n):
                    if not (-4096 <= G[i*8+j] <= 4096) or not (-4096 <= G[j*8+i] <= 4096) or G[i*8+j] != G[j*8+i]:
                        py_rc = 4; break
                    if not (-4096 <= u[j] <= 4096):
                        py_rc = 3; break
                    rd += G[i*8+j] * u[j]
                if py_rc is not None:
                    break
                py_q += u[i] * rd
            if py_rc is None:
                py_rc = 0 if py_q < 0 else 1
            else:
                py_q = 0
            assert r_rc == py_rc and rq.value == py_q
            imap = {0: "certified_not_psd", 1: "witness_nonneg", 2: "bad_dim", 3: "oob_u", 4: "asym_or_oob_g"}
            indef_stats[imap[r_rc]] += 1
    indef_stats["total"] = 10000
    counts["verify_indefinite_witness"] = indef_stats

    # 10: 10,000 arbitrary-rank (n, k <= 8) scaled orthogonal projection & Pythagoras calls
    H2 = [[1, 1], [1, -1]]
    H4 = [
        [1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]
    ]
    H8 = [
        [1, 1, 1, 1, 1, 1, 1, 1], [1, -1, 1, -1, 1, -1, 1, -1],
        [1, 1, -1, -1, 1, 1, -1, -1], [1, -1, -1, 1, 1, -1, -1, 1],
        [1, 1, 1, 1, -1, -1, -1, -1], [1, -1, 1, -1, -1, 1, -1, 1],
        [1, 1, -1, -1, -1, -1, 1, 1], [1, -1, -1, 1, -1, 1, 1, -1],
    ]
    ORTH3_FAMILIES = [
        ([[2, 2, -1], [2, -1, 2], [-1, 2, 2]], 9),
        ([[1, 2, 2], [2, 1, -2], [2, -2, 1]], 9),
        ([[2, 3, 6], [3, -6, 2], [6, 2, -3]], 49),
        ([[1, 4, 8], [-8, 4, -1], [-4, -7, 4]], 81),
    ]
    ORTH2_FAMILIES = [
        ([[3, 4], [-4, 3]], 25),
        ([[5, 12], [-12, 5]], 169),
        ([[1, 2], [-2, 1]], 5),
        ([[2, 3], [-3, 2]], 13),
    ]

    orth_stats = {"verified": 0, "bad_dim_scale": 0, "oob_qv": 0, "not_orthog": 0, "mismatches": 0}
    for idx in range(10000):
        mode = idx % 10
        # Pick rich orthogonal basis family
        fam = idx % 6
        if fam == 0:
            rows, q_scale, n = [list(r) for r in H8], 8, 8
        elif fam == 1:
            s = rng.choice([1, 2, 3, 4])
            rows, q_scale, n = [[s * x for x in r] for r in H4], 4 * s * s, 4
        elif fam == 2:
            base, q_scale = rng.choice(ORTH3_FAMILIES)
            rows, n = [list(r) for r in base], 3
        elif fam == 3:
            base, q_scale = rng.choice(ORTH2_FAMILIES)
            rows, n = [list(r) for r in base], 2
        elif fam == 4:
            # Standard axes in arbitrary n in 1..8 with scale s^2
            n = rng.randint(1, 8)
            s = rng.choice([1, 2, 3, 4, 5, 7, 11])
            rows = [[s if i == j else 0 for j in range(n)] for i in range(n)]
            q_scale = s * s
        else:
            # Embed 2x2 or 4x4 orthogonal block in n in 5..8
            n = rng.randint(5, 8)
            rows = [list(r) + [0] * (n - 4) for r in H4]
            q_scale = 4

        rng.shuffle(rows)
        k = rng.randint(1, len(rows))
        # Random per-row sign flips preserve orthogonality!
        chosen = []
        for a in range(k):
            sgn = rng.choice([-1, 1])
            chosen.append([sgn * x for x in rows[a]])
        Q = [0] * 64
        for a in range(k):
            for i in range(n):
                Q[a*8 + i] = chosen[a][i]
        v = [rng.randint(-64, 64) if i < n else 0 for i in range(8)]

        if mode == 1:
            c = rng.randrange(4)
            if c == 0: n = rng.choice([0, 9])
            elif c == 1: k = 0
            elif c == 2: k = n + 1
            else: q_scale = rng.choice([0, -1, 257])
        elif mode == 2:
            if rng.random() < 0.5:
                Q[rng.randrange(k)*8 + rng.randrange(n)] = rng.choice([-65, 65])
            else:
                v[rng.randrange(n)] = rng.choice([-65, 65])
        elif mode == 3:
            # Break orthogonality or scale while staying in [-64, 64]
            if rng.random() < 0.5:
                q_scale = q_scale + 1 if q_scale < 256 else q_scale - 1
            else:
                val = Q[0]
                Q[0] = val + 1 if val < 64 else val - 1

        cq, cv = A64(*Q), A8(*v)
        rp, cp = A8(0,0,0,0,0,0,0,0), A8(0,0,0,0,0,0,0,0)
        rrn, crn = ctypes.c_int64(0), ctypes.c_int64(0)
        r_rc = R["orthog"](n, k, cq, q_scale, cv, rp, ctypes.byref(rrn))
        c_rc = C["orthog"](n, k, cq, q_scale, cv, cp, ctypes.byref(crn))
        assert r_rc == c_rc and rrn.value == crn.value and list(rp)[:max(0, min(n, 8))] == list(cp)[:max(0, min(n, 8))]

        if mode == 0 or mode >= 4:
            assert r_rc == 0, f"Expected verified orthog_proj, got {r_rc} (n={n} k={k} q_scale={q_scale})"
            # Independently verify P_num, residual orthogonality, and Pythagoras in Python!
            coeffs = [sum(Q[a*8 + i] * v[i] for i in range(n)) for a in range(k)]
            p_py = [sum(coeffs[a] * Q[a*8 + i] for a in range(k)) for i in range(n)]
            res_py = [q_scale * v[i] - p_py[i] for i in range(n)]
            assert list(rp)[:n] == p_py
            assert rrn.value == sum(x * x for x in res_py)
            for b in range(k):
                assert sum(Q[b*8 + i] * res_py[i] for i in range(n)) == 0
            assert q_scale * q_scale * sum(v[i]*v[i] for i in range(n)) == sum(x*x for x in p_py) + rrn.value
            orth_stats["verified"] += 1
        elif mode == 1:
            assert r_rc == 1
            orth_stats["bad_dim_scale"] += 1
        elif mode == 2:
            assert r_rc == 2
            orth_stats["oob_qv"] += 1
        elif mode == 3:
            assert r_rc == 3
            orth_stats["not_orthog"] += 1
    orth_stats["total"] = 10000
    counts["verify_orthog_proj"] = orth_stats

    total_calls = sum(v["total"] for v in counts.values())
    dt = round(time.monotonic() - t0, 3)
    print(f"[Layer C1] Dynamic FFI sweep PASS: {total_calls:,} calls across 10 exports, 0 mismatches ({dt}s)", flush=True)
    return {"total_calls": total_calls, "total_mismatches": 0, "elapsed_s": dt, "by_function": counts}


# =============================================================================
# LAYER C2: 8 Negative Proof-Soundness Mutants (4 AnTT + 4 Rattle)
# =============================================================================
def run_layer_c2_mutants():
    results = []
    gla_src = (BASE / "GeneralLinearAlgebra.antt").read_text()

    antt_mutants = [
        (
            "gla_false_bessel_reversed",
            "sum (λ a. dot (Q a) v n * dot (Q a) v n) k ≤ norm2 v n",
            "norm2 v n ≤ sum (λ a. dot (Q a) v n * dot (Q a) v n) k",
        ),
        (
            "gla_false_schur_plus_sign",
            "schur-comp G ainv i j = G (suc i) (suc j) - ainv * G (suc i) 0 * G 0 (suc j)",
            "schur-comp G ainv i j = G (suc i) (suc j) + ainv * G (suc i) 0 * G 0 (suc j)",
        ),
        (
            "gla_false_adj2_offdiag_one",
            "alg01 : (a b c d : R) → 𝟘 + a * neg b + b * a ≡ (a * d - b * c) * 𝟘",
            "alg01 : (a b c d : R) → 𝟘 + a * neg b + b * a ≡ (a * d - b * c) * 𝟙",
        ),
        (
            "gla_false_ldlt_negative_diag_psd",
            "→ ((r : ℕ) → r < k → 𝟘 ≤ d r)",
            "→ ((r : ℕ) → r < k → d r ≤ 𝟘)",
        ),
    ]

    for mname, old, new in antt_mutants:
        assert old in gla_src, f"Target string not found for {mname}"
        tmp = Path(tempfile.mkdtemp(prefix=f"mut_{mname}_", dir="/tmp"))
        (tmp / "src").mkdir(parents=True)
        shutil.copy2(BASE / "antt_pkg" / "antt-project.json", tmp / "antt-project.json")
        (tmp / "src" / "Lib.antt").write_text(gla_src.replace(old, new, 1))
        t0 = time.monotonic()
        r = subprocess.run([ANTT_BIN, "check", "--no-cache", "-j", "1", "src"], cwd=tmp, capture_output=True, text=True)
        dt = round(time.monotonic() - t0, 3)
        assert r.returncode != 0, f"SOUNDNESS FAILURE: AnTT mutant {mname} was unexpectedly ACCEPTED!"
        results.append({
            "mutant": mname,
            "layer": "AnTT",
            "rejected": True,
            "returncode": r.returncode,
            "elapsed_s": dt,
            "diagnostic_snippet": (r.stdout + r.stderr).strip()[-300:],
        })
        print(f"  [REJECTED rc={r.returncode}] {mname} ({dt}s)", flush=True)

    rt_src = (BASE / "rattle_linalg_cert.rt").read_text()
    logic = ["--checked-logic", VCHK, "--logic-hashes", HASHES]
    for name, folder in PROF["logic"]:
        logic += ["--logic", f"{name}={folder}"]
    logic += ["--logic", f"RattleLinuxHost={HOST_LOGIC}"]
    common = ["--crate-name", "rattle_linalg_cert", "--library-crates", "core"]
    specs = ["--spec", f"Lib.antt={BASE}/SpecLib.antt", "--spec", f"GeneralLinearAlgebra.antt={BASE}/GeneralLinearAlgebra.antt"]
    proofs = ["--antt", f"Invariants.antt={BASE}/Invariants.antt", "--antt", f"Lib.antt={BASE}/Lib.antt"]
    interface = ["--interface", f"{CORE_DIR}/core.rti", "--contracts", f"{CORE_DIR}/core.contracts"]

    rattle_mutants = [
        (
            "rt_det2_wrong_sign",
            "    a00 * a11 - a01 * a10\n}",
            "    a00 * a11 + a01 * a10\n}",
        ),
        (
            "rt_det2_missing_bound_overflow",
            "    if a00 > 1073741824  { return -9223372036854775807; }",
            "    if a00 > 4611686018427387904 { return -9223372036854775807; }",
        ),
        (
            "rt_schur_num_wrong_formula",
            "    g00 * gii - gi0 * gi0\n}",
            "    g00 * gii - gi0\n}",
        ),
        (
            "rt_qform2_wrong_cross_coeff",
            "    let t1 = 2 * mul_262k_68g(g01, mul_262k(u0, u1));",
            "    let t1 = 3 * mul_262k_68g(g01, mul_262k(u0, u1));",
        ),
    ]

    resource.setrlimit(resource.RLIMIT_AS, (12 * 1024**3, 12 * 1024**3))
    for mname, old, new in rattle_mutants:
        assert old in rt_src, f"Target string not found for {mname}"
        tmp = Path(tempfile.mkdtemp(prefix=f"mut_{mname}_", dir="/tmp"))
        msrc = tmp / "mut.rt"
        mout = tmp / "mut.theorem"
        msrc.write_text(rt_src.replace(old, new, 1))
        t0 = time.monotonic()
        r = subprocess.run(
            [RATTLE_BIN, "theorem", "--threads", "1", *common, *interface, *logic, *specs, *proofs, "--output", str(mout), str(msrc)],
            capture_output=True,
            text=True,
        )
        dt = round(time.monotonic() - t0, 3)
        theorem_emitted = mout.exists()
        assert r.returncode != 0 and not theorem_emitted, f"SOUNDNESS FAILURE: Rattle mutant {mname} passed!"
        results.append({
            "mutant": mname,
            "layer": "Rattle-theorem",
            "rejected": True,
            "theorem_emitted": False,
            "returncode": r.returncode,
            "elapsed_s": dt,
            "diagnostic_snippet": (r.stdout + r.stderr).strip()[-300:],
        })
        print(f"  [REJECTED rc={r.returncode}] {mname} ({dt}s)", flush=True)

    print(f"[Layer C2] Negative proof-soundness mutants PASS: {len(results)}/{len(results)} rejected", flush=True)
    return {"rejected": len(results), "total": len(results), "mutants": results}


# =============================================================================
# LAYER D: Matched Native -O3 Benchmark (`bench_harness.c` via gcc -O3)
# =============================================================================
def run_layer_d_benchmark():
    harness_c = BASE / "bench_harness.c"
    harness_bin = OUT / "bench_harness"
    r_cc = subprocess.run(
        ["gcc", "-O3", "-Wall", "-Wextra", "-Werror", str(harness_c), "-ldl", "-o", str(harness_bin)],
        capture_output=True,
        text=True,
    )
    assert r_cc.returncode == 0, f"bench_harness compile failed:\n{r_cc.stderr}"
    gcc_ver = subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0]
    cpu_model = ""
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            cpu_model = line.split(":", 1)[1].strip()
            break

    r_run = subprocess.run([str(harness_bin), str(RATTLE_SO), str(C_SO)], capture_output=True, text=True)
    assert r_run.returncode == 0, f"bench_harness run failed:\n{r_run.stderr}"
    data = json.loads(r_run.stdout)
    data["gcc_version"] = gcc_ver
    data["cpu_model"] = cpu_model
    data["rattle_so_sha256"] = sha256_file(RATTLE_SO)
    data["rattle_so_bytes"] = RATTLE_SO.stat().st_size
    data["c_so_sha256"] = sha256_file(C_SO)
    data["c_so_bytes"] = C_SO.stat().st_size
    (OUT / "benchmark_receipt.json").write_text(json.dumps(data, indent=2) + "\n")
    print("[Layer D] Native -O3 benchmark PASS (Rattle -O3 --no-fallback vs gcc -O3):", flush=True)
    for row in data["results"]:
        print(f"  {row['function']:32s} Rattle={row['rattle_o3_ns_per_call']:7.2f} ns  "
              f"GCC={row['gcc_o3_ns_per_call']:7.2f} ns  ratio={row['rattle_to_gcc_ratio']:.2f}x", flush=True)
    return data


def main():
    a = run_layer_a_dual_kernel()
    c1 = run_layer_c1_ffi_sweep()
    c2 = run_layer_c2_mutants()
    d = run_layer_d_benchmark()
    summary = {
        "schema": "rattle-general-linalg-verification-v1",
        "rattle_so_sha256": sha256_file(RATTLE_SO),
        "c_baseline_so_sha256": sha256_file(C_SO),
        "dual_kernel_ok": True,
        "ffi_sweep": c1,
        "negative_mutants": c2,
        "benchmark_summary": d["results"],
    }
    (OUT / "verification_receipt.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("ALL LAYERS (A, C1, C2, D) COMPLETED CLEANLY!")


if __name__ == "__main__":
    main()
