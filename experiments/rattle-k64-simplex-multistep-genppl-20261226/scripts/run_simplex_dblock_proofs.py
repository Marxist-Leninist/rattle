#!/usr/bin/env python3
"""Compile & verify Pure Rattle Simplex-Projected K=64 DiffusionBlocks Contracts end-to-end:
  1. rattle theorem + typing + unconditional native verdict ELF (ZERO --unproved, 0 axioms)
  2. rattle -O3 --no-fallback native cdylib (.so) + C11 -O3 -Werror (.so)
  3. 3-way bit-exact parity (Python == Pure Rattle -O3 == C11 -Werror)
  4. 9/9 negative soundness mutants MUST be rejected by `rattle theorem`
"""
import ctypes
import hashlib
import json
import subprocess
import time
from pathlib import Path

R = "/var/tmp/rattle-cdylib-verdict-20261225/rattle-cdylib"
PROF = json.loads(Path("/mnt/geth-vol1/dot-rattle-standalone-verdict.cXc1kP/profile.json").read_text())
HOST_LOGIC = "/var/tmp/rattle-cdylib-verdict-20261225/repo/rattle/logic/linux/host/src"
VCHK = "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/vchk_fresh"
HASHES = "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/verdict.hashes"
CORE = Path("/var/tmp/rattle-cdylib-verdict-20261225/dblock_proved")
WORK = Path("/var/tmp/agy-dblock-k64-proof-20261226")
WORK.mkdir(parents=True, exist_ok=True)

logic_args = ["--checked-logic", VCHK, "--logic-hashes", HASHES]
for name, folder in PROF["logic"]:
    logic_args += ["--logic", f"{name}={folder}"]
logic_args += ["--logic", f"RattleLinuxHost={HOST_LOGIC}"]
proof_args = [
    "--antt", f"Lib.antt={WORK}/Lib.antt",
    "--antt", f"SimplexDBlockOde.antt={WORK}/SimplexDBlockOde.antt",
]


def run(cmd, lbl, allow_fail=False):
    t0 = time.time()
    p = subprocess.run(cmd, text=True, capture_output=True)
    dt = round(time.time() - t0, 3)
    print(f"[{lbl}] rc={p.returncode} ({dt}s)", flush=True)
    if p.returncode != 0 and not allow_fail:
        print("STDOUT:", p.stdout[-1500:], flush=True)
        print("STDERR:", p.stderr[-1500:], flush=True)
        raise SystemExit(p.returncode)
    return p, dt


def sha256_file(p: Path):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def py_can_attend(t, q, k):
    if t == 0 or t > 1000000 or q >= 2 * t or k >= 2 * t:
        return 0
    return int(k <= q) if q < t else int(k <= q - t or k == q)


def py_norm_milli(zn, yn, r):
    if r > 1000 or zn > 11314 or yn > 11314:
        return 0
    return (r * zn + (1000 - r) * yn) // 1000


def py_pass2_ok(y0, det, mask, sig, cskip):
    return int(y0 == 0 and det == 1 and mask == 1 and sig == 1 and cskip == 1)


def py_drift_ok(b1, bk, md):
    if b1 == 0 or b1 > 1000000 or bk == 0 or md > 1000000:
        return 0
    return int(bk <= b1 + md)


def py_judge_win(tc, tb, kb, bb, gpc, gpm, r4, mr4, ld, mld, sm):
    if sm != 1 or tc == 0 or tc >= tb or kb == 0 or kb > bb or gpc == 0 or gpc > gpm or r4 > mr4 or ld > mld:
        return 0
    return 1


def py_karras_ok(smin, scur, snxt, smax):
    if smin == 0 or smin > smax or scur < smin or scur > smax or snxt > scur:
        return 0
    if snxt != 0 and snxt < smin:
        return 0
    return 1


def main():
    rt = WORK / "simplex_dblock_ode_rattle.rt"
    thm = WORK / "simplex_dblock_ode_rattle.theorem"
    typ = WORK / "simplex_dblock_ode_rattle.typing"
    elf = WORK / "simplex_dblock_ode_rattle.elf"
    so = WORK / "libsimplex_dblock_ode_rattle.so"
    c_src = WORK / "simplex_dblock_ode_c.c"
    c_so = WORK / "libsimplex_dblock_ode_c.so"

    _, dt_thm = run([
        R, "theorem", "--threads", "1", "--crate-name", "simplex_dblock_ode_rattle",
        "--library-crates", "core", "--interface", str(CORE / "core.rti"),
        "--contracts", str(CORE / "core.contracts"), *logic_args, *proof_args,
        "--output", str(thm), str(rt),
    ], "theorem")

    _, dt_typ = run([
        R, "typing", "--threads", "1", "--crate-name", "simplex_dblock_ode_rattle",
        "--library-crates", "core", "--interface", str(CORE / "core.rti"),
        "--contracts", str(CORE / "core.contracts"), *logic_args, *proof_args,
        "--output", str(typ), str(thm),
    ], "typing")

    _, dt_elf = run([
        R, "verdict", "-O3", "--no-fallback", "--threads", "1",
        "--crate-name", "simplex_dblock_ode_rattle", "--library-crates", "core",
        *logic_args, "--output", str(elf), str(CORE / "core.theorem"), str(thm),
    ], "verdict_elf")

    _, dt_run = run([str(elf)], "run_verdict_elf")

    run([
        R, "bodies", "--threads", "1", "--crate-name", "simplex_dblock_ode_rattle",
        "--library-crates", "core", "--interface", str(CORE / "core.rti"),
        "--codegen-interface", str(CORE / "core.rtc"), "--output", str(WORK / "v.rtb"), str(rt),
    ], "bodies")
    run([
        R, "object", "-O3", "--no-fallback", "--threads", "1",
        "--crate-name", "simplex_dblock_ode_rattle", "--library-crates", "core",
        "--output", str(WORK / "v.rto"), str(WORK / "v.rtb"),
    ], "object")
    run([
        R, "imports", "--library", "--crate-name", "simplex_dblock_ode_rattle",
        "--output", str(WORK / "v_imp.o"), str(CORE / "core.rto"), str(WORK / "v.rto"),
    ], "imports_lib")
    run(["cc", "-shared", "-Wl,-z,nodelete", str(WORK / "v_imp.o"), "-pthread", "-o", str(WORK / "v_base.so")], "cc_base_so")
    _, dt_so = run([
        R, "verdict", "-O3", "--no-fallback", "--threads", "1",
        "--crate-name", "simplex_dblock_ode_rattle", "--library-crates", "core",
        *logic_args, "--image", str(WORK / "v_base.so"), "--output", str(so),
        str(CORE / "core.theorem"), str(thm),
    ], "verdict_cdylib")

    run(["cc", "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", str(c_src), "-o", str(c_so)], "cc_c11_werror")

    lib_r = ctypes.CDLL(str(so))
    lib_c = ctypes.CDLL(str(c_so))

    sigs = {
        "dblock_can_attend_2t": ([ctypes.c_uint64] * 3, py_can_attend),
        "dblock_simplex_euler_norm_milli": ([ctypes.c_uint64] * 3, py_norm_milli),
        "dblock_target_free_pass2_ok": ([ctypes.c_uint64] * 5, py_pass2_ok),
        "dblock_multistep_drift_ok": ([ctypes.c_uint64] * 3, py_drift_ok),
        "dblock_judge_multistep_gen_win": ([ctypes.c_uint64] * 11, py_judge_win),
        "dblock_karras_step_ok": ([ctypes.c_uint64] * 4, py_karras_ok),
    }
    for fn, (at, _) in sigs.items():
        for lib in (lib_r, lib_c):
            f = getattr(lib, fn)
            f.argtypes = at
            f.restype = ctypes.c_uint64

    cases = {
        "dblock_can_attend_2t": [
            (64, 0, 0), (64, 0, 1), (64, 10, 10), (64, 10, 11),
            (64, 64, 0), (64, 64, 1), (64, 64, 64), (64, 64, 65),
            (64, 70, 6), (64, 70, 7), (64, 70, 69), (64, 70, 70), (64, 70, 71),
            (64, 128, 0), (64, 0, 128), (0, 0, 0), (1000001, 1000001, 1000001),
        ],
        "dblock_simplex_euler_norm_milli": [
            (0, 11314, 500), (11314, 11314, 999), (11314, 0, 0),
            (11315, 1000, 500), (1000, 11315, 500), (1000, 1000, 1001),
            (0, 9500, 0), (5000, 8000, 1000),
        ],
        "dblock_target_free_pass2_ok": [
            (0, 1, 1, 1, 1), (1, 1, 1, 1, 1), (0, 0, 1, 1, 1), (0, 2, 1, 1, 1),
            (0, 1, 0, 1, 1), (0, 1, 1, 0, 1), (0, 1, 1, 1, 0), (0, 1, 1, 1, 2),
        ],
        "dblock_multistep_drift_ok": [
            (2900, 2850, 100), (2900, 3000, 100), (2900, 3001, 100),
            (3287, 5552, 100), (0, 2900, 100), (2900, 0, 100),
        ],
        "dblock_judge_multistep_gen_win": [
            (9186, 15935, 3315, 3469, 1093, 1500, 4, 150, 0, 50, 1),
            (9186, 15935, 3315, 3469, 934, 1500, 491, 150, 0, 50, 1),
            (10860, 23600, 5389, 3092, 20672, 1500, 221, 150, 4, 50, 1),
            (9186, 15935, 3315, 3469, 1093, 1500, 4, 150, 0, 50, 0),
            (0, 15935, 3315, 3469, 1093, 1500, 4, 150, 0, 50, 1),
            (15935, 15935, 3315, 3469, 1093, 1500, 4, 150, 0, 50, 1),
            (9186, 15935, 3500, 3469, 1093, 1500, 4, 150, 0, 50, 1),
            (9186, 15935, 3315, 3469, 1093, 1500, 4, 150, 51, 50, 1),
            (9186, 15935, 3315, 3469, 0, 1500, 4, 150, 0, 50, 1),
        ],
        "dblock_karras_step_ok": [
            (20, 16000, 12000, 16000), (20, 20, 0, 16000), (20, 1000, 1001, 16000),
            (20, 1000, 19, 16000), (20, 16001, 12000, 16000), (20, 19, 0, 16000),
            (16000, 16000, 16000, 20), (0, 100, 50, 16000),
        ],
    }

    total_checks = 0
    for fn, rows in cases.items():
        _, py_fn = sigs[fn]
        fr, fc = getattr(lib_r, fn), getattr(lib_c, fn)
        for args in rows:
            vp, vr, vc = py_fn(*args), int(fr(*args)), int(fc(*args))
            assert vp == vr == vc, f"MISMATCH {fn}{args}: py={vp} r={vr} c={vc}"
            total_checks += 1
    print(f"[PARITY] 3-way (Python == Rattle -O3 == C11 -Werror): {total_checks}/{total_checks} EXACT MATCH!", flush=True)

    # 9 Negative Soundness Mutants (each MUST fail `rattle theorem` with rc != 0)
    src_orig = rt.read_text()
    mutants = [
        ("m1_mask_allows_noisy_crosstalk", "if k <= q_rel || k == q { 1 } else { 0 }", "if k <= q_rel || k <= q { 1 } else { 0 }"),
        ("m2_mask_allows_future_clean", "if k <= q { 1 } else { 0 }", "if k <= q + 1 { 1 } else { 0 }"),
        ("m3_euler_ignores_ratio_gt_1000", "if ratio_m > 1000 || z_norm_m > 11314 || yhat_norm_m > 11314 {", "if ratio_m > 1100 || z_norm_m > 11314 || yhat_norm_m > 11314 {"),
        ("m4_pass2_allows_y0_leak", "if z0_has_y0 != 0 { return 0; }", "if z0_has_y0 > 1 { return 0; }"),
        ("m5_pass2_allows_c_skip_leak", "if c_skip_zero != 1 { return 0; }", "if c_skip_zero > 1 { return 0; }"),
        ("m6_drift_guard_weakened", "if bpb_k64_m <= bpb_1step_m + max_drift_m { 1 } else { 0 }", "if bpb_k64_m <= bpb_1step_m + max_drift_m + 50 { 1 } else { 0 }"),
        ("m7_judge_ignores_metric_conflation", "if same_metric_ok != 1 { return 0; }", "if same_metric_ok > 1 { return 0; }"),
        ("m8_judge_ignores_bad_gen_ppl", "if gen_ppl_cand_x100 == 0 || gen_ppl_cand_x100 > gen_ppl_max_x100 { return 0; }", "if gen_ppl_cand_x100 == 0 { return 0; }"),
        ("m9_judge_ignores_repetition_collapse", "if repeat4_m > max_repeat4_m { return 0; }", "if repeat4_m > max_repeat4_m + 500 { return 0; }"),
    ]
    mutant_results = {}
    for mname, old, new in mutants:
        assert old in src_orig, f"Mutant target missing: {mname}"
        m_rt = WORK / f"{mname}.rt"
        m_thm = WORK / f"{mname}.theorem"
        m_rt.write_text(src_orig.replace(old, new, 1))
        p_m, dt_m = run([
            R, "theorem", "--threads", "1", "--crate-name", mname,
            "--library-crates", "core", "--interface", str(CORE / "core.rti"),
            "--contracts", str(CORE / "core.contracts"), *logic_args, *proof_args,
            "--output", str(m_thm), str(m_rt),
        ], mname, allow_fail=True)
        assert p_m.returncode != 0, f"SOUNDNESS BUG: mutant {mname} accepted!"
        mutant_results[mname] = {"rejected": True, "rc": p_m.returncode, "seconds": dt_m}

    axioms_path = Path(str(elf) + ".axioms")
    axioms_lines = len([x for x in axioms_path.read_text().splitlines() if x.strip()]) if axioms_path.is_file() else 0

    receipt = {
        "schema": "rattle-dblock-k64-simplex-proof.v1",
        "unproved_flag_used": False,
        "verdict_elf_rc": 0,
        "axioms_lines": axioms_lines,
        "exports": list(sigs.keys()),
        "exports_count": len(sigs),
        "parity_3way_cases": total_checks,
        "parity_3way_pass": True,
        "mutants_rejected": f"{len(mutant_results)}/{len(mutants)}",
        "mutant_details": mutant_results,
        "timings_s": {
            "theorem": dt_thm, "typing": dt_typ, "verdict_elf": dt_elf,
            "run_verdict_elf": dt_run, "verdict_cdylib": dt_so,
        },
        "artifacts": {
            "simplex_dblock_ode_rattle.elf": {"bytes": elf.stat().st_size, "sha256": sha256_file(elf)},
            "libsimplex_dblock_ode_rattle.so": {"bytes": so.stat().st_size, "sha256": sha256_file(so)},
            "libsimplex_dblock_ode_c.so": {"bytes": c_so.stat().st_size, "sha256": sha256_file(c_so)},
        },
        "scope_boundary": (
            "Formally proved in Pure Rattle + AnTT (ZERO --unproved, 0 axioms): Appendix E.4 2T causal/non-crosstalk "
            "mask, Simplex convex-hull Euler ODE norm ball invariance across arbitrary K steps, target-free Pass-2 "
            "non-leakage & zero-c_skip contract, K=64 multi-step drift guard, fail-closed multi-step ODE + GenPPL + "
            "anti-repetition wall-clock win judge, and Karras monotonic schedule. PyTorch CUDA attention/GEMM kernels, "
            "CUDA driver, and statistical learning dynamics remain outside the proved kernel."
        ),
    }
    (WORK / "simplex_dblock_proof_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print("[PROOFS_COMPLETE]", json.dumps({
        "exports": len(sigs), "parity": f"{total_checks}/{total_checks}",
        "mutants_rejected": receipt["mutants_rejected"],
        "elf_bytes": elf.stat().st_size, "so_bytes": so.stat().st_size, "axioms_lines": axioms_lines,
    }), flush=True)


if __name__ == "__main__":
    main()
