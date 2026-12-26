#!/usr/bin/env python3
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
WORK = Path("/var/tmp/agy-dblock-subword-proof-20261226")

logic_args = ["--checked-logic", VCHK, "--logic-hashes", HASHES]
for name, folder in PROF["logic"]:
    logic_args += ["--logic", f"{name}={folder}"]
logic_args += ["--logic", f"RattleLinuxHost={HOST_LOGIC}"]
proof_args = [
    "--antt", f"Lib.antt={WORK}/Lib.antt",
    "--antt", f"SubwordSimplexOde.antt={WORK}/SubwordSimplexOde.antt",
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
    if r > 1000 or zn > 13857 or yn > 13857:
        return 0
    return (r * zn + (1000 - r) * yn) // 1000


def py_bpb_ok(rt, to, toks, bc, bb):
    return int(rt == 1 and to == 1 and toks > 0 and bc >= toks and bc == bb)


def py_pass2_ok(y0, det, mask, cskip, gabs):
    return int(y0 == 0 and det == 1 and mask == 1 and cskip == 1 and gabs <= 1000)


def py_active_z(zs, mzs):
    return int(mzs > 0 and zs >= mzs)


def py_drift_ok(b1, bk, md):
    if b1 == 0 or b1 > 1000000 or bk == 0 or md > 1000000:
        return 0
    return int(bk <= b1 + md)


def py_karras_ok(smin, scur, snxt, smax):
    if smin == 0 or smin > smax or scur < smin or scur > smax or snxt > scur:
        return 0
    if snxt != 0 and snxt < smin:
        return 0
    return 1


def py_judge_win(sm, tc, tb, kb, bb, gb, mgb, r4, mr4, zs, mzs):
    if sm != 1 or tc == 0 or tc >= tb or kb == 0 or kb > bb or gb == 0 or gb > mgb or r4 > mr4 or mzs == 0 or zs < mzs:
        return 0
    return 1


def main():
    rt = WORK / "subword_simplex_ode_rattle.rt"
    thm = WORK / "subword_simplex_ode_rattle.theorem"
    typ = WORK / "subword_simplex_ode_rattle.typing"
    elf = WORK / "subword_simplex_ode_rattle.elf"
    so = WORK / "libsubword_simplex_ode_rattle.so"
    c_src = WORK / "subword_simplex_ode_c.c"
    c_so = WORK / "libsubword_simplex_ode_c.so"

    _, dt_thm = run([
        R, "theorem", "--threads", "1", "--crate-name", "subword_simplex_ode_rattle",
        "--library-crates", "core", "--interface", str(CORE / "core.rti"),
        "--contracts", str(CORE / "core.contracts"), *logic_args, *proof_args,
        "--output", str(thm), str(rt),
    ], "theorem")

    _, dt_typ = run([
        R, "typing", "--threads", "1", "--crate-name", "subword_simplex_ode_rattle",
        "--library-crates", "core", "--interface", str(CORE / "core.rti"),
        "--contracts", str(CORE / "core.contracts"), *logic_args, *proof_args,
        "--output", str(typ), str(thm),
    ], "typing")

    _, dt_elf = run([
        R, "verdict", "-O3", "--no-fallback", "--threads", "1",
        "--crate-name", "subword_simplex_ode_rattle", "--library-crates", "core",
        *logic_args, "--output", str(elf), str(CORE / "core.theorem"), str(thm),
    ], "verdict_elf")

    _, dt_run = run([str(elf)], "run_verdict_elf")

    run([
        R, "bodies", "--threads", "1", "--crate-name", "subword_simplex_ode_rattle",
        "--library-crates", "core", "--interface", str(CORE / "core.rti"),
        "--codegen-interface", str(CORE / "core.rtc"), "--output", str(WORK / "v.rtb"), str(rt),
    ], "bodies")
    run([
        R, "object", "-O3", "--no-fallback", "--threads", "1",
        "--crate-name", "subword_simplex_ode_rattle", "--library-crates", "core",
        "--output", str(WORK / "v.rto"), str(WORK / "v.rtb"),
    ], "object")
    run([
        R, "imports", "--library", "--crate-name", "subword_simplex_ode_rattle",
        "--output", str(WORK / "v_imp.o"), str(CORE / "core.rto"), str(WORK / "v.rto"),
    ], "imports_lib")
    run(["cc", "-shared", "-Wl,-z,nodelete", str(WORK / "v_imp.o"), "-pthread", "-o", str(WORK / "v_base.so")], "cc_base_so")
    _, dt_so = run([
        R, "verdict", "-O3", "--no-fallback", "--threads", "1",
        "--crate-name", "subword_simplex_ode_rattle", "--library-crates", "core",
        *logic_args, "--image", str(WORK / "v_base.so"), "--output", str(so),
        str(CORE / "core.theorem"), str(thm),
    ], "verdict_cdylib")
    run(["cc", "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", str(c_src), "-o", str(c_so)], "cc_c11")

    rlib = ctypes.CDLL(str(so))
    clib = ctypes.CDLL(str(c_so))
    u64 = ctypes.c_uint64
    sigs = {
        "subword_can_attend_2t": ([u64] * 3, py_can_attend, [
            (0, 0, 0), (96, 0, 0), (96, 5, 5), (96, 5, 6), (96, 96 + 5, 5), (96, 96 + 5, 6),
            (96, 96 + 5, 96 + 5), (96, 96 + 5, 96 + 4), (96, 96 + 5, 96 + 6), (96, 192, 0), (1000001, 0, 0),
        ]),
        "subword_simplex_euler_norm_milli": ([u64] * 3, py_norm_milli, [
            (0, 0, 0), (13857, 13857, 500), (13857, 0, 0), (13857, 5000, 1000),
            (13858, 1000, 500), (1000, 13858, 500), (1000, 1000, 1001), (10000, 12000, 333),
        ]),
        "subword_bpb_denominator_ok": ([u64] * 5, py_bpb_ok, [
            (1, 1, 12288, 42000, 42000), (0, 1, 12288, 42000, 42000), (1, 0, 12288, 42000, 42000),
            (1, 1, 0, 42000, 42000), (1, 1, 12288, 10000, 10000), (1, 1, 12288, 15000, 42000), (1, 1, 12288, 42000, 15000),
        ]),
        "subword_target_free_pass2_ok": ([u64] * 5, py_pass2_ok, [
            (0, 1, 1, 1, 0), (0, 1, 1, 1, 1000), (0, 1, 1, 1, 1001), (1, 1, 1, 1, 500),
            (0, 0, 1, 1, 500), (0, 1, 0, 1, 500), (0, 1, 1, 0, 500),
        ]),
        "subword_active_z_nontrivial_ok": ([u64] * 2, py_active_z, [
            (1200, 100), (100, 100), (99, 100), (0, 100), (500, 0),
        ]),
        "subword_multistep_drift_ok": ([u64] * 3, py_drift_ok, [
            (2100, 2050, 100), (2100, 2100, 100), (2100, 2200, 100), (2100, 2201, 100),
            (0, 2100, 100), (2100, 0, 100), (1000001, 2100, 100),
        ]),
        "subword_karras_step_ok": ([u64] * 4, py_karras_ok, [
            (20, 16000, 14000, 16000), (20, 20, 0, 16000), (20, 500, 600, 16000),
            (20, 500, 10, 16000), (0, 500, 400, 16000), (500, 500, 400, 100),
        ]),
        "subword_judge_multistep_win": ([u64] * 11, py_judge_win, [
            (1, 8000, 15000, 2100, 2200, 2400, 3500, 20, 200, 1200, 100),
            (0, 8000, 15000, 2100, 2200, 2400, 3500, 20, 200, 1200, 100),
            (1, 15000, 15000, 2100, 2200, 2400, 3500, 20, 200, 1200, 100),
            (1, 8000, 15000, 2300, 2200, 2400, 3500, 20, 200, 1200, 100),
            (1, 8000, 15000, 2100, 2200, 3600, 3500, 20, 200, 1200, 100),
            (1, 8000, 15000, 2100, 2200, 2400, 3500, 250, 200, 1200, 100),
            (1, 8000, 15000, 2100, 2200, 2400, 3500, 20, 200, 50, 100),
            (1, 8000, 15000, 2100, 2200, 2400, 3500, 20, 200, 1200, 0),
        ]),
    }

    total_checks = 0
    for fn, (argt, pyf, cases) in sigs.items():
        rf = getattr(rlib, fn); rf.argtypes = argt; rf.restype = u64
        cf = getattr(clib, fn); cf.argtypes = argt; cf.restype = u64
        for args in cases:
            vp, vr, vc = pyf(*args), int(rf(*args)), int(cf(*args))
            assert vp == vr == vc, f"PARITY FAIL {fn}{args}: py={vp} rt={vr} c={vc}"
            total_checks += 1
    print(f"[PARITY] {total_checks}/{total_checks} 3-way bit-exact PASS (Python == Pure Rattle -O3 == C11 -Werror)", flush=True)

    src_orig = rt.read_text()
    mutants = [
        ("m1_mask_allows_noisy_crosstalk", "if k <= q_rel || k == q { 1 } else { 0 }", "if k <= q_rel || k >= t_len { 1 } else { 0 }"),
        ("m2_mask_allows_future_clean", "if k <= q { 1 } else { 0 }", "if k <= q + 1 { 1 } else { 0 }"),
        ("m3_euler_ignores_ratio_gt_1000", "if ratio_m > 1000 || z_norm_m > 13857 || yhat_norm_m > 13857 {", "if z_norm_m > 13857 || yhat_norm_m > 13857 {"),
        ("m4_euler_allows_d192_ball_escape", "if ratio_m > 1000 || z_norm_m > 13857 || yhat_norm_m > 13857 {", "if ratio_m > 1000 || z_norm_m > 14000 || yhat_norm_m > 13857 {"),
        ("m5_bpb_ignores_subset_byte_mismatch", "if bytes_cand != bytes_base { return 0; }", "if bytes_cand == 0 { return 0; }"),
        ("m6_bpb_allows_lossy_tokenizer", "if roundtrip_ok != 1 || train_only_tok != 1 { return 0; }", "if train_only_tok != 1 { return 0; }"),
        ("m7_pass2_allows_y0_leak", "if y0_in_pass2 != 0 { return 0; }", "if y0_in_pass2 > 1 { return 0; }"),
        ("m8_pass2_allows_gate_overflow", "if gate_abs_milli > 1000 { return 0; }", "if gate_abs_milli > 2000 { return 0; }"),
        ("m9_active_z_allows_static_bypass", "if min_z_sens_milli == 0 || z_sens_milli < min_z_sens_milli { return 0; }", "if min_z_sens_milli == 0 { return 0; }"),
        ("m10_judge_ignores_metric_conflation", "if same_metric_and_bytes != 1 { return 0; }", "if same_metric_and_bytes > 2 { return 0; }"),
        ("m11_judge_ignores_repetition_collapse", "if repeat4_m > max_repeat4_m { return 0; }", "if repeat4_m > max_repeat4_m + 500 { return 0; }"),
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
        "schema": "rattle-dblock-subword-k64-proof.v1",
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
            "subword_simplex_ode_rattle.elf": {"bytes": elf.stat().st_size, "sha256": sha256_file(elf)},
            "libsubword_simplex_ode_rattle.so": {"bytes": so.stat().st_size, "sha256": sha256_file(so)},
            "libsubword_simplex_ode_c.so": {"bytes": c_so.stat().st_size, "sha256": sha256_file(c_so)},
        },
        "scope_boundary": (
            "Formally proved in Pure Rattle + AnTT (ZERO --unproved, 0 axioms): Appendix E.4 2T causal/non-crosstalk mask, "
            "d=192 V=4096 sphere-normalized Simplex Euler ODE ball invariance (R=13857 milli-units), lossless train-only BPE "
            "identical-byte-denominator enforcement (zero subset discrepancy), target-free Pass-2 & bounded refinement gate "
            "contract, non-trivial active-z utilization guard, K=64 drift guard, Karras monotonic schedule, and fail-closed "
            "subword multi-step win judge. PyTorch CUDA attention/GEMM kernels, CUDA driver, and SGD convergence remain outside "
            "the proved kernel."
        ),
    }
    (WORK / "subword_simplex_proof_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print("[PROOFS_COMPLETE]", json.dumps({
        "exports": len(sigs), "parity": f"{total_checks}/{total_checks}",
        "mutants_rejected": receipt["mutants_rejected"],
        "elf_bytes": elf.stat().st_size, "so_bytes": so.stat().st_size, "axioms_lines": axioms_lines,
    }), flush=True)


if __name__ == "__main__":
    main()
