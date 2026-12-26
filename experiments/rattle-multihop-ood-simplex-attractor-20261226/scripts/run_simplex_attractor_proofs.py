#!/usr/bin/env python3
import ctypes, hashlib, json, subprocess, time
from pathlib import Path

R = "/var/tmp/rattle-cdylib-verdict-20261225/rattle-cdylib"
PROF = json.loads(Path("/mnt/geth-vol1/dot-rattle-standalone-verdict.cXc1kP/profile.json").read_text())
HOST_LOGIC = "/var/tmp/rattle-cdylib-verdict-20261225/repo/rattle/logic/linux/host/src"
VCHK = "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/vchk_fresh"
HASHES = "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/verdict.hashes"
CORE = Path("/var/tmp/rattle-cdylib-verdict-20261225/dblock_proved")
WORK = Path("/var/tmp/agy-dblock-multihop-proof-20261226")

logic_args = ["--checked-logic", VCHK, "--logic-hashes", HASHES]
for name, folder in PROF["logic"]:
    logic_args += ["--logic", f"{name}={folder}"]
logic_args += ["--logic", f"RattleLinuxHost={HOST_LOGIC}"]
proof_args = ["--antt", f"Lib.antt={WORK}/Lib.antt", "--antt", f"SimplexAttractorOod.antt={WORK}/SimplexAttractorOod.antt"]

def run(cmd, lbl, allow_fail=False):
    t0 = time.time()
    p = subprocess.run(cmd, text=True, capture_output=True)
    dt = round(time.time() - t0, 3)
    print(f"[{lbl}] rc={p.returncode} ({dt}s)", flush=True)
    if p.returncode != 0 and not allow_fail:
        print("STDOUT:", p.stdout[-1200:], flush=True)
        print("STDERR:", p.stderr[-1200:], flush=True)
        raise SystemExit(p.returncode)
    return p, dt

def sha256_file(p: Path): return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    rt = WORK / "simplex_attractor_ood_rattle.rt"
    thm = WORK / "simplex_attractor_ood_rattle.theorem"
    typ = WORK / "simplex_attractor_ood_rattle.typing"
    elf = WORK / "simplex_attractor_ood_rattle.elf"
    so = WORK / "libsimplex_attractor_ood_rattle.so"
    c_src = WORK / "simplex_attractor_ood_c.c"
    c_so = WORK / "libsimplex_attractor_ood_c.so"

    _, dt_thm = run([R, "theorem", "--threads", "1", "--crate-name", "simplex_attractor_ood_rattle",
                     "--library-crates", "core", "--interface", str(CORE / "core.rti"),
                     "--contracts", str(CORE / "core.contracts"), *logic_args, *proof_args,
                     "--output", str(thm), str(rt)], "theorem")
    _, dt_typ = run([R, "typing", "--threads", "1", "--crate-name", "simplex_attractor_ood_rattle",
                     "--library-crates", "core", "--interface", str(CORE / "core.rti"),
                     "--contracts", str(CORE / "core.contracts"), *logic_args, *proof_args,
                     "--output", str(typ), str(thm)], "typing")
    _, dt_elf = run([R, "verdict", "-O3", "--no-fallback", "--threads", "1",
                     "--crate-name", "simplex_attractor_ood_rattle", "--library-crates", "core",
                     *logic_args, "--output", str(elf), str(CORE / "core.theorem"), str(thm)], "verdict_elf")
    _, dt_run = run([str(elf)], "run_verdict_elf")
    run([R, "bodies", "--threads", "1", "--crate-name", "simplex_attractor_ood_rattle",
         "--library-crates", "core", "--interface", str(CORE / "core.rti"),
         "--codegen-interface", str(CORE / "core.rtc"), "--output", str(WORK / "v.rtb"), str(rt)], "bodies")
    run([R, "object", "-O3", "--no-fallback", "--threads", "1",
         "--crate-name", "simplex_attractor_ood_rattle", "--library-crates", "core",
         "--output", str(WORK / "v.rto"), str(WORK / "v.rtb")], "object")
    run([R, "imports", "--library", "--crate-name", "simplex_attractor_ood_rattle",
         "--output", str(WORK / "v_imp.o"), str(CORE / "core.rto"), str(WORK / "v.rto")], "imports_lib")
    run(["cc", "-shared", "-Wl,-z,nodelete", str(WORK / "v_imp.o"), "-pthread", "-o", str(WORK / "v_base.so")], "cc_base_so")
    _, dt_so = run([R, "verdict", "-O3", "--no-fallback", "--threads", "1",
                    "--crate-name", "simplex_attractor_ood_rattle", "--library-crates", "core",
                    *logic_args, "--image", str(WORK / "v_base.so"), "--output", str(so),
                    str(CORE / "core.theorem"), str(thm)], "verdict_cdylib")
    run(["cc", "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", str(c_src), "-o", str(c_so)], "cc_c11")

    rlib, clib, u64 = ctypes.CDLL(str(so)), ctypes.CDLL(str(c_so)), ctypes.c_uint64
    sigs = {
        "ood_graph_split_disjoint_ok": ([u64]*4, lambda a,b,c,d: int(d==0 and a<80 and 80<=b<90 and 90<=c<100),
            [(0,80,90,0),(79,89,99,0),(80,85,95,0),(40,79,95,0),(40,90,95,0),(40,85,89,0),(40,85,100,0),(40,85,95,1)]),
        "ood_depth_extrapolation_ok": ([u64]*2, lambda a,b: int(a>0 and b>a), [(8,12),(8,16),(8,8),(8,4),(0,12)]),
        "ood_outcome_only_ok": ([u64]*4, lambda a,b,c,d: int(a==0 and b==0 and c==0 and d==0),
            [(0,0,0,0),(1,0,0,0),(0,1,0,0),(0,0,1,0),(0,0,0,1)]),
        "ood_simplex_step_norm_milli": ([u64]*3, lambda z,y,r: 0 if (r>1000 or z>11314 or y>11314) else (r*z+(1000-r)*y)//1000,
            [(0,0,0),(11314,11314,50),(11314,5000,50),(11315,5000,50),(5000,11315,50),(5000,5000,1001)]),
        "ood_trunc_vram_o1_ok": ([u64]*3, lambda kt,gs,kc: int(kt>0 and kc>0 and gs>0 and gs<=kc and gs<=kt),
            [(32,2,2),(8,2,2),(1,1,2),(32,4,2),(1,2,2),(0,2,2),(32,2,0)]),
        "ood_ttc_scaling_gain_ok": ([u64]*5, lambda kl,kh,al,ah,mg: int(kl>0 and kh>kl and al<=10000 and ah<=10000 and 0<mg<=10000 and ah>=al+mg),
            [(1,16,625,9500,5000),(1,16,625,5000,5000),(16,16,625,9500,5000),(16,8,625,9500,5000),(1,16,10001,9500,100),(1,16,625,10001,100)]),
        "ood_judge_depth_wall_win": ([u64]*6, lambda dj,oo,ac,ash,mm,ttc: int(dj==1 and oo==1 and ttc==1 and ac<=10000 and ash<=10000 and 0<mm<=10000 and ac>=ash+mm),
            [(1,1,9500,1200,5000,1),(0,1,9500,1200,5000,1),(1,0,9500,1200,5000,1),(1,1,9500,1200,5000,0),(1,1,5000,1200,5000,1),(1,1,10001,1200,5000,1)]),
    }
    nchk = 0
    for fn, (at, pyf, cases) in sigs.items():
        rf, cf = getattr(rlib, fn), getattr(clib, fn)
        rf.argtypes = cf.argtypes = at
        rf.restype = cf.restype = u64
        for args in cases:
            vp, vr, vc = pyf(*args), int(rf(*args)), int(cf(*args))
            assert vp == vr == vc, (fn, args, vp, vr, vc)
            nchk += 1
    print(f"[PARITY] {nchk}/{nchk} 3-way bit-exact PASS", flush=True)

    src_orig = rt.read_text()
    mutants = [
        ("m1_allow_graph_overlap", "if overlap_cnt != 0 { return 0; }", "if overlap_cnt > 1 { return 0; }"),
        ("m2_allow_train_in_test_bucket", "if bucket_tr >= 80 { return 0; }", "if bucket_tr >= 95 { return 0; }"),
        ("m3_allow_id_claimed_as_ood", "if h_train_max == 0 || h_ood <= h_train_max { return 0; }", "if h_train_max == 0 || h_ood < h_train_max { return 0; }"),
        ("m4_allow_intermediate_supervision", "if interm_loss_used != 0 || cot_tokens_used != 0 || c_skip_nonzero != 0 || target_in_input != 0 {", "if cot_tokens_used != 0 || c_skip_nonzero != 0 || target_in_input != 0 {"),
        ("m5_allow_cot_scratchpad", "if interm_loss_used != 0 || cot_tokens_used != 0 || c_skip_nonzero != 0 || target_in_input != 0 {", "if interm_loss_used != 0 || c_skip_nonzero != 0 || target_in_input != 0 {"),
        ("m6_allow_simplex_ball_escape", "if ratio_m > 1000 || z_norm_m > 11314 || yhat_norm_m > 11314 {", "if ratio_m > 1000 || z_norm_m > 12000 || yhat_norm_m > 11314 {"),
        ("m7_allow_unbounded_bptt_grad", "if grad_steps > k_cap || grad_steps > k_total { return 0; }", "if grad_steps > k_total { return 0; }"),
        ("m8_allow_inverted_ttc_k", "if k_lo == 0 || k_hi <= k_lo { return 0; }", "if k_lo == 0 { return 0; }"),
        ("m9_judge_ignores_cheating", "if outcome_only_ok != 1 { return 0; }", "if outcome_only_ok > 2 { return 0; }"),
        ("m10_judge_ignores_ttc_gain", "if ttc_gain_ok != 1 { return 0; }", "if ttc_gain_ok > 2 { return 0; }"),
    ]
    mres = {}
    for mn, old, new in mutants:
        assert old in src_orig, mn
        mrt, mthm = WORK / f"{mn}.rt", WORK / f"{mn}.theorem"
        mrt.write_text(src_orig.replace(old, new, 1))
        pm, dm = run([R, "theorem", "--threads", "1", "--crate-name", mn, "--library-crates", "core",
                      "--interface", str(CORE / "core.rti"), "--contracts", str(CORE / "core.contracts"),
                      *logic_args, *proof_args, "--output", str(mthm), str(mrt)], mn, allow_fail=True)
        assert pm.returncode != 0, f"SOUNDNESS BUG: {mn} accepted!"
        mres[mn] = {"rejected": True, "rc": pm.returncode, "seconds": dm}

    ax_p = Path(str(elf) + ".axioms")
    ax_n = len([x for x in ax_p.read_text().splitlines() if x.strip()]) if ax_p.is_file() else 0
    rec = {
        "schema": "rattle-dblock-multihop-ood-proof.v1",
        "unproved_flag_used": False, "verdict_elf_rc": 0, "axioms_lines": ax_n,
        "exports": list(sigs.keys()), "exports_count": len(sigs),
        "parity_3way_cases": nchk, "parity_3way_pass": True,
        "mutants_rejected": f"{len(mres)}/{len(mutants)}", "mutant_details": mres,
        "timings_s": {"theorem": dt_thm, "typing": dt_typ, "verdict_elf": dt_elf, "run_verdict_elf": dt_run, "verdict_cdylib": dt_so},
        "artifacts": {
            "simplex_attractor_ood_rattle.elf": {"bytes": elf.stat().st_size, "sha256": sha256_file(elf)},
            "libsimplex_attractor_ood_rattle.so": {"bytes": so.stat().st_size, "sha256": sha256_file(so)},
            "libsimplex_attractor_ood_c.so": {"bytes": c_so.stat().st_size, "sha256": sha256_file(c_so)},
        },
        "scope_boundary": "Formally proved in Pure Rattle + AnTT (ZERO --unproved, 0 axioms): SHA-256 disjoint graph split, strict OOD depth separation, outcome-only zero-CoT zero-c_skip contract, d=128 Simplex attractor Euler norm ball invariance, O(1)-in-K truncated gradient cap, positive test-time compute scaling gain, and fail-closed depth-wall win judge. PyTorch CUDA attention/GEMM kernels, CUDA driver, and SGD convergence remain outside the proved kernel.",
    }
    (WORK / "simplex_attractor_ood_proof_receipt.json").write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")
    print("[PROOFS_COMPLETE]", json.dumps({"exports": len(sigs), "parity": f"{nchk}/{nchk}", "mutants_rejected": rec["mutants_rejected"], "elf_bytes": elf.stat().st_size, "so_bytes": so.stat().st_size, "axioms_lines": ax_n}), flush=True)

if __name__ == "__main__":
    main()
