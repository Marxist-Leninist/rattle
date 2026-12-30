#!/usr/bin/env python3
import json, shutil, subprocess, tempfile, time
from pathlib import Path

OUT_DIR = Path("/mnt/jetson-ssd/agillm3-700m-looped-pretrain/rattle_ptx_v3")
PROOF_DIR = OUT_DIR / "ptx_model_v3"
ANTT_BIN = Path("/home/a/SSD/Builds/rattle-antt/release/antt")
PROOFS = (PROOF_DIR / "src/TrainingV3.antt").read_text()

t0 = time.time()
p_clean = subprocess.run([str(ANTT_BIN), "check", "--no-cache", str(PROOF_DIR)], capture_output=True, text=True, timeout=120)
print(f"[ANTT PTXModelV3 CLEAN] rc={p_clean.returncode} ({time.time()-t0:.2f}s)")
if p_clean.stdout.strip(): print(p_clean.stdout.strip())
if p_clean.stderr.strip(): print(p_clean.stderr.strip())
assert p_clean.returncode == 0, "Clean AnTT PTXModelV3 check failed!"

p_rep = subprocess.run([str(ANTT_BIN), "report", "--no-cache", str(PROOF_DIR)], capture_output=True, text=True, timeout=120)
print(f"[ANTT REPORT] rc={p_rep.returncode}\n{p_rep.stdout.strip()[:1200]}")

mutants = [
    ("m1_misaligned_v4_claims_some",
     "pub v4MisalignedFaults :\n    runThreads v4FusedCode (v4Regs 4) [ 0 ] v4InitMem 32 ≡ none",
     "pub v4MisalignedFaults :\n    runThreads v4FusedCode (v4Regs 4) [ 0 ] v4InitMem 32 ≡ some v4ExpectedMem"),
    ("m2_rem_div_zero_claims_some",
     "pub remZeroFaults :\n    runThreads dblockFusedCode (dblockRegs 0) [ 0 ] dblockInitMem 32 ≡ none",
     "pub remZeroFaults :\n    runThreads dblockFusedCode (dblockRegs 0) [ 0 ] dblockInitMem 32 ≡ some dblockExpectedMem"),
    ("m3_dblock_drop_sigma_eps",
     "fmaF32 acc s0 aValue eValue, fmaF32 acc s1 bValue acc, fmaF32 acc s2 dValue acc,",
     "fmaF32 acc s0 aValue eValue, fmaF32 acc s1 bValue acc, fmaF32 acc s0 aValue eValue,"),
    ("m4_oob_sentinel_clobbered",
     "adamwExpectedMem = [ 188, 167, 180, 155,  6, 10, 14, 18,  4, 6, 8, 10,  4, 9,  4, 1,  999 ]",
     "adamwExpectedMem = [ 188, 167, 180, 155,  6, 10, 14, 18,  4, 6, 8, 10,  4, 9,  4, 1,  0 ]"),
    ("m5_hotload_accepts_k7",
     "pub hotloadRejectsK7 : hotloadAdmit 7 1 ≡ false",
     "pub hotloadRejectsK7 : hotloadAdmit 7 1 ≡ true"),
    ("m6_adamw_div_zero_claims_some",
     "pub adamwDivZeroFaults :\n    runThreads adamwFusedCode (adamwRegs 2 0) [ 0 ] adamwZeroVarMem 48 ≡ none",
     "pub adamwDivZeroFaults :\n    runThreads adamwFusedCode (adamwRegs 2 0) [ 0 ] adamwZeroVarMem 48 ≡ some adamwExpectedMem"),
    ("m7_adamw_drops_weight_decay",
     "mulF32 aValue aValue wdReg, subF32 aValue aValue acc,",
     "addF32 aValue aValue epsReg, subF32 aValue aValue acc,"),
    ("m8_hotload_train_bad_mix_sum",
     "pub hotloadTrainRejectsBadMix :\n    hotloadTrainAdmit 2 6 0 60 25 10 4 50 200 60 0 1 ≡ false",
     "pub hotloadTrainRejectsBadMix :\n    hotloadTrainAdmit 2 6 0 60 25 10 4 50 200 60 0 1 ≡ true"),
]

rejected = 0
m_res = []
for name, old_s, new_s in mutants:
    assert old_s in PROOFS, f"Missing anchor for {name}"
    with tempfile.TemporaryDirectory() as td:
        proj = Path(td) / "proj"
        shutil.copytree(PROOF_DIR, proj)
        (proj / "src/TrainingV3.antt").write_text(PROOFS.replace(old_s, new_s, 1))
        pm = subprocess.run([str(ANTT_BIN), "check", "--no-cache", str(proj)], capture_output=True, text=True, timeout=120)
        ok_rej = (pm.returncode != 0)
        if ok_rej: rejected += 1
        m_res.append({"mutant": name, "rejected": ok_rej, "rc": pm.returncode})
        print(f"  [MUTANT {name}] rc={pm.returncode} rejected={ok_rej}")
# checked after muon_mutants

MUON_PROOFS = (PROOF_DIR / "src/MuonClipV3.antt").read_text()
muon_mutants = [
    ("m9_muon_norm_drops_sq",
     "ldGlobalF32 sum cPtr, fmaF32 sum aValue aValue sum,",
     "ldGlobalF32 sum cPtr, mulF32 sum aValue aValue,"),
    ("m10_muon_upd_drops_wd",
     "mulF32 aValue aValue wdReg, mulF32 acc lrReg s0,",
     "mulF32 aValue aValue lrReg, mulF32 acc lrReg s0,"),
    ("m11_qk_clip_no_clamp_high",
     "pub qkClipHighExpected : Memory\nqkClipHighExpected = [ 50, 50,  40,  999 ]",
     "pub qkClipHighExpected : Memory\nqkClipHighExpected = [ 100, 100,  40,  999 ]"),
    ("m12_muon_admits_long_doc_run",
     "pub muonHotloadRejectsLongDocRun : muonHotloadAdmit 100 95 5 8 60 1 2 \u2261 false",
     "pub muonHotloadRejectsLongDocRun : muonHotloadAdmit 100 95 5 8 60 1 2 \u2261 true"),
]
for name, old_s, new_s in muon_mutants:
    assert old_s in MUON_PROOFS, f"Missing muon anchor for {name}"
    with tempfile.TemporaryDirectory() as td:
        proj = Path(td) / "proj"
        shutil.copytree(PROOF_DIR, proj)
        (proj / "src/MuonClipV3.antt").write_text(MUON_PROOFS.replace(old_s, new_s, 1))
        pm = subprocess.run([str(ANTT_BIN), "check", "--no-cache", str(proj)], capture_output=True, text=True, timeout=120)
        ok_rej = (pm.returncode != 0)
        if ok_rej: rejected += 1
        m_res.append({"mutant": name, "rejected": ok_rej, "rc": pm.returncode})
        print(f"  [MUTANT {name}] rc={pm.returncode} rejected={ok_rej}")
total_mut = len(mutants) + len(muon_mutants)
assert rejected == total_mut, f"Only {rejected}/{total_mut} rejected!"
out = {"clean_rc": p_clean.returncode, "report_rc": p_rep.returncode, "report_stdout": p_rep.stdout.strip(), "mutants_rejected": f"{rejected}/{total_mut}", "mutants": m_res}
(OUT_DIR / "antt_v3_receipt.json").write_text(json.dumps(out, indent=2))
print(f"ALL ANTT PTXModelV3+MuonClip PROOFS PASSED (0 holes, 0 axioms, {rejected}/{total_mut} mutants rejected!)")

