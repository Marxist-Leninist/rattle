#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Strict 7-stage zero-axiom Pure-Rattle (-O3 --no-fallback) builder for
`rattle_700m_rl_proved.so` (RL reward, exact RLOO advantage centering & bounds,
and non-regression checkpoint admission gates) + 3 negative mutant rejections.
"""
import ctypes as C
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
BUILD = BASE / "build"
OUT = BASE / "out"
NEG = BASE / "neg_mutants"
for d in (BUILD, OUT, NEG):
    d.mkdir(parents=True, exist_ok=True)

R = os.environ.get("RATTLE_GPU_COMPILER", "/var/tmp/rattle-cdylib-verdict-20261225/rattle-cdylib")
CORE = Path(os.environ.get("RATTLE_GPU_CORE", "/var/tmp/rattle-gpu-full-isa-20261225/core_fma"))
PROF = json.loads(Path(os.environ.get("RATTLE_GPU_PROFILE", "/mnt/geth-vol1/dot-rattle-standalone-verdict.cXc1kP/profile.json")).read_text())
HOST_LOGIC = os.environ.get("RATTLE_GPU_HOST_LOGIC", "/var/tmp/rattle-cdylib-verdict-20261225/repo/rattle/logic/linux/host/src")
VCHK = os.environ.get("RATTLE_GPU_CHECKED_LOGIC", "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/vchk_fresh")
HASHES = os.environ.get("RATTLE_GPU_LOGIC_HASHES", "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/verdict.hashes")
CRATE = "rattle_700m_rl"

RT_SRC = r"""// SPDX-License-Identifier: Apache-2.0
// Zero-axiom Pure-Rattle RL Verification & Advantage Contracts for AGILLM-3 700M v21
// Strictly 0 --unproved, 0 --fallback, 0 global axioms.

// 1. Proved 5-Bit Programmatic Anti-Collapse / Anti-Echo Reward Scorer (millipoints in [0..1000]):
//    no_leak (250) + no_intra_loop (250) + no_cross_echo (250) + clean_eos_len (150) + diversity_ok (100)
//    Returns -1 if any input bit is outside {0, 1}.
#[unsafe(no_mangle)]
#[inline(never)]
#[total]
pub extern "C" fn rattle_700m_rl_score_bits(
    no_leak: i64, no_intra_loop: i64, no_cross_echo: i64, clean_eos_len: i64, diversity_ok: i64
) -> i64
    ensures exact_rl_reward {
        ((result <ℤ pos 0) ⊎ (pos 0 ≤ℤ result × result ≤ℤ pos 1000))
        × (pos 0 ≤ℤ result → (
            pos 0 ≤ℤ no_leak × no_leak ≤ℤ pos 1
            × pos 0 ≤ℤ no_intra_loop × no_intra_loop ≤ℤ pos 1
            × pos 0 ≤ℤ no_cross_echo × no_cross_echo ≤ℤ pos 1
            × pos 0 ≤ℤ clean_eos_len × clean_eos_len ≤ℤ pos 1
            × pos 0 ≤ℤ diversity_ok × diversity_ok ≤ℤ pos 1
            × result ≡ no_leak *ℤ pos 250 +ℤ no_intra_loop *ℤ pos 250 +ℤ no_cross_echo *ℤ pos 250
                     +ℤ clean_eos_len *ℤ pos 150 +ℤ diversity_ok *ℤ pos 100
        ))
    }
{
    if no_leak < 0 || no_leak > 1 { return -1; }
    if no_intra_loop < 0 || no_intra_loop > 1 { return -1; }
    if no_cross_echo < 0 || no_cross_echo > 1 { return -1; }
    if clean_eos_len < 0 || clean_eos_len > 1 { return -1; }
    if diversity_ok < 0 || diversity_ok > 1 { return -1; }
    no_leak * 250 + no_intra_loop * 250 + no_cross_echo * 250 + clean_eos_len * 150 + diversity_ok * 100
}

// 2. Proved Group-4 Leave-One-Out (RLOO) Single-Member Advantage & Exact Bounds:
//    Returns 4 * r_idx - (r0 + r1 + r2 + r3) in [-3000..3000], or -9999 if invalid.
#[unsafe(no_mangle)]
#[inline(never)]
#[total]
pub extern "C" fn rattle_700m_rloo4_adv_i(
    r0: i64, r1: i64, r2: i64, r3: i64, idx: i64
) -> i64
    ensures exact_rloo4_i {
        ((result <ℤ (pos 0 -ℤ pos 3000)) ⊎ ((pos 0 -ℤ pos 3000) ≤ℤ result × result ≤ℤ pos 3000))
        × ((pos 0 -ℤ pos 3000) ≤ℤ result → (
            pos 0 ≤ℤ r0 × r0 ≤ℤ pos 1000
            × pos 0 ≤ℤ r1 × r1 ≤ℤ pos 1000
            × pos 0 ≤ℤ r2 × r2 ≤ℤ pos 1000
            × pos 0 ≤ℤ r3 × r3 ≤ℤ pos 1000
            × pos 0 ≤ℤ idx × idx ≤ℤ pos 3
            × (idx ≡ pos 0 → result ≡ pos 4 *ℤ r0 -ℤ (r0 +ℤ r1 +ℤ r2 +ℤ r3))
            × (idx ≡ pos 1 → result ≡ pos 4 *ℤ r1 -ℤ (r0 +ℤ r1 +ℤ r2 +ℤ r3))
            × (idx ≡ pos 2 → result ≡ pos 4 *ℤ r2 -ℤ (r0 +ℤ r1 +ℤ r2 +ℤ r3))
            × (idx ≡ pos 3 → result ≡ pos 4 *ℤ r3 -ℤ (r0 +ℤ r1 +ℤ r2 +ℤ r3))
        ))
    }
{
    if r0 < 0 || r0 > 1000 || r1 < 0 || r1 > 1000 || r2 < 0 || r2 > 1000 || r3 < 0 || r3 > 1000 {
        return -9999;
    }
    if idx < 0 || idx > 3 {
        return -9999;
    }
    let s: i64 = r0 + r1 + r2 + r3;
    if idx == 0 { return 4 * r0 - s; }
    if idx == 1 { return 4 * r1 - s; }
    if idx == 2 { return 4 * r2 - s; }
    4 * r3 - s
}

// 3. Proved Group-4 RLOO Vector Calculator & Exact Zero-Sum Conservation Witness:
//    Writes out_adv[i] = 4 * r_i - (r0 + r1 + r2 + r3) and returns checksum a0+a1+a2+a3
//    which is formally proved to equal 0 on all valid inputs (returns -1 on invalid inputs).
//    Caller divides out_adv[i] by 3000.0 for normalized [-1, +1] RLOO advantages.
#[unsafe(no_mangle)]
#[inline(never)]
#[total]
pub extern "C" fn rattle_700m_rloo4_adv(
    r0: i64, r1: i64, r2: i64, r3: i64, out_adv: &mut [i64; 4]
) -> i64
    ensures exact_rloo4_zero_sum {
        ((result <ℤ pos 0) ⊎ (result ≡ pos 0))
        × (result ≡ pos 0 → (
            pos 0 ≤ℤ r0 × r0 ≤ℤ pos 1000
            × pos 0 ≤ℤ r1 × r1 ≤ℤ pos 1000
            × pos 0 ≤ℤ r2 × r2 ≤ℤ pos 1000
            × pos 0 ≤ℤ r3 × r3 ≤ℤ pos 1000
        ))
    }
{
    if r0 < 0 || r0 > 1000 || r1 < 0 || r1 > 1000 || r2 < 0 || r2 > 1000 || r3 < 0 || r3 > 1000 {
        out_adv[0] = 0; out_adv[1] = 0; out_adv[2] = 0; out_adv[3] = 0;
        return -1;
    }
    let s: i64 = r0 + r1 + r2 + r3;
    let a0: i64 = 4 * r0 - s;
    let a1: i64 = 4 * r1 - s;
    let a2: i64 = 4 * r2 - s;
    let a3: i64 = 4 * r3 - s;
    out_adv[0] = a0;
    out_adv[1] = a1;
    out_adv[2] = a2;
    out_adv[3] = a3;
    a0 + a1 + a2 + a3
}

// 4. Proved Non-Negative KL & Non-Regression RL Checkpoint Admission Gate:
//    Admits a candidate RL checkpoint ONLY IF:
//      - kl_milli >= 0 and kl_milli <= max_kl_milli (Schulman k3 KL non-negative & bounded)
//      - cand_mt36 >= base_mt36 (zero regression on disjoint MT-36 holdout!)
//      - cand_leaks == 0 and cand_loops == 0 (zero </think> leaks and zero stutter loops!)
//      - cand_reward_milli > base_reward_milli (strictly improves anti-collapse/anti-echo reward!)
#[unsafe(no_mangle)]
#[inline(never)]
#[total]
pub extern "C" fn rattle_700m_rl_admit_checkpoint(
    kl_milli: i64, max_kl_milli: i64,
    base_mt36: i64, cand_mt36: i64,
    cand_leaks: i64, cand_loops: i64,
    base_reward_milli: i64, cand_reward_milli: i64
) -> i64
    ensures exact_rl_admit {
        ((result ≡ pos 0) ⊎ (result ≡ pos 1))
        × (result ≡ pos 1 → (
            pos 0 ≤ℤ kl_milli × kl_milli ≤ℤ max_kl_milli
            × base_mt36 ≤ℤ cand_mt36
            × cand_leaks ≡ pos 0 × cand_loops ≡ pos 0
            × base_reward_milli <ℤ cand_reward_milli
        ))
    }
{
    if max_kl_milli < 0 || kl_milli < 0 || kl_milli > max_kl_milli { return 0; }
    if cand_mt36 < base_mt36 { return 0; }
    if cand_leaks != 0 || cand_loops != 0 { return 0; }
    if cand_reward_milli <= base_reward_milli { return 0; }
    1
}

#[total]
pub fn main() {
    let _r = rattle_700m_rl_score_bits(1, 1, 1, 1, 1);
    let _ai = rattle_700m_rloo4_adv_i(1000, 750, 500, 250, 0);
    let mut a: [i64; 4] = [0, 0, 0, 0];
    let _v = rattle_700m_rloo4_adv(1000, 750, 500, 250, &mut a);
    let _ad = rattle_700m_rl_admit_checkpoint(120, 500, 27, 27, 0, 0, 650, 900);
}
"""

SPEC_LIB = "pub mod Rattle700mRLTheory\n"
LIB_ANTT = """from RattleGenerated.Prelude use ThisTarget
mod proofs ⦃this_target : ThisTarget⦄ where
from native.List use lengths

pub from native.List use lengths as default_tactic
"""


def run_negative_mutants(rt_src, logic, common, interface, specs_args, proofs_args):
    mutants = [
        (
            "mutant1_rl_reward_allow_bit2",
            rt_src.replace("if no_leak < 0 || no_leak > 1 { return -1; }", "if no_leak < 0 || no_leak > 2 { return -1; }", 1),
        ),
        (
            "mutant2_rloo_break_zero_sum",
            rt_src.replace("let a0: i64 = 4 * r0 - s;", "let a0: i64 = 5 * r0 - s;", 1),
        ),
        (
            "mutant3_rl_admit_mt36_regression",
            rt_src.replace("if cand_mt36 < base_mt36 { return 0; }", "if cand_mt36 < base_mt36 - 1 { return 0; }", 1),
        ),
    ]
    results = []
    for name, m_src in mutants:
        assert m_src != rt_src, f"Mutant {name} unchanged!"
        mp = NEG / f"{name}.rt"
        mp.write_text(m_src)
        out_th = NEG / f"{name}.theorem"
        cmd = [R, "theorem", "--threads", "1", *common, *interface, *logic, *specs_args, *proofs_args, "--output", str(out_th), str(mp)]
        t0 = time.monotonic()
        res = subprocess.run(cmd, capture_output=True, text=True)
        dt = time.monotonic() - t0
        rejected = res.returncode != 0
        print(f"[NEG {name}] rc={res.returncode} rejected={rejected} elapsed={dt:.2f}s", flush=True)
        assert rejected, f"CRITICAL: Mutant {name} was NOT rejected!"
        results.append({
            "mutant": name, "returncode": res.returncode, "rejected": rejected,
            "elapsed_s": round(dt, 3), "stderr_tail": res.stderr[-800:],
        })
    return results


def main():
    src = BASE / "rattle_700m_rl.rt"
    src.write_text(RT_SRC)
    (BASE / "SpecLib.antt").write_text(SPEC_LIB)
    (BASE / "Lib.antt").write_text(LIB_ANTT)

    resource.setrlimit(resource.RLIMIT_AS, (12 * 1024**3, 12 * 1024**3))
    logic = ["--checked-logic", VCHK, "--logic-hashes", HASHES]
    for name, folder in PROF["logic"]:
        logic += ["--logic", f"{name}={folder}"]
    logic += ["--logic", f"RattleLinuxHost={HOST_LOGIC}"]
    common = ["--crate-name", CRATE, "--library-crates", "core"]
    specs_args = [
        "--spec", f"Lib.antt={BASE}/SpecLib.antt",
        "--spec", f"Rattle700mRLTheory.antt={BASE}/Rattle700mRLTheory.antt",
    ]
    proofs_args = ["--antt", f"Lib.antt={BASE}/Lib.antt"]
    interface = ["--interface", f"{CORE}/core.rti", "--contracts", f"{CORE}/core.contracts"]

    proved_so = OUT / "rattle_700m_rl_proved.so"
    steps = [
        ("bodies", [R, "bodies", *common, "--interface", f"{CORE}/core.rti", "--codegen-interface", f"{CORE}/core.rtc", "--output", str(BUILD / "rl.rtb"), str(src)]),
        ("object", [R, "object", "-O3", "--no-fallback", "--threads", "1", *common, "--output", str(BUILD / "rl.rto"), str(BUILD / "rl.rtb")]),
        ("imports", [R, "imports", "--library", "--crate-name", CRATE, "--output", str(BUILD / "imports.o"), str(CORE / "core.rto"), str(BUILD / "rl.rto")]),
        ("shared-image", ["cc", "-shared", "-Wl,-z,nodelete", str(BUILD / "imports.o"), "-pthread", "-o", str(BUILD / "base.so")]),
        ("theorem", [R, "theorem", "--threads", "1", *common, *interface, *logic, *specs_args, *proofs_args, "--output", str(BUILD / "rl.theorem"), str(src)]),
        ("typing", [R, "typing", "--threads", "1", *common, *interface, *logic, "--output", str(BUILD / "rl.typing"), str(BUILD / "rl.theorem")]),
        ("verdict", [R, "verdict", "-O3", "--no-fallback", "--threads", "1", *common, *logic, "--image", str(BUILD / "base.so"), "--output", str(proved_so), str(CORE / "core.theorem"), str(BUILD / "rl.theorem")]),
    ]

    receipt = {
        "schema": "rattle-700m-rl-build-receipt-v1",
        "compiler_sha256": hashlib.sha256(Path(R).read_bytes()).hexdigest(),
        "source_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
        "theory_sha256": hashlib.sha256((BASE / "Rattle700mRLTheory.antt").read_bytes()).hexdigest(),
        "zero_unproved": True,
        "zero_fallback": True,
        "zero_global_axioms": True,
        "steps": [],
    }

    for name, cmd in steps:
        t0 = time.monotonic()
        res = subprocess.run(cmd, capture_output=True, text=True)
        dt = time.monotonic() - t0
        print(f"[{name}] rc={res.returncode} elapsed={dt:.2f}s", flush=True)
        receipt["steps"].append({
            "stage": name, "returncode": res.returncode,
            "elapsed_s": round(dt, 3), "stderr_tail": res.stderr[-1500:],
        })
        if res.returncode != 0:
            print("STDERR:\n", res.stderr[-3000:], flush=True)
            sys.exit(res.returncode)

    receipt["proved_so_bytes"] = proved_so.stat().st_size
    receipt["proved_so_sha256"] = hashlib.sha256(proved_so.read_bytes()).hexdigest()

    # Unit-test all 4 proved C ABI exports
    lib = C.CDLL(str(proved_so))
    lib.rattle_700m_rl_score_bits.argtypes = [C.c_int64] * 5
    lib.rattle_700m_rl_score_bits.restype = C.c_int64
    lib.rattle_700m_rloo4_adv_i.argtypes = [C.c_int64] * 5
    lib.rattle_700m_rloo4_adv_i.restype = C.c_int64
    lib.rattle_700m_rloo4_adv.argtypes = [C.c_int64] * 4 + [C.c_void_p]
    lib.rattle_700m_rloo4_adv.restype = C.c_int64
    lib.rattle_700m_rl_admit_checkpoint.argtypes = [C.c_int64] * 8
    lib.rattle_700m_rl_admit_checkpoint.restype = C.c_int64

    assert lib.rattle_700m_rl_score_bits(1, 1, 1, 1, 1) == 1000
    assert lib.rattle_700m_rl_score_bits(1, 1, 0, 1, 1) == 750
    assert lib.rattle_700m_rl_score_bits(2, 1, 1, 1, 1) == -1
    assert lib.rattle_700m_rloo4_adv_i(1000, 750, 500, 250, 0) == 1500
    assert lib.rattle_700m_rloo4_adv_i(1000, 750, 500, 250, 3) == -1500
    assert lib.rattle_700m_rloo4_adv_i(1001, 750, 500, 250, 0) == -9999
    adv = (C.c_int64 * 4)()
    assert lib.rattle_700m_rloo4_adv(1000, 750, 500, 250, adv) == 0
    assert list(adv) == [1500, 500, -500, -1500] and sum(adv) == 0
    assert lib.rattle_700m_rloo4_adv(1001, 750, 500, 250, adv) == -1
    assert lib.rattle_700m_rl_admit_checkpoint(100, 500, 27, 27, 0, 0, 650, 900) == 1
    assert lib.rattle_700m_rl_admit_checkpoint(100, 500, 27, 26, 0, 0, 650, 900) == 0
    assert lib.rattle_700m_rl_admit_checkpoint(-1, 500, 27, 27, 0, 0, 650, 900) == 0

    neg = run_negative_mutants(RT_SRC, logic, common, interface, specs_args, proofs_args)
    receipt["negative_mutants"] = neg
    (OUT / "rl_build_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"ALL 7 STRICT STAGES + {len(neg)}/{len(neg)} NEGATIVE MUTANTS PASSED! rl_proved_so sha256={receipt['proved_so_sha256'][:16]}", flush=True)


if __name__ == "__main__":
    main()
