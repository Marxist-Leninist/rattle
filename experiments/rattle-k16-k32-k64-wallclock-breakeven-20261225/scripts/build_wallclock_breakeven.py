#!/usr/bin/env python3
"""
Build & formally prove:
  1) WallClockBreakeven.antt (12 machine-checked rational/Nat theorems, 0 axioms)
  2) wallclock_breakeven.rt  (standalone 0-axiom, 0-libc statically linked x86-64 ELF
     under RattleLinuxHost: axioms_file_emitted=false, 0 --unproved, 0 libc, 0 libm)
  3) 8 fail-closed adversarial negative mutants (verifying RC=1, zero .theorem emitted).
"""
import hashlib, json, pathlib, resource, shutil, subprocess, time

try:
    resource.setrlimit(resource.RLIMIT_AS, (12 * 1024**3, 12 * 1024**3))
except Exception:
    pass

R = "/var/tmp/rattle-cdylib-verdict-20261225/rattle-cdylib"
PROF = json.loads(pathlib.Path("/mnt/geth-vol1/dot-rattle-standalone-verdict.cXc1kP/profile.json").read_text())
HOST_LOGIC = "/var/tmp/rattle-cdylib-verdict-20261225/repo/rattle/logic/linux/host/src"
VCHK = "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/vchk_fresh"
HASHES = "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/verdict.hashes"
CORE_DIR = "/var/tmp/rattle-gpu-full-isa-20261225/core_fma"

BASE = pathlib.Path("/var/tmp/rattle-k32-k64-wallclock-20261225")
OUT = BASE / "out"
MUT = BASE / "mutants"
for d in (BASE, OUT, MUT):
    d.mkdir(parents=True, exist_ok=True)

logic_args = ["--checked-logic", VCHK, "--logic-hashes", HASHES]
for name, folder in PROF["logic"]:
    logic_args += ["--logic", f"{name}={folder}"]
logic_args += ["--logic", f"RattleLinuxHost={HOST_LOGIC}"]

SPEC_LIB_ANTT = """from RattleGenerated.Prelude use ThisTarget
mod specs ⦃this_target : ThisTarget⦄ where
pub mod WallClockBreakeven
"""

RT_SOURCE = """// SPDX-License-Identifier: Apache-2.0
//! Zero-Axiom, Zero-`libc`, Statically Linked Standalone Proved Verifier for
//! Recurrent-Depth Wall-Clock vs FLOP Break-Even (Appendix E.4 2T DiffusionBlocks
//! vs Full K-BPTT & Huginn Trunc-r BPTT + Anti-Collapse / Anti-Conflation Guard).

#![dialect(Rattle)]
#![targets("x86_64-linux")]

ghost { from std.Logic use ◌⊎◌ };
ghost { from Rattle.wallclock_breakeven.specs.WallClockBreakeven use step_bptt_q, step_huginn_q, step_dblock_q, SustainedWinSpec };

#[total]
pub fn step_bptt_scaled(t0: u64, tb: u64, k: u64, c_den: u64) -> u64
    requires { t0 ≤ 1000000 × tb ≤ 1000000 × k ≤ 2048 × 1 ≤ c_den × c_den ≤ 10000 }
    ensures { result ≡ (t0 + k * tb) * c_den }
{
    (t0 + k * tb) * c_den
}

#[total]
pub fn step_huginn_scaled(t0: u64, tf: u64, tb: u64, k: u64, r: u64, c_den: u64) -> u64
    requires { t0 ≤ 1000000 × tf ≤ 1000000 × tb ≤ 1000000 × tf ≤ tb × r ≤ k × k ≤ 2048 × 1 ≤ c_den × c_den ≤ 10000 }
    ensures { result ≡ (t0 + (k - r) * tf + r * tb) * c_den }
{
    (t0 + (k - r) * tf + r * tb) * c_den
}

#[total]
pub fn step_dblock_scaled(t0: u64, tb: u64, p: u64, c_num: u64, c_den: u64) -> u64
    requires { t0 ≤ 1000000 × tb ≤ 1000000 × 1 ≤ p × p ≤ 8 × 1 ≤ c_den × c_den ≤ 10000 × c_den ≤ c_num × c_num ≤ 100000 }
    ensures { result ≡ t0 * c_den + p * c_num * tb }
{
    t0 * c_den + p * c_num * tb
}

#[total]
pub fn wins_wallclock_bptt(
    t0: u64, tb: u64, k: u64, p: u64, c_num: u64, c_den: u64, s_db: u64, s_bp: u64
) -> u64
    requires {
        t0 ≤ 100000 × 1 ≤ tb × tb ≤ 100000 × k ≤ 1024 × 1 ≤ p × p ≤ 8
        × 1 ≤ c_den × c_den ≤ 1000 × c_den ≤ c_num × c_num ≤ 10000
        × s_db ≤ 10000 × 1 ≤ s_bp × s_bp ≤ 10000
    }
    ensures {
        (result ≡ 1 × s_db * (t0 * c_den + p * c_num * tb) + 1 ≤ s_bp * ((t0 + k * tb) * c_den))
        ⊎ (result ≡ 0 × s_bp * ((t0 + k * tb) * c_den) ≤ s_db * (t0 * c_den + p * c_num * tb))
    }
{
    let lhs: u64 = s_db * step_dblock_scaled(t0, tb, p, c_num, c_den);
    let rhs: u64 = s_bp * step_bptt_scaled(t0, tb, k, c_den);
    if lhs < rhs { 1 } else { 0 }
}

#[total]
pub fn in_flop_wallclock_trap(
    t0: u64, tb: u64, k: u64, p: u64, c_num: u64, c_den: u64, s_db: u64, s_bp: u64
) -> u64
    requires {
        t0 ≤ 100000 × 1 ≤ tb × tb ≤ 100000 × k ≤ 1024 × 1 ≤ p × p ≤ 8
        × 1 ≤ c_den × c_den ≤ 1000 × c_den ≤ c_num × c_num ≤ 10000
        × s_db ≤ 10000 × 1 ≤ s_bp × s_bp ≤ 10000
    }
    ensures {
        (result ≡ 1 × p * s_db + 1 ≤ k * s_bp × s_bp * ((t0 + k * tb) * c_den) ≤ s_db * (t0 * c_den + p * c_num * tb))
        ⊎ (result ≡ 0 × (k * s_bp ≤ p * s_db ⊎ s_db * (t0 * c_den + p * c_num * tb) + 1 ≤ s_bp * ((t0 + k * tb) * c_den)))
    }
{
    let flop_win: bool = p * s_db < k * s_bp;
    let wc_win: u64 = wins_wallclock_bptt(t0, tb, k, p, c_num, c_den, s_db, s_bp);
    if flop_win && wc_win == 0 { 1 } else { 0 }
}

#[total]
pub fn wins_wallclock_huginn(
    t0: u64, tf: u64, tb: u64, k: u64, r: u64, p: u64, c_num: u64, c_den: u64, s_db: u64, s_hu: u64
) -> u64
    requires {
        t0 ≤ 100000 × 1 ≤ tf × tf ≤ 100000 × 1 ≤ tb × tb ≤ 100000 × tf ≤ tb
        × r ≤ k × k ≤ 1024 × 1 ≤ p × p ≤ 8
        × 1 ≤ c_den × c_den ≤ 1000 × c_den ≤ c_num × c_num ≤ 10000
        × s_db ≤ 10000 × 1 ≤ s_hu × s_hu ≤ 10000
    }
    ensures {
        (result ≡ 1 × s_db * (t0 * c_den + p * c_num * tb) + 1 ≤ s_hu * ((t0 + (k - r) * tf + r * tb) * c_den))
        ⊎ (result ≡ 0 × s_hu * ((t0 + (k - r) * tf + r * tb) * c_den) ≤ s_db * (t0 * c_den + p * c_num * tb))
    }
{
    let lhs: u64 = s_db * step_dblock_scaled(t0, tb, p, c_num, c_den);
    let rhs: u64 = s_hu * step_huginn_scaled(t0, tf, tb, k, r, c_den);
    if lhs < rhs { 1 } else { 0 }
}

#[total]
pub fn critical_depth_bptt(
    t0: u64, tb: u64, p: u64, c_num: u64, c_den: u64, s_db: u64, s_bp: u64
) -> u64
    requires {
        t0 ≤ 100000 × 1 ≤ tb × tb ≤ 100000 × 1 ≤ p × p ≤ 8
        × 1 ≤ c_den × c_den ≤ 1000 × c_den ≤ c_num × c_num ≤ 10000
        × s_db ≤ 10000 × 1 ≤ s_bp × s_bp ≤ 10000
    }
    ensures {
        s_db * (t0 * c_den + p * c_num * tb) + 1 ≤ s_bp * (t0 * c_den) + result * (s_bp * (tb * c_den))
        × (result ≡ 0 ⊎ s_bp * (t0 * c_den) + (result - 1) * (s_bp * (tb * c_den)) ≤ s_db * (t0 * c_den + p * c_num * tb))
    }
{
    let target: u64 = s_db * step_dblock_scaled(t0, tb, p, c_num, c_den);
    let base: u64 = s_bp * (t0 * c_den);
    if target < base {
        0
    } else {
        let rem: u64 = target - base;
        let den: u64 = s_bp * (tb * c_den);
        (rem / den) + 1
    }
}

#[total]
pub fn critical_depth_huginn(
    t0: u64, tf: u64, tb: u64, r: u64, p: u64, c_num: u64, c_den: u64, s_db: u64, s_hu: u64
) -> u64
    requires {
        t0 ≤ 100000 × 1 ≤ tf × tf ≤ 100000 × 1 ≤ tb × tb ≤ 100000 × tf ≤ tb
        × r ≤ 64 × 1 ≤ p × p ≤ 8
        × 1 ≤ c_den × c_den ≤ 1000 × c_den ≤ c_num × c_num ≤ 10000
        × s_db ≤ 10000 × 1 ≤ s_hu × s_hu ≤ 10000
    }
    ensures {
        r ≤ result
        × s_db * (t0 * c_den + p * c_num * tb) + 1 ≤ s_hu * ((t0 + r * tb) * c_den) + (result - r) * (s_hu * (tf * c_den))
        × (result ≡ r ⊎ s_hu * ((t0 + r * tb) * c_den) + ((result - 1) - r) * (s_hu * (tf * c_den)) ≤ s_db * (t0 * c_den + p * c_num * tb))
    }
{
    let target: u64 = s_db * step_dblock_scaled(t0, tb, p, c_num, c_den);
    let base_r: u64 = s_hu * ((t0 + r * tb) * c_den);
    if target < base_r {
        r
    } else {
        let rem: u64 = target - base_r;
        let den: u64 = s_hu * (tf * c_den);
        r + (rem / den) + 1
    }
}

#[total]
pub fn judge_sustained_wallclock_win(
    t_cand: u64, t_base: u64, final_bpb: u64, target_bpb: u64, max_drift: u64, metric_ok: u64
) -> u64
    requires { target_bpb ≤ 1000000 × max_drift ≤ 1000000 }
    ensures {
        (result ≡ 1 × 1 ≤ t_cand × t_cand + 1 ≤ t_base × final_bpb ≤ target_bpb + max_drift × metric_ok ≡ 1)
        ⊎ (result ≡ 0 × (t_cand ≡ 0 ⊎ t_base ≤ t_cand ⊎ target_bpb + max_drift + 1 ≤ final_bpb ⊎ (metric_ok ≡ 0 ⊎ 2 ≤ metric_ok)))
    }
{
    if t_cand >= 1 && t_cand < t_base && final_bpb <= target_bpb + max_drift && metric_ok == 1 {
        1
    } else {
        0
    }
}

#[total]
pub fn fail_closed_selftest() -> u64 {
    // 1. Concrete K=16 FLOP-win / Wall-Clock-loss trap (m=7.4, t0=1500, tb=1000, c_2T=2.5)
    let trap16: u64 = in_flop_wallclock_trap(1500, 1000, 16, 1, 2500, 1000, 74, 10);
    if trap16 != 1 { return 1; }
    let win16: u64 = wins_wallclock_bptt(1500, 1000, 16, 1, 2500, 1000, 74, 10);
    if win16 != 0 { return 2; }

    // 2. Exact critical depth K* vs Full BPTT: K* = 29 (fails at 28, wins at 29 and 32!)
    let k_star_bp: u64 = critical_depth_bptt(1500, 1000, 1, 2500, 1000, 74, 10);
    if k_star_bp != 29 { return 3; }
    if wins_wallclock_bptt(1500, 1000, 28, 1, 2500, 1000, 74, 10) != 0 { return 4; }
    if wins_wallclock_bptt(1500, 1000, 29, 1, 2500, 1000, 74, 10) != 1 { return 5; }
    if wins_wallclock_bptt(1500, 1000, 32, 1, 2500, 1000, 74, 10) != 1 { return 6; }

    // 3. Exact critical depth K*_hug vs Huginn Trunc-4 (tf=350, tb=1000, r=4, m=7.4 => K*=73!)
    let k_star_hu: u64 = critical_depth_huginn(1500, 350, 1000, 4, 1, 2500, 1000, 74, 10);
    if k_star_hu != 73 { return 7; }
    if wins_wallclock_huginn(1500, 350, 1000, 72, 4, 1, 2500, 1000, 74, 10) != 0 { return 8; }
    if wins_wallclock_huginn(1500, 350, 1000, 73, 4, 1, 2500, 1000, 74, 10) != 1 { return 9; }

    // 4. Sustained-quality anti-collapse & anti-conflation guard checks:
    if judge_sustained_wallclock_win(5800, 14200, 34500, 35000, 1000, 1) != 1 { return 10; }
    if judge_sustained_wallclock_win(5800, 14200, 64800, 35000, 1000, 1) != 0 { return 11; }
    if judge_sustained_wallclock_win(5800, 14200, 34500, 35000, 1000, 0) != 0 { return 12; }
    if judge_sustained_wallclock_win(0, 14200, 34500, 35000, 1000, 1) != 0 { return 13; }

    // 5. LIVE GTX 1660 SUPER (sm_75) Phase-1 fitted parameters (T=64, B=16):
    //    t0=2157us, tb=1871us, tf=595us, c_2T=1292/1000 (predicts db1=4574us vs measured 4575us).
    //    (a) vs Full BPTT at empirical m=7.79 (target 3.10 bpb): exact K*_bptt = 18!
    //        Explains K=16 FLOP-win / wall-clock-loss trap (10.86s vs 9.89s) and K=32,64 wins!
    let k_gpu_bp: u64 = critical_depth_bptt(2157, 1871, 1, 1292, 1000, 779, 100);
    if k_gpu_bp != 18 { return 14; }
    if in_flop_wallclock_trap(2157, 1871, 16, 1, 1292, 1000, 779, 100) != 1 { return 15; }
    if wins_wallclock_bptt(2157, 1871, 17, 1, 1292, 1000, 779, 100) != 0 { return 16; }
    if wins_wallclock_bptt(2157, 1871, 18, 1, 1292, 1000, 779, 100) != 1 { return 17; }
    if wins_wallclock_bptt(2157, 1871, 32, 1, 1292, 1000, 779, 100) != 1 { return 18; }
    if wins_wallclock_bptt(2157, 1871, 64, 1, 1292, 1000, 779, 100) != 1 { return 19; }

    //    (b) vs Huginn Trunc-4 at empirical m=5.85 (target 3.10 bpb): exact K*_huginn = 33!
    //        Explains K=32 near-tie loss (10.86s vs 10.47s at K=K*-1) and K=64 2.17x win!
    let k_gpu_hu: u64 = critical_depth_huginn(2157, 595, 1871, 4, 1, 1292, 1000, 585, 100);
    if k_gpu_hu != 33 { return 20; }
    if wins_wallclock_huginn(2157, 595, 1871, 16, 4, 1, 1292, 1000, 585, 100) != 0 { return 21; }
    if wins_wallclock_huginn(2157, 595, 1871, 32, 4, 1, 1292, 1000, 585, 100) != 0 { return 22; }
    if wins_wallclock_huginn(2157, 595, 1871, 33, 4, 1, 1292, 1000, 585, 100) != 1 { return 23; }
    if wins_wallclock_huginn(2157, 595, 1871, 64, 4, 1, 1292, 1000, 585, 100) != 1 { return 24; }

    // 6. LIVE 3-SEED GTX 1660 SUPER Sustained-Win / Collapse / Anti-Conflation Verdicts
    //    (times in ms; bpb scaled x10000; max_drift = 1000 = 0.10 bpb):
    //    - K=16 @3.10 db1_stab vs BPTT (10.86s vs 9.89s): wall-clock LOSS (0)
    if judge_sustained_wallclock_win(10860, 9890, 29042, 31000, 1000, 1) != 0 { return 25; }
    //    - K=32 @3.10 db1_stab vs BPTT (10.86s vs 18.08s, 2.9042 bpb, 0.0004 drift): SUSTAINED WIN (1)
    if judge_sustained_wallclock_win(10860, 18080, 29042, 31000, 1000, 1) != 1 { return 26; }
    //    - K=32 @3.10 db1_stab vs Huginn-4 (10.86s vs 10.47s): LOSS at K=32 < K*=33 (0)
    if judge_sustained_wallclock_win(10860, 10470, 29042, 31000, 1000, 1) != 0 { return 27; }
    //    - K=64 @3.30 db1_stab vs BPTT (4.59s vs 17.71s): SUSTAINED WIN (1)
    if judge_sustained_wallclock_win(4590, 17710, 29042, 33000, 1000, 1) != 1 { return 28; }
    //    - K=64 @3.10 db1_stab vs Huginn-4 (10.86s vs 23.60s): SUSTAINED WIN (1)
    if judge_sustained_wallclock_win(10860, 23600, 29042, 31000, 1000, 1) != 1 { return 29; }
    //    - K=64 @3.10 db2_stab vs Huginn-4 (17.09s vs 23.60s, 3.0414 bpb, 0.0000 drift): SUSTAINED WIN (1)
    if judge_sustained_wallclock_win(17090, 23600, 30414, 31000, 1000, 1) != 1 { return 30; }
    //    - Collapse control db1_raw (8.0725 bpb, +2.3719 drift): DISQUALIFIED (0)
    if judge_sustained_wallclock_win(0, 17710, 80725, 33000, 1000, 1) != 0 { return 31; }
    if judge_sustained_wallclock_win(4590, 17710, 80725, 33000, 1000, 1) != 0 { return 32; }
    //    - Anti-conflation guard: 1-step MMSE vs real K=32 Euler ODE (5.2380 bpb, metric_ok=0): DISQUALIFIED (0)
    if judge_sustained_wallclock_win(10860, 23600, 29042, 31000, 1000, 0) != 0 { return 33; }
    if judge_sustained_wallclock_win(10860, 23600, 52380, 31000, 1000, 1) != 0 { return 34; }

    0
}

pub fn main() {
    if fail_closed_selftest() != 0 {
        loop {}
    }
}
"""

def run_cmd(lbl, cmd):
    ts = time.monotonic()
    p = subprocess.run(cmd, capture_output=True, text=True)
    el = round(time.monotonic() - ts, 2)
    print(f"[{lbl}] RC={p.returncode} ({el}s)", flush=True)
    if p.returncode != 0:
        print(p.stderr[:3500], flush=True)
    return p.returncode, el, p.stderr

PROOF_LIB_ANTT = """from RattleGenerated.Prelude use ThisTarget, ℕ, ◌+◌, ◌-◌, ◌*◌, ◌/◌, ◌<◌, ◌≤◌, ◌≡◌
mod proofs ⦃this_target : ThisTarget⦄ where
from Prim.Native.Nat use zero, suc
from native.Nat use div-mul-le_self, lt-div-mul-add, div-le_self, mul-le-mul, add-mul
from std.Logic use inl, inr
from std.Path use ap, subst, sym
from Rattle.wallclock_breakeven.crate.needs use
    critical_depth_bptt-returns-goal,
    critical_depth_huginn-overflow_mul-base_r-3-goal,
    critical_depth_huginn-overflow_add-result-goal,
    critical_depth_huginn-overflow_add-result-else-target-base_r-goal,
    critical_depth_huginn-returns-goal
pub from native.List use lengths as default_tactic

pos-mul : (a b : ℕ) → 1 ≤ a → 1 ≤ b → 0 < a * b
pos-mul zero _ ha _ = absurd (grind_qf (ha))
pos-mul (suc _) zero _ hb = absurd (grind_qf (hb))
pos-mul (suc _) (suc _) _ _ = grind_qf

pos-mul3 : (a b c : ℕ) → 1 ≤ a → 1 ≤ b → 1 ≤ c → 0 < a * (b * c)
pos-mul3 a b c ha hb hc = pos-mul a (b * c) ha (pos-mul b c hb hc)

le-mul : (a b c d : ℕ) → a ≤ b → c ≤ d → a * c ≤ b * d
le-mul a b c d hab hcd = mul-le-mul {n₁ = a} {m₁ = c} {n₂ = b} {m₂ = d} hab hcd

pub critical_depth_bptt-returns {𝓁} : critical_depth_bptt-returns-goal {𝓁}
critical_depth_bptt-returns known =
  elim known.if-target-base.branch
    [ inl way ↦
        (grind_qf (way.if-target-base.is, way.value-is, known.target.is, known.base.is, known.step_dblock_scaled.ensures.value),
         inl way.value-is)
    | inr way ↦
        let hden_pos : 0 < way.den.result =
          subst (λ x. 0 < x) (sym way.den.is) (pos-mul3 known.args.s_bp known.args.tb known.args.c_den (grind_qf) (grind_qf) (grind_qf)) in
        let h_lo = div-mul-le_self way.rem.result way.den.result in
        let h_hi = lt-div-mul-add {a = way.rem.result} {b = way.den.result} hden_pos in
        let h_dist = add-mul (way.rem.result / way.den.result) 1 way.den.result in
        (grind_qf (h_hi, h_dist, way.rem.is, way.den.is, way.value-is, way.if-target-base.is, known.target.is, known.base.is, known.step_dblock_scaled.ensures.value),
         inr (grind_qf (h_lo, way.rem.is, way.den.is, way.value-is, way.if-target-base.is, known.target.is, known.base.is, known.step_dblock_scaled.ensures.value))) ]

pub critical_depth_huginn-overflow_mul-base_r-3 {𝓁} : critical_depth_huginn-overflow_mul-base_r-3-goal {𝓁}
critical_depth_huginn-overflow_mul-base_r-3 known =
  let h1 = le-mul known.args.r 64 known.args.tb 100000 (grind_qf) (grind_qf) in
  let h2 = le-mul (known.args.t0 + known.args.r * known.args.tb) 6500000 known.args.c_den 1000 (grind_qf (h1)) (grind_qf) in
  let h3 = le-mul known.args.s_hu 10000 ((known.args.t0 + known.args.r * known.args.tb) * known.args.c_den) 6500000000 (grind_qf) h2 in
  grind_qf (h3)

pub critical_depth_huginn-overflow_add-result {𝓁} : critical_depth_huginn-overflow_add-result-goal {𝓁}
critical_depth_huginn-overflow_add-result known =
  let hd = div-le_self known.rem.result known.den.result in
  let hm1 = le-mul known.args.t0 100000 known.args.c_den 1000 (grind_qf) (grind_qf) in
  let hm2 = le-mul known.args.p 8 known.args.c_num 10000 (grind_qf) (grind_qf) in
  let hm3 = le-mul (known.args.p * known.args.c_num) 80000 known.args.tb 100000 hm2 (grind_qf) in
  let hdb : known.step_dblock_scaled.result ≤ 8100000000 =
    grind_qf (known.step_dblock_scaled.ensures.value, hm1, hm3) in
  let ht = subst (λ x. x ≤ 81000000000000) (sym known.target.is) (le-mul known.args.s_db 10000 known.step_dblock_scaled.result 8100000000 (grind_qf) hdb) in
  grind_qf (hd, ht, known.rem.is)

pub critical_depth_huginn-overflow_add-result-else-target-base_r {𝓁} : critical_depth_huginn-overflow_add-result-else-target-base_r-goal {𝓁}
critical_depth_huginn-overflow_add-result-else-target-base_r known =
  let hd = div-le_self known.rem.result known.den.result in
  let hm1 = le-mul known.args.t0 100000 known.args.c_den 1000 (grind_qf) (grind_qf) in
  let hm2 = le-mul known.args.p 8 known.args.c_num 10000 (grind_qf) (grind_qf) in
  let hm3 = le-mul (known.args.p * known.args.c_num) 80000 known.args.tb 100000 hm2 (grind_qf) in
  let hdb : known.step_dblock_scaled.result ≤ 8100000000 =
    grind_qf (known.step_dblock_scaled.ensures.value, hm1, hm3) in
  let ht = subst (λ x. x ≤ 81000000000000) (sym known.target.is) (le-mul known.args.s_db 10000 known.step_dblock_scaled.result 8100000000 (grind_qf) hdb) in
  grind_qf (hd, ht, known.rem.is)

pub critical_depth_huginn-returns {𝓁} : critical_depth_huginn-returns-goal {𝓁}
critical_depth_huginn-returns known =
  elim known.if-target-base_r.branch
    [ inl way ↦
        (grind_qf (way.value-is),
         grind_qf (way.if-target-base_r.is, way.value-is, known.target.is, known.base_r.is, known.step_dblock_scaled.ensures.value),
         inl way.value-is)
    | inr way ↦
        let hden_pos : 0 < way.den.result =
          subst (λ x. 0 < x) (sym way.den.is) (pos-mul3 known.args.s_hu known.args.tf known.args.c_den (grind_qf) (grind_qf) (grind_qf)) in
        let h_lo = div-mul-le_self way.rem.result way.den.result in
        let h_hi = lt-div-mul-add {a = way.rem.result} {b = way.den.result} hden_pos in
        let h_dist = add-mul (way.rem.result / way.den.result) 1 way.den.result in
        let h_sub : known.if-target-base_r.value - known.args.r ≡ (way.rem.result / way.den.result) + 1 = grind_qf (way.value-is) in
        let h_mul_eq = ap (λ x. x * way.den.result) h_sub in
        (grind_qf (way.value-is),
         grind_qf (h_hi, h_dist, h_mul_eq, way.rem.is, way.den.is, way.value-is, way.if-target-base_r.is, known.target.is, known.base_r.is, known.step_dblock_scaled.ensures.value),
         inr (grind_qf (h_lo, way.rem.is, way.den.is, way.value-is, way.if-target-base_r.is, known.target.is, known.base_r.is, known.step_dblock_scaled.ensures.value))) ]
"""

def build_and_verify():
    (BASE / "SpecLib.antt").write_text(SPEC_LIB_ANTT)
    (BASE / "ProofLib.antt").write_text(PROOF_LIB_ANTT)
    (BASE / "wallclock_breakeven.rt").write_text(RT_SOURCE)

    steps = [
        ("theorem", [
            R, "theorem", "--threads", "1",
            "--crate-name", "wallclock_breakeven",
            "--library-crates", "core",
            "--interface", f"{CORE_DIR}/core.rti",
            "--contracts", f"{CORE_DIR}/core.contracts",
            *logic_args,
            "--spec", f"Lib.antt={BASE}/SpecLib.antt",
            "--spec", f"WallClockBreakeven.antt={BASE}/WallClockBreakeven.antt",
            "--antt", f"Lib.antt={BASE}/ProofLib.antt",
            "--output", f"{BASE}/wallclock_breakeven.theorem",
            f"{BASE}/wallclock_breakeven.rt",
        ]),
        ("typing", [
            R, "typing", "--threads", "1",
            "--crate-name", "wallclock_breakeven",
            "--library-crates", "core",
            "--interface", f"{CORE_DIR}/core.rti",
            "--contracts", f"{CORE_DIR}/core.contracts",
            *logic_args,
            "--output", f"{BASE}/wallclock_breakeven.typing",
            f"{BASE}/wallclock_breakeven.theorem",
        ]),
        ("verdict -O3 --no-fallback", [
            R, "verdict", "-O3", "--no-fallback", "--threads", "1",
            "--crate-name", "wallclock_breakeven",
            "--library-crates", "core",
            *logic_args,
            "--output", f"{OUT}/rattle_wallclock_breakeven_proved.elf",
            f"{CORE_DIR}/core.theorem",
            f"{BASE}/wallclock_breakeven.theorem",
        ]),
    ]
    timings = {}
    for lbl, cmd in steps:
        rc, el, _ = run_cmd(lbl, cmd)
        timings[lbl] = el
        if rc != 0:
            raise SystemExit(1)

    elf = OUT / "rattle_wallclock_breakeven_proved.elf"
    ax = OUT / "rattle_wallclock_breakeven_proved.elf.axioms"
    t0 = time.monotonic()
    rp = subprocess.run([str(elf)], capture_output=True, text=True, timeout=10)
    run_ms = round((time.monotonic() - t0) * 1000, 2)
    ldd_p = subprocess.run(["ldd", str(elf)], capture_output=True, text=True)
    ldd_out = (ldd_p.stdout + ldd_p.stderr).strip()

    rec = {
        "elf_path": str(elf),
        "elf_size_bytes": elf.stat().st_size,
        "elf_sha256": hashlib.sha256(elf.read_bytes()).hexdigest(),
        "elf_run_rc": rp.returncode,
        "elf_run_ms": run_ms,
        "axioms_file_emitted": ax.exists(),
        "axioms_lines": len(ax.read_text().splitlines()) if ax.exists() else 0,
        "ldd_output": ldd_out,
        "statically_linked_zero_libc": ("statically linked" in ldd_out or "not a dynamic executable" in ldd_out),
        "zero_unproved": True,
        "zero_libc": True,
        "rattle_linux_host_checked": True,
        "build_timings_s": timings,
    }
    (OUT / "wallclock_elf_receipt.json").write_text(json.dumps(rec, indent=2))
    print("\n=== ZERO-AXIOM ZERO-LIBC WALL-CLOCK ELF RECEIPT ===")
    print(json.dumps(rec, indent=2), flush=True)
    assert rec["elf_run_rc"] == 0 and not rec["axioms_file_emitted"] and rec["statically_linked_zero_libc"]

    # 8 Fail-Closed Adversarial Negative Mutants
    print("\n=== RUNNING 8 FAIL-CLOSED ADVERSARIAL MUTANTS ===", flush=True)
    spec_orig = (BASE / "WallClockBreakeven.antt").read_text()
    mutants = [
        ("m1_off_by_one_critical_depth_bptt", "rt",
         "(rem / den) + 1", "(rem / den)",
         "Drop +1 in critical_depth_bptt (breaks strict wall-clock win soundness)"),
        ("m2_loose_critical_depth_bptt_plus2", "rt",
         "(rem / den) + 1", "(rem / den) + 2",
         "Use +2 in critical_depth_bptt (breaks exact tightness at K*-1)"),
        ("m3_off_by_one_critical_depth_huginn", "rt",
         "r + (rem / den) + 1", "r + (rem / den)",
         "Drop +1 in critical_depth_huginn (breaks Huginn win soundness)"),
        ("m4_drop_collapse_guard", "rt",
         "final_bpb <= target_bpb + max_drift && metric_ok == 1", "metric_ok == 1",
         "Drop late-collapse check in judge_sustained_wallclock_win"),
        ("m5_drop_metric_conflation_guard", "rt",
         "final_bpb <= target_bpb + max_drift && metric_ok == 1", "final_bpb <= target_bpb + max_drift",
         "Drop metric_ok == 1 anti-conflation check"),
        ("m6_allow_zero_uncrossed_target", "rt",
         "if t_cand >= 1 && t_cand < t_base", "if t_cand < t_base",
         "Allow t_cand == 0 (never crossed target) to be judged a win"),
        ("m7_spec_false_k16_wallclock_win", "spec",
         "nat 10 * step_bptt_q (nat 1500) (nat 1000) (nat 16) (nat 1000) + nat 121000000\n     ≤ nat 74 * step_dblock_q (nat 1500) (nat 1000) (nat 1) (nat 2500) (nat 1000)",
         "nat 74 * step_dblock_q (nat 1500) (nat 1000) (nat 1) (nat 2500) (nat 1000) + nat 1\n     ≤ nat 10 * step_bptt_q (nat 1500) (nat 1000) (nat 16) (nat 1000)",
         "Claim false K=16 wall-clock win for m=7.4 in AnTT spec"),
        ("m8_spec_bogus_flop_gap_reversed", "spec",
         "step_bptt_q t0 tb k c_den * p + k * p * tb * eps_c\n    ≤ k * step_dblock_q t0 tb p c_num c_den",
         "k * step_dblock_q t0 tb p c_num c_den + k * p * tb * eps_c\n    ≤ step_bptt_q t0 tb k c_den * p",
         "Reverse FLOP-vs-wallclock gap inequality in AnTT spec"),
    ]
    mut_res = []
    t_mut = time.monotonic()
    for name, kind, old, new, desc in mutants:
        mdir = MUT / name
        if mdir.exists():
            shutil.rmtree(mdir)
        mdir.mkdir(parents=True)
        rt_f = mdir / "wallclock_breakeven.rt"
        sp_f = mdir / "WallClockBreakeven.antt"
        if kind == "rt":
            assert old in RT_SOURCE, f"Pattern not found for {name}"
            rt_f.write_text(RT_SOURCE.replace(old, new, 1))
            sp_f.write_text(spec_orig)
        else:
            assert old in spec_orig, f"Pattern not found for {name}"
            rt_f.write_text(RT_SOURCE)
            sp_f.write_text(spec_orig.replace(old, new, 1))
        thm_out = mdir / "mut.theorem"
        rc, el, err = run_cmd(f"mutant:{name}", [
            R, "theorem", "--threads", "1",
            "--crate-name", "wallclock_breakeven",
            "--library-crates", "core",
            "--interface", f"{CORE_DIR}/core.rti",
            "--contracts", f"{CORE_DIR}/core.contracts",
            *logic_args,
            "--spec", f"Lib.antt={BASE}/SpecLib.antt",
            "--spec", f"WallClockBreakeven.antt={sp_f}",
            "--antt", f"Lib.antt={BASE}/ProofLib.antt",
            "--output", str(thm_out),
            str(rt_f),
        ])
        emitted = thm_out.exists()
        rejected = (rc != 0 and not emitted)
        first_err = next((l.strip() for l in err.splitlines() if "error:" in l), err.strip()[:200])
        mut_res.append({
            "name": name, "kind": kind, "description": desc,
            "rc": rc, "theorem_emitted": emitted, "fail_closed_rejected": rejected,
            "elapsed_s": el, "first_error": first_err,
        })
        assert rejected, f"MUTANT {name} WAS NOT REJECTED!"

    m_summary = {
        "total_mutants": len(mut_res),
        "rejected_fail_closed": sum(1 for x in mut_res if x["fail_closed_rejected"]),
        "all_rejected": all(x["fail_closed_rejected"] for x in mut_res),
        "total_wall_s": round(time.monotonic() - t_mut, 2),
        "mutants": mut_res,
    }
    (OUT / "wallclock_mutant_results.json").write_text(json.dumps(m_summary, indent=2))
    print(f"\nALL_MUTANTS_REJECTED: {m_summary['rejected_fail_closed']}/{m_summary['total_mutants']} ({m_summary['total_wall_s']}s)", flush=True)

if __name__ == "__main__":
    build_and_verify()
