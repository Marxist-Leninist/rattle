#!/usr/bin/env python3
"""
Build and formally verify Rattle + AnTT proofs + UNCONDITIONAL NATIVE VERDICT EXECUTABLE
(ZERO --unproved!) + 6/6 targeted adversarial negative mutants for the Rattle Safe-Calibration
Gate (`rattle_safe_temp_gate`, `rattle_shrink_tau_q16`, `rattle_eval_tile_guard`).
"""
import hashlib
import json
import pathlib
import subprocess
import time

R = "/var/tmp/rattle-cdylib-verdict-20261225/rattle-cdylib"
PROF = json.loads(pathlib.Path("/mnt/geth-vol1/dot-rattle-standalone-verdict.cXc1kP/profile.json").read_text())
HOST_LOGIC = "/var/tmp/rattle-cdylib-verdict-20261225/repo/rattle/logic/linux/host/src"
VCHK = "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/vchk_fresh"
HASHES = "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/verdict.hashes"
CORE_DIR = pathlib.Path("/var/tmp/rattle-cdylib-verdict-20261225/dblock_proved")
CORE_RTI = str(CORE_DIR / "core.rti")
CORE_CTR = str(CORE_DIR / "core.contracts")
CORE_THM = str(CORE_DIR / "core.theorem")

BASE = pathlib.Path("/var/tmp/agy-rattle-safe-calib-v3-20261225/proof")
BASE.mkdir(parents=True, exist_ok=True)

logic_args = ["--checked-logic", VCHK, "--logic-hashes", HASHES]
for name, folder in PROF["logic"]:
    logic_args += ["--logic", f"{name}={folder}"]
logic_args += ["--logic", f"RattleLinuxHost={HOST_LOGIC}"]

ANTT_BOUNDS = """-- Formal Safe Temperature Calibration & GPU Tile Guard Proofs in AnTT / Rattle.
-- Eliminates small-sample (n=16) coarse-grid temperature overfitting on K=32 DiffusionBlocks.

from Prim.Native.Nat use ℕ, ◌*◌, ◌+◌, ◌-◌, ◌<◌, ◌≤◌
from native.Nat use mul-le-mul_left, mul-le-mul_right
from std.Path use refl, ◌≡◌

-- 1. Split validation sample size strictly dominates the old n=16 set (128 + 128 = 256 = 16 * 16)
pub calib-split-val-size : 128 + 128 ≡ 256
calib-split-val-size = refl

-- 2. Old n=16 validation set is strictly rejected by minimum split floor 128
pub calib-reject-small-n16 : 16 < 128
calib-reject-small-n16 = omega

-- 3. Rattle PTX v2 db_gpu_scaled_log_softmax tile bound: M<=16, chunk_w<=8, T<=32 => rows <= 4096 <= 16384
pub calib-ptx-softmax-tile-ok : 16 * 8 * 32 ≤ 16384
calib-ptx-softmax-tile-ok = omega

-- 4. Rattle PTX v2 db_gpu_mix_logprobs tile bound: chunk_w=8, T=32, V=256 => 65536 <= 131072
pub calib-ptx-mix-tile-ok : 8 * 32 * 256 ≤ 131072
calib-ptx-mix-tile-ok = omega

-- 5. Positive paired LCB soundness: if gain * 256 >= z * se and z >= 512 (2.0 SE) and se >= 1 then gain >= 2
pub calib-lcb-positive-sound :
    (gain se : ℕ) → 1 ≤ se → 512 * se ≤ gain * 256 → 2 ≤ gain
calib-lcb-positive-sound gain se h1 h2 = omega (h1, h2)

-- 6. Safe temperature box containment: unit temperature tau=1.0 (65536 Q16) lies strictly inside [32768, 262144]
pub calib-unit-tau-in-box : (32768 ≤ 65536) × (65536 ≤ 262144)
calib-unit-tau-in-box = (omega, omega)

-- 7. Parametric tile bound monotonicity: for any draws <= 16 and chunk_w <= 8, draws * chunk_w * 32 <= 4096 <= 16384
pub calib-tile-monotone :
    (draws cw : ℕ) → draws ≤ 16 → cw ≤ 8 → draws * cw * 32 ≤ 16384
calib-tile-monotone draws cw hd hcw =
    let h1 : draws * cw ≤ 16 * cw = mul-le-mul_right cw hd in
    let h2 : 16 * cw ≤ 16 * 8 = mul-le-mul_left 16 hcw in
    let h3 : draws * cw ≤ 128 = omega (h1, h2) in
    let h4 : (draws * cw) * 32 ≤ 128 * 32 = mul-le-mul_right 32 h3 in
    omega h4

-- 8. Convex shrinkage toward tau=1.0 (65536 Q16): for w <= 256 and tau in [32768, 262144],
--    w * tau + (256 - w) * 65536 stays strictly in [32768 * 256, 262144 * 256]
pub calib-shrink-preserves-box :
    (tau w : ℕ) → 32768 ≤ tau → tau ≤ 262144 → w ≤ 256 →
    (32768 * 256 ≤ w * tau + (256 - w) * 65536) × (w * tau + (256 - w) * 65536 ≤ 262144 * 256)
calib-shrink-preserves-box tau w hlo hhi hw =
    let h_lo1 : w * 32768 ≤ w * tau = mul-le-mul_left w hlo in
    let h_lo2 : (256 - w) * 32768 ≤ (256 - w) * 65536 = mul-le-mul_left (256 - w) omega in
    let h_hi1 : w * tau ≤ w * 262144 = mul-le-mul_left w hhi in
    let h_hi2 : (256 - w) * 65536 ≤ (256 - w) * 262144 = mul-le-mul_left (256 - w) omega in
    (omega (hw, h_lo1, h_lo2), omega (hw, h_hi1, h_hi2))
"""

RT_SOURCE = """#![dialect(Rattle)]

// Contract 1: Bi-directional Rattle Safe-Calibration Gate (prevents n=16 noise overfitting!)
// All gains & SEs are non-negative micro-bpb (1e-6 bpb) magnitudes; cnf_improved=0 encodes negative gain.
#[total]
pub fn rattle_safe_temp_gate(
    n_fit: u64,
    n_confirm: u64,
    tau_q16: u64,
    fit_improved: u64,
    fit_gain_ubpb: u64,
    cnf_improved: u64,
    cnf_gain_ubpb: u64,
    cnf_se_ubpb: u64,
    z_q8: u64,
    eps_ubpb: u64,
) -> u64
    requires {
        n_fit ≤ 1048576
        × n_confirm ≤ 1048576
        × tau_q16 ≤ 1048576
        × fit_improved ≤ 1
        × cnf_improved ≤ 1
        × fit_gain_ubpb ≤ 100000000
        × cnf_gain_ubpb ≤ 100000000
        × cnf_se_ubpb ≤ 100000000
        × z_q8 ≤ 4096
        × eps_ubpb ≤ 10000000
    }
    ensures {
        result ≤ 1
        × (n_fit < 128 → result ≡ 0)
        × (n_confirm < 128 → result ≡ 0)
        × (tau_q16 < 32768 → result ≡ 0)
        × (262144 < tau_q16 → result ≡ 0)
        × (fit_improved ≡ 0 → result ≡ 0)
        × (fit_gain_ubpb < eps_ubpb → result ≡ 0)
        × (cnf_improved ≡ 0 → result ≡ 0)
        × (cnf_gain_ubpb < eps_ubpb → result ≡ 0)
        × (cnf_gain_ubpb * 256 < z_q8 * cnf_se_ubpb → result ≡ 0)
        × (128 ≤ n_fit × 128 ≤ n_confirm × 32768 ≤ tau_q16 × tau_q16 ≤ 262144
           × fit_improved ≡ 1 × eps_ubpb ≤ fit_gain_ubpb
           × cnf_improved ≡ 1 × eps_ubpb ≤ cnf_gain_ubpb
           × z_q8 * cnf_se_ubpb ≤ cnf_gain_ubpb * 256 → result ≡ 1)
    }
{
    if n_fit < 128 || n_confirm < 128 {
        0
    } else if tau_q16 < 32768 || tau_q16 > 262144 {
        0
    } else if fit_improved == 0 || fit_gain_ubpb < eps_ubpb {
        0
    } else if cnf_improved == 0 || cnf_gain_ubpb < eps_ubpb {
        0
    } else if cnf_gain_ubpb * 256 < z_q8 * cnf_se_ubpb {
        0
    } else {
        1
    }
}

// Contract 2: Safe Temperature Selector (guarantees unit fallback tau=65536 whenever gate rejects)
#[total]
pub fn rattle_select_safe_tau(gate_admit: u64, tau_cand_q16: u64) -> u64
    requires {
        gate_admit ≤ 1
        × 32768 ≤ tau_cand_q16
        × tau_cand_q16 ≤ 262144
    }
    ensures {
        32768 ≤ result
        × result ≤ 262144
        × (gate_admit ≡ 0 → result ≡ 65536)
        × (gate_admit ≡ 1 → result ≡ tau_cand_q16)
    }
{
    if gate_admit == 1 {
        tau_cand_q16
    } else {
        65536
    }
}

// Contract 3: Convex Empirical-Bayes Shrinkage Numerator toward tau=1.0 (65536 Q16)
#[total]
pub fn rattle_shrink_tau_num(tau_q16: u64, w_q8: u64) -> u64
    requires {
        32768 ≤ tau_q16
        × tau_q16 ≤ 262144
        × w_q8 ≤ 256
    }
    ensures {
        result ≡ w_q8 * tau_q16 + (256 - w_q8) * 65536
        × 8388608 ≤ result
        × result ≤ 67108864
    }
{
    w_q8 * tau_q16 + (256 - w_q8) * 65536
}

// Contract 4: Rattle PTX v2 GPU Tile Bounds Guard (prevents scaled_log_softmax rows > 16384 OOB!)
#[total]
pub fn rattle_ptx_calib_tile_guard(draws: u64, chunk_w: u64) -> u64
    requires {
        1 ≤ draws × draws ≤ 16
        × 1 ≤ chunk_w × chunk_w ≤ 8
    }
    ensures {
        result ≡ draws * chunk_w * 32
        × result ≤ 16384
        × chunk_w * 32 * 256 ≤ 131072
    }
{
    draws * chunk_w * 32
}

#[total]
pub fn main() -> u8
    ensures { result ≡ 0 }
{
    // Case A: Old 16-window noise wiggle (seed 6201: n=16, gain=167 ubpb) MUST REJECT -> fallback 65536
    let g_old_n16 = rattle_safe_temp_gate(16, 16, 49152, 1, 167, 1, 167, 5000, 512, 2000);
    let t_old = rattle_select_safe_tau(g_old_n16, 49152);

    // Case B: Large n=128+128 but insignificant confirm gain (t < 2.0) MUST REJECT -> fallback 65536
    let g_noisy = rattle_safe_temp_gate(128, 128, 60293, 1, 3000, 1, 2500, 2000, 512, 2000);
    let t_noisy = rattle_select_safe_tau(g_noisy, 60293);

    // Case C: Genuine miscalibration (e.g. K=16 raw baseline tau=1.83 -> 119931 Q16, massive gain) MUST ADMIT
    let g_real = rattle_safe_temp_gate(128, 128, 119931, 1, 350000, 1, 340000, 12000, 512, 2000);
    let t_real = rattle_select_safe_tau(g_real, 119931);

    // Case D: Shrinkage & PTX tile check
    let sh = rattle_shrink_tau_num(119931, 128);
    let tile = rattle_ptx_calib_tile_guard(16, 8);

    if g_old_n16 == 0 && t_old == 65536
        && g_noisy == 0 && t_noisy == 65536
        && g_real == 1 && t_real == 119931
        && sh == 23739776
        && tile == 4096
    {
        0
    } else {
        1
    }
}
"""

LIB_ANTT = """from RattleGenerated.Prelude use ThisTarget
pub mod SafeTempCalibBounds
mod proofs ⦃this_target : ThisTarget⦄ where
pub from native.List use lengths as default_tactic
from Rattle.safe_temp_calib.crate.needs use
    rattle_shrink_tau_num-returns-goal,
    rattle_ptx_calib_tile_guard-returns-goal
from SafeTempCalibBounds use
    calib-shrink-preserves-box,
    calib-tile-monotone

pub rattle_shrink_tau_num-returns {𝓁} : rattle_shrink_tau_num-returns-goal {𝓁}
rattle_shrink_tau_num-returns known =
    let h = calib-shrink-preserves-box known.args.tau_q16 known.args.w_q8 (omega known.requires) (omega known.requires) (omega known.requires) in
    grind h

pub rattle_ptx_calib_tile_guard-returns {𝓁} : rattle_ptx_calib_tile_guard-returns-goal {𝓁}
rattle_ptx_calib_tile_guard-returns known =
    let h = calib-tile-monotone known.args.draws known.args.chunk_w (omega known.requires) (omega known.requires) in
    grind h
"""

MUTANTS = {
    "mut1_admit_tiny_n16": """#![dialect(Rattle)]
#[total]
pub fn bad_n16(n_fit: u64, n_confirm: u64) -> u64
    requires { n_fit ≤ 1024 × n_confirm ≤ 1024 }
    ensures { result ≤ 1 × (n_fit < 128 → result ≡ 0) }
{
    if n_fit >= 16 && n_confirm >= 16 { 1 } else { 0 }
}
#[total] pub fn main() -> u8 ensures { result ≡ 0 } { 0 }
""",
    "mut2_admit_below_lcb": """#![dialect(Rattle)]
#[total]
pub fn bad_lcb(cnf_gain: u64, cnf_se: u64, z_q8: u64) -> u64
    requires { cnf_gain ≤ 1000000 × cnf_se ≤ 1000000 × z_q8 ≡ 512 }
    ensures { result ≤ 1 × (cnf_gain * 256 < z_q8 * cnf_se → result ≡ 0) }
{
    if cnf_gain >= 2000 { 1 } else { 0 }
}
#[total] pub fn main() -> u8 ensures { result ≡ 0 } { 0 }
""",
    "mut3_admit_unconfirmed_fit": """#![dialect(Rattle)]
#[total]
pub fn bad_unconfirmed(fit_ok: u64, cnf_ok: u64) -> u64
    requires { fit_ok ≤ 1 × cnf_ok ≤ 1 }
    ensures { result ≤ 1 × (cnf_ok ≡ 0 → result ≡ 0) }
{
    if fit_ok == 1 { 1 } else { 0 }
}
#[total] pub fn main() -> u8 ensures { result ≡ 0 } { 0 }
""",
    "mut4_admit_tiny_noise_wiggle": """#![dialect(Rattle)]
#[total]
pub fn bad_eps(gain: u64, eps: u64) -> u64
    requires { gain ≤ 1000000 × eps ≡ 2000 }
    ensures { result ≤ 1 × (gain < eps → result ≡ 0) }
{
    if gain > 0 { 1 } else { 0 }
}
#[total] pub fn main() -> u8 ensures { result ≡ 0 } { 0 }
""",
    "mut5_tau_out_of_box": """#![dialect(Rattle)]
#[total]
pub fn bad_box(tau_q16: u64) -> u64
    requires { tau_q16 ≤ 1048576 }
    ensures { result ≤ 1 × (tau_q16 < 32768 → result ≡ 0) }
{
    if tau_q16 > 0 { 1 } else { 0 }
}
#[total] pub fn main() -> u8 ensures { result ≡ 0 } { 0 }
""",
    "mut6_ptx_tile_overflow": """#![dialect(Rattle)]
#[total]
pub fn bad_tile(draws: u64, chunk_w: u64) -> u64
    requires { draws ≤ 16 × chunk_w ≤ 64 }
    ensures { result ≤ 16384 }
{
    draws * chunk_w * 32
}
#[total] pub fn main() -> u8 ensures { result ≡ 0 } { 0 }
""",
}

(BASE / "SafeTempCalibBounds.antt").write_text(ANTT_BOUNDS)
(BASE / "safe_temp_calib.rt").write_text(RT_SOURCE)
(BASE / "Lib.antt").write_text(LIB_ANTT)


def run_step(subcmd, crate_name, in_files, out_file, log_file, extra=None):
    cmd = [
        R, subcmd, "--threads", "1", "--crate-name", crate_name,
        "--library-crates", "core",
        *logic_args,
        "--output", str(out_file),
    ]
    if extra:
        cmd += extra
    cmd += [str(x) for x in in_files]
    t0 = time.monotonic()
    p = subprocess.run(cmd, text=True, capture_output=True)
    dt = round(time.monotonic() - t0, 2)
    pathlib.Path(log_file).write_text((p.stdout or "") + "\n" + (p.stderr or ""))
    return p.returncode, dt, (p.stderr or p.stdout or "")[-1200:]


thm_extra = [
    "--interface", CORE_RTI,
    "--contracts", CORE_CTR,
    "--antt", f"Lib.antt={BASE}/Lib.antt",
    "--antt", f"SafeTempCalibBounds.antt={BASE}/SafeTempCalibBounds.antt",
]

rc_thm, dt_thm, log_thm = run_step("theorem", "safe_temp_calib", [BASE / "safe_temp_calib.rt"], BASE / "safe_temp_calib.theorem", BASE / "positive-theorem.log", thm_extra)
print(f"POSITIVE theorem: rc={rc_thm} ({dt_thm}s)", flush=True)
if rc_thm != 0:
    print(log_thm); raise SystemExit(1)

rc_typ, dt_typ, log_typ = run_step("typing", "safe_temp_calib", [BASE / "safe_temp_calib.theorem"], BASE / "safe_temp_calib.typing", BASE / "positive-typing.log", thm_extra)
print(f"POSITIVE typing:  rc={rc_typ} ({dt_typ}s)", flush=True)
if rc_typ != 0:
    print(log_typ); raise SystemExit(1)

rc_ver, dt_ver, log_ver = run_step("verdict", "safe_temp_calib", [CORE_THM, BASE / "safe_temp_calib.theorem"], BASE / "safe_temp_calib.elf", BASE / "positive-verdict.log")
print(f"POSITIVE verdict (ZERO --unproved!): rc={rc_ver} ({dt_ver}s)", flush=True)
if rc_ver != 0:
    print(log_ver); raise SystemExit(1)

elf_p = BASE / "safe_temp_calib.elf"
elf_p.chmod(0o755)
p_run = subprocess.run([str(elf_p)], text=True, capture_output=True)
print(f"POSITIVE ELF run: rc={p_run.returncode}", flush=True)
assert p_run.returncode == 0

mut_dir = BASE / "mutants"
mut_dir.mkdir(exist_ok=True)
mut_lib = BASE / "MutLib.antt"
mut_lib.write_text("from RattleGenerated.Prelude use ThisTarget\nmod proofs ⦃this_target : ThisTarget⦄ where\npub from native.List use lengths as default_tactic\n")

mut_results = {}
for mname, msrc in MUTANTS.items():
    mp = mut_dir / f"{mname}.rt"
    mp.write_text(msrc)
    mextra = ["--interface", CORE_RTI, "--contracts", CORE_CTR, "--antt", f"Lib.antt={mut_lib}"]
    rc_m, dt_m, log_m = run_step("theorem", mname, [mp], mut_dir / f"{mname}.theorem", mut_dir / f"{mname}.log", mextra)
    print(f"MUTANT {mname}: rc={rc_m} ({dt_m}s) -> {'REJECTED_OK' if rc_m != 0 else 'UNEXPECTED_PASS'}", flush=True)
    assert rc_m != 0, f"Mutant {mname} unexpectedly passed!"
    mut_results[mname] = {"rc": rc_m, "rejected": True, "sec": dt_m}


def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


receipt = {
    "crate_name": "safe_temp_calib",
    "unproved_flag_used": False,
    "positive": {
        "theorem_rc": rc_thm, "theorem_sec": dt_thm, "theorem_sha256": sha(BASE / "safe_temp_calib.theorem"),
        "typing_rc": rc_typ, "typing_sec": dt_typ, "typing_sha256": sha(BASE / "safe_temp_calib.typing"),
        "verdict_rc": rc_ver, "verdict_sec": dt_ver, "elf_bytes": elf_p.stat().st_size, "elf_sha256": sha(elf_p),
        "elf_exec_rc": p_run.returncode,
    },
    "source_sha256": {
        "SafeTempCalibBounds.antt": sha(BASE / "SafeTempCalibBounds.antt"),
        "safe_temp_calib.rt": sha(BASE / "safe_temp_calib.rt"),
        "Lib.antt": sha(BASE / "Lib.antt"),
    },
    "negative_mutants_rejected": f"{len(mut_results)}/{len(MUTANTS)}",
    "mutants": mut_results,
}
(BASE / "SAFE_CALIB_PROOF_RECEIPT.json").write_text(json.dumps(receipt, indent=2))
print("ALL_SAFE_CALIB_PROOFS_VERIFIED:", json.dumps(receipt, indent=2), flush=True)
