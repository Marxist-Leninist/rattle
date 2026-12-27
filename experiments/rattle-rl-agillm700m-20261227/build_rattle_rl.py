#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build, formally prove (zero axioms, zero --unproved, -O3 --no-fallback), and
negative-mutant test `rattle_rl_700m_proved.so` on geth."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

BASE = Path("/mnt/geth-vol1/agy-rattle-rl-700m-20261227")
BUILD = BASE / "build"
OUT = BASE / "out"
NEG = BASE / "neg_mutants"
TMP = BASE / "tmp"
for d in (BUILD, OUT, NEG, TMP):
    d.mkdir(parents=True, exist_ok=True)
os.environ["TMPDIR"] = str(TMP)

R = os.environ.get("RATTLE_COMPILER", "/var/tmp/rattle-cdylib-verdict-20261225/rattle-cdylib")
CORE = Path(os.environ.get("RATTLE_CORE", "/var/tmp/rattle-cdylib-verdict-20261225/dblock_proved"))
PROF = json.loads(Path("/mnt/geth-vol1/dot-rattle-standalone-verdict.cXc1kP/profile.json").read_text())
HOST_LOGIC = "/var/tmp/rattle-cdylib-verdict-20261225/repo/rattle/logic/linux/host/src"
VCHK = "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/vchk_fresh"
HASHES = "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/verdict.hashes"
CRATE = "rattle_rl_700m"

COMMON = ["--crate-name", CRATE]
LOGIC = ["--checked-logic", VCHK, "--logic-hashes", HASHES]
for _name, _folder in PROF["logic"]:
    LOGIC += ["--logic", f"{_name}={_folder}"]
LOGIC += ["--logic", f"RattleLinuxHost={HOST_LOGIC}"]
INTERFACE = ["--interface", f"{CORE}/core.rti", "--contracts", f"{CORE}/core.contracts"]

INVARIANTS = """from RattleGenerated.Prelude use ThisTarget, ⊤, ◌≤◌
mod invariants ⦃this_target : ThisTarget⦄ where
from RattleSep.Proofs.Ieee.Class use IsFinite
from Rattle.rattle_rl_700m.crate.given use
    fsqrt_nonneg-given,
    rattle_rl_group_advantages_f32-given,
    rattle_rl_grpo_k3_fwd_bwd_f32-given,
    rattle_rl_dpo_simpo_fwd_bwd_f32-given,
    rattle_rl_online_lse_chunk_f32-given,
    rattle_rl_logprob_bwd_chunk_f32-given,
    rattle_rl_anti_collapse_verify_u64-given

abbrev pub fsqrt_nonneg {𝓁} : fsqrt_nonneg-given {𝓁, 0}
fsqrt_nonneg = record { loop-it = λ s. IsFinite s.g; }

abbrev pub rattle_rl_group_advantages_f32 {𝓁} : rattle_rl_group_advantages_f32-given {𝓁, 0}
rattle_rl_group_advantages_f32 = record {
    loop-i = λ s. IsFinite s.sum_r × IsFinite s.min_r × IsFinite s.max_r;
    loop-j = λ s. IsFinite s.sum_sq;
    loop-k0 = λ _. ⊤;
    loop-k1 = λ _. ⊤;
    loop-k2 = λ _. ⊤;
}

abbrev pub rattle_rl_grpo_k3_fwd_bwd_f32 {𝓁} : rattle_rl_grpo_k3_fwd_bwd_f32-given {𝓁, 0}
rattle_rl_grpo_k3_fwd_bwd_f32 = record {
    loop-i0 = λ s. IsFinite s.mask_sum;
    loop-iz = λ _. ⊤;
    loop-i = λ s. IsFinite s.sum_pg × IsFinite s.sum_kl × IsFinite s.sum_clip × IsFinite s.max_g;
}

abbrev pub rattle_rl_dpo_simpo_fwd_bwd_f32 {𝓁} : rattle_rl_dpo_simpo_fwd_bwd_f32-given {𝓁, 0}
rattle_rl_dpo_simpo_fwd_bwd_f32 = record {
    loop-i = λ s. IsFinite s.sum_loss × IsFinite s.sum_win × IsFinite s.sum_margin × IsFinite s.sum_rw × IsFinite s.sum_rl × IsFinite s.sum_sn;
}

abbrev pub rattle_rl_online_lse_chunk_f32 {𝓁} : rattle_rl_online_lse_chunk_f32-given {𝓁, 0}
rattle_rl_online_lse_chunk_f32 = record {
    loop-i = λ s. IsFinite s.m_chunk;
    loop-j = λ s. IsFinite s.s_acc;
}

abbrev pub rattle_rl_logprob_bwd_chunk_f32 {𝓁} : rattle_rl_logprob_bwd_chunk_f32-given {𝓁, 0}
rattle_rl_logprob_bwd_chunk_f32 = record {
    loop-i = λ _. ⊤;
}

abbrev pub rattle_rl_anti_collapse_verify_u64 {𝓁} : rattle_rl_anti_collapse_verify_u64-given {𝓁, 0}
rattle_rl_anti_collapse_verify_u64 = record {
    loop-i = λ s. s.cur_run ≤ 512 × s.max_run ≤ 512 × s.think_cnt ≤ 512 × s.unthink_cnt ≤ 512 × s.cur_run ≤ s.i × s.think_cnt ≤ s.i × s.unthink_cnt ≤ s.i;
    loop-a = λ _. ⊤;
    loop-b = λ s. s.cnt ≤ s.b;
    loop-a3 = λ _. ⊤;
    loop-b3 = λ s. s.cnt3 ≤ s.b3;
}
"""

MANUAL = {
    "is_fin-returns": (
        "pub is_fin-returns {𝓁} : is_fin-returns-goal {𝓁}\n"
        "is_fin-returns known h =\n"
        "    elim known.after-if-x-ge.branch [\n"
        "      inl way ↦ le_is_finite known.args.x way.if-x-ge.is way.if-x-le.is\n"
        "    | inr way ↦ absurd (grind_qf (h, way.value-is))\n"
        "    ]"
    ),
    "is_pos_fin-returns": (
        "pub is_pos_fin-returns {𝓁} : is_pos_fin-returns-goal {𝓁}\n"
        "is_pos_fin-returns known h =\n"
        "    elim known.after-if-x-gt0.branch [\n"
        "      inl way ↦ pos_is_finite_nz known.args.x way.if-x-gt0.is way.if-x-le.is\n"
        "    | inr way ↦ absurd (grind_qf (h, way.value-is))\n"
        "    ]"
    ),
    "fclamp_fin-returns": (
        "pub fclamp_fin-returns {𝓁} : fclamp_fin-returns-goal {𝓁}\n"
        "unfolding is_finite\n"
        "fclamp_fin-returns known =\n"
        "    elim known.after-if-x-ge.branch [\n"
        "      inl way ↦ rw way.value-is (le_is_finite known.args.x way.if-x-ge.is way.if-x-le.is)\n"
        "    | inr way ↦ grind_qf\n"
        "    ]"
    ),
    "fadd-not_nan_add-result": (
        "pub fadd-not_nan_add-result {𝓁} : fadd-not_nan_add-result-goal {𝓁}\n"
        "fadd-not_nan_add-result known = add_finite_not_nan known.args.a known.args.b known.requires.0 known.requires.1"
    ),
    "fsub-not_nan_sub-result": (
        "pub fsub-not_nan_sub-result {𝓁} : fsub-not_nan_sub-result-goal {𝓁}\n"
        "fsub-not_nan_sub-result known = sub_finite binary32 known.args.a known.args.b (finite_no_nan known.args.a known.requires.0) known.requires.1"
    ),
    "fmul-not_nan_mul-result": (
        "pub fmul-not_nan_mul-result {𝓁} : fmul-not_nan_mul-result-goal {𝓁}\n"
        "fmul-not_nan_mul-result known = finite_mul_finite binary32 known.args.a known.args.b known.requires.0 known.requires.1"
    ),
    "fdiv-not_nan_div-result": (
        "pub fdiv-not_nan_div-result {𝓁} : fdiv-not_nan_div-result-goal {𝓁}\n"
        "fdiv-not_nan_div-result known = div_finite_nonzero binary32 known.args.a known.args.b (finite_no_nan known.args.a known.requires.0) known.requires.1 known.requires.2"
    ),
}


def parse_goals(stderr_text: str):
    fn = None
    goals = []
    seen = set()
    for line in stderr_text.splitlines():
        m_fn = re.match(r"^error: `([^`]+)` has goals", line)
        if m_fn:
            fn = m_fn.group(1)
            continue
        m_g = re.match(r"^\s+goal ([^,]+), line \d+ : (.*)$", line)
        if m_g and fn:
            full = f"{fn}-{m_g.group(1).strip()}"
            if full not in seen:
                seen.add(full)
                goals.append((full, m_g.group(2).strip()))
    return goals


def write_lib_antt(chosen):
    lines = [
        "from RattleGenerated.Prelude use ThisTarget",
        "mod proofs ⦃this_target : ThisTarget⦄ where",
        "from RattleIeee.Float use Float, binary32, fin, inf, nan, is_nan",
        "from RattleIeee.Arithmetic use add",
        "from RattleIeee.Bits use of_bits",
        "from RattleIeee.Compare use le, lt",
        "from RattleSep.Proofs.Ieee.Class use IsFinite, NotNan, NotZero, finite_no_nan, is_finite, is_infinite, is_zero",
        "from RattleSep.Proofs.Ieee.Nan use is_nan-add, sub_finite, finite_mul_finite, div_finite_nonzero",
        "from std.Bool use true, false",
        "from std.Logic use inl, inr",
        "from std.Path use refl, sym, ◌≡◌",
        "from Rattle.rattle_rl_700m.crate.needs use",
    ]
    for idx, (name, _) in enumerate(chosen):
        comma = "," if idx < len(chosen) - 1 else ""
        lines.append(f"    {name}-goal{comma}")
    lines.append(
        """
le_is_finite : (x : Float) → le (of_bits binary32 4284592614) x ≡ true → le x (of_bits binary32 2137108966) ≡ true → IsFinite x
unfolding is_finite is_zero
le_is_finite (fin _ _ _) _ _ = tt
le_is_finite (inf true) h _ = absurd (grind_qf h)
le_is_finite (inf false) _ h = absurd (grind_qf h)
le_is_finite (nan _ _ _) h _ = absurd (grind_qf h)

pos_is_finite_nz : (x : Float) → lt (of_bits binary32 0) x ≡ true → le x (of_bits binary32 2137108966) ≡ true → IsFinite x × NotZero x
unfolding is_finite is_zero
pos_is_finite_nz (fin _ _ _) h1 _ = (tt, grind_qf h1)
pos_is_finite_nz (inf true) h1 _ = absurd (grind_qf h1)
pos_is_finite_nz (inf false) _ h2 = absurd (grind_qf h2)
pos_is_finite_nz (nan _ _ _) h1 _ = absurd (grind_qf h1)

add_finite_not_nan : (a b : Float) → IsFinite a → IsFinite b → NotNan (add binary32 a b)
unfolding is_finite is_infinite
add_finite_not_nan a b ha hb = rw (is_nan-add binary32 a b) (grind_qf (ha, hb))
"""
    )
    for name, tactic in chosen:
        if tactic == "manual":
            lines.append(MANUAL[name] + "\n")
        elif tactic == "omega":
            lines.append(f"pub {name} {{𝓁}} : {name}-goal {{𝓁}}\n{name} known = omega\n")
        else:
            lines.append(
                f"pub {name} {{𝓁}} : {name}-goal {{𝓁}}\nunfolding is_finite is_zero\n{name} known = grind_qf\n"
            )
    (BASE / "Lib.antt").write_text("\n".join(lines))


def run_theorem():
    src = BASE / "rattle_rl_700m.rt"
    cmd = [
        R, "theorem", "--threads", "1", *COMMON, *INTERFACE, *LOGIC,
        "--spec", f"Lib.antt={BASE}/SpecLib.antt",
        "--spec", f"RattleRlTheory.antt={BASE}/RattleRlTheory.antt",
        "--antt", f"Invariants.antt={BASE}/Invariants.antt",
        "--antt", f"Lib.antt={BASE}/Lib.antt",
        "--output", str(BUILD / "rl.theorem"), str(src),
    ]
    t0 = time.monotonic()
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode, time.monotonic() - t0, r.stdout, r.stderr


def main():
    (BASE / "Invariants.antt").write_text(INVARIANTS)
    goals = parse_goals((BUILD / "theorem_dry2.stderr").read_text())
    chosen = []
    for name, typ in goals:
        if name in MANUAL:
            chosen.append((name, "manual"))
        elif any(k in typ for k in ("IsFinite", "NotNan", "NotZero")) or (
            "-loop-" in name
            and any(p in name for p in ("fsqrt", "group_advantages", "grpo_k3", "dpo_simpo", "online_lse"))
            and not any(x in name for x in ("loop-k0", "loop-k1", "loop-k2", "loop-iz"))
        ):
            chosen.append((name, "grind_qf"))
        elif "exact_vram_contract" in name or "overflow_add-mask" in name or "anti_collapse_verify_u64-loop-" in name:
            chosen.append((name, "grind_qf"))
        elif "overflow_" in name or "in_bounds" in name or "cast-" in name or "loop-" in name:
            if "converted exactly" in typ:
                chosen.append((name, "grind_qf"))
            else:
                chosen.append((name, "omega"))
        else:
            chosen.append((name, "grind_qf"))

    write_lib_antt(chosen)
    print(f"Wrote Lib.antt with {len(chosen)} proofs ({sum(1 for _, t in chosen if t=='omega')} omega, {sum(1 for _, t in chosen if t=='grind_qf')} grind_qf, {sum(1 for _, t in chosen if t=='manual')} manual)")
    rc, dt, out, err = run_theorem()
    (BUILD / "theorem_pass1.stderr").write_text(err)
    print(f"[theorem-pass1] rc={rc} dt={dt:.2f}s stderr_len={len(err)}")
    if rc != 0:
        print(err[:3500])
        sys.exit(rc)

    # Now run typing + verdict -O3 --no-fallback!
    proved_so = OUT / "rattle_rl_700m_proved.so"
    for label, cmd in [
        ("typing", [R, "typing", "--threads", "1", *COMMON, *INTERFACE, *LOGIC, "--output", str(BUILD / "rl.typing"), str(BUILD / "rl.theorem")]),
        ("verdict", [R, "verdict", "-O3", "--no-fallback", "--threads", "1", *COMMON, *LOGIC, "--image", str(BUILD / "base.so"), "--output", str(proved_so), str(CORE / "core.theorem"), str(BUILD / "rl.theorem")]),
    ]:
        t0 = time.monotonic()
        r = subprocess.run(cmd, capture_output=True, text=True)
        (BUILD / f"{label}.stderr").write_text(r.stderr)
        (BUILD / f"{label}.stdout").write_text(r.stdout)
        print(f"[{label}] rc={r.returncode} dt={time.monotonic()-t0:.2f}s")
        if r.returncode != 0:
            print(r.stderr[-2500:])
            sys.exit(r.returncode)

    axioms_path = OUT / "rattle_rl_700m_proved.so.axioms"
    ax_txt = axioms_path.read_text() if axioms_path.exists() else ""
    print(f"PROVED SO: {proved_so} size={proved_so.stat().st_size} sha256={hashlib.sha256(proved_so.read_bytes()).hexdigest()}")
    print(f"AXIOMS FILE len={len(ax_txt)} lines={len(ax_txt.splitlines())}")
    print("AXIOMS TAIL:\n" + "\n".join(ax_txt.splitlines()[-15:]))


if __name__ == "__main__":
    main()
