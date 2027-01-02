#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build, formally prove (ZERO axioms, ZERO --unproved, -O3 --no-fallback),
and negative-mutant verify `librattle_weight_algebra_proved.so` on geth."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

BASE = Path("/mnt/geth-vol1/agy-rattle-weight-algebra-20270102")
BUILD = BASE / "build"
OUT = BASE / "out"
NEG = BASE / "neg_mutants"
TMP = BASE / "tmp"
for d in (BUILD, OUT, NEG, TMP):
    d.mkdir(parents=True, exist_ok=True)
os.environ["TMPDIR"] = str(TMP)

TC = Path("/opt/sg-private/rattle-verified-toolchain-20261226")
R = str(TC / "rattle-cdylib")
CORE = TC / "core_fma"
PROF = json.loads((TC / "logic_profile.json").read_text())
HOST_LOGIC = str(TC / "host_logic")
VCHK = str(TC / "checked_logic")
HASHES = str(TC / "verdict.hashes")
CRATE = "rattle_weight_algebra_v1"

COMMON = ["--crate-name", CRATE]
LOGIC = ["--checked-logic", VCHK, "--logic-hashes", HASHES]
for _name, _folder in PROF["logic"]:
    LOGIC += ["--logic", f"{_name}={_folder}"]
LOGIC += ["--logic", f"RattleLinuxHost={HOST_LOGIC}"]
INTERFACE = ["--interface", str(CORE / "core.rti"), "--contracts", str(CORE / "core.contracts")]

SPECLIB = "from RattleGenerated.Prelude use ThisTarget\nmod specs ⦃this_target : ThisTarget⦄ where\n"

INVARIANTS = """from RattleGenerated.Prelude use ThisTarget, ⊤, ◌≤◌, ◌*◌, ◌-◌
mod invariants ⦃this_target : ThisTarget⦄ where
from Rattle.rattle_weight_algebra_v1.crate.given use
    isqrt_ceil_u64-given,
    rattle_wa_gronwall_loop_bound_q16-given,
    rattle_wa_depth_consistency_gate-given,
    rattle_wa_w8a16_scale_lock_check-given,
    rattle_wa_int8_lattice_apply_revert-given,
    rattle_wa_nullspace_leak_certificate-given,
    rattle_wa_canonical_diff_validate-given,
    rattle_wa_single_neuron_feasibility_q16-given

abbrev pub isqrt_ceil_u64 {𝓁} : isqrt_ceil_u64-given {𝓁, 0}
isqrt_ceil_u64 = record {
    loop-step = λ s. s.lo ≤ s.hi × s.hi ≤ 100000000 × s.args.x ≤ s.hi * s.hi × s.step ≤ 27;
    loop-step-measure = λ s. 27 - s.step;
}

abbrev pub rattle_wa_gronwall_loop_bound_q16 {𝓁} : rattle_wa_gronwall_loop_bound_q16-given {𝓁, 0}
rattle_wa_gronwall_loop_bound_q16 = record {
    loop-j = λ s. s.acc ≤ 1000000000 × s.term ≤ 1000000000 × s.j ≤ s.args.k_loops;
    loop-j-measure = λ s. s.args.k_loops - s.j;
}

abbrev pub rattle_wa_depth_consistency_gate {𝓁} : rattle_wa_depth_consistency_gate-given {𝓁, 0}
rattle_wa_depth_consistency_gate = record {
    loop-k = λ s. s.k ≤ s.n;
    loop-k-measure = λ s. s.n - s.k;
}

abbrev pub rattle_wa_w8a16_scale_lock_check {𝓁} : rattle_wa_w8a16_scale_lock_check-given {𝓁, 0}
rattle_wa_w8a16_scale_lock_check = record {
    loop-j = λ s. s.changed ≤ s.j × s.j ≤ s.d;
    loop-j-measure = λ s. s.d - s.j;
}

abbrev pub rattle_wa_int8_lattice_apply_revert {𝓁} : rattle_wa_int8_lattice_apply_revert-given {𝓁, 0}
rattle_wa_int8_lattice_apply_revert = record {
    loop-k = λ s. s.k ≤ s.ne;
    loop-k-measure = λ s. s.ne - s.k;
    loop-m = λ s. s.l1 ≤ s.m * 254 × s.m ≤ s.ne;
    loop-m-measure = λ s. s.ne - s.m;
}

abbrev pub rattle_wa_nullspace_leak_certificate {𝓁} : rattle_wa_nullspace_leak_certificate-given {𝓁, 0}
rattle_wa_nullspace_leak_certificate = record {
    loop-r = λ s. s.max_dot ≤ 1000000000 × s.r ≤ s.nb;
    loop-r-measure = λ s. s.nb - s.r;
}

abbrev pub rattle_wa_canonical_diff_validate {𝓁} : rattle_wa_canonical_diff_validate-given {𝓁, 0}
rattle_wa_canonical_diff_validate = record {
    loop-k = λ s. s.l1 ≤ 1000000000000 × s.linf ≤ 1000000000 × s.k ≤ s.nu;
    loop-k-measure = λ s. s.nu - s.k;
}

abbrev pub rattle_wa_single_neuron_feasibility_q16 {𝓁} : rattle_wa_single_neuron_feasibility_q16-given {𝓁, 0}
rattle_wa_single_neuron_feasibility_q16 = record {
    loop-c = λ s. s.u_safe ≤ 67108864 × s.c ≤ s.nc;
    loop-c-measure = λ s. s.nc - s.c;
    loop-t = λ s. s.lo_s ≤ 134217728 × s.hi_s ≤ 134217728 × s.t ≤ s.nt;
    loop-t-measure = λ s. s.nt - s.t;
}
"""


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run_cmd(label: str, cmd: list[str], allow_fail: bool = False) -> tuple[int, float, str, str]:
    t0 = time.monotonic()
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    dt = time.monotonic() - t0
    (BUILD / f"{label}.stdout").write_text(r.stdout)
    (BUILD / f"{label}.stderr").write_text(r.stderr)
    print(f"[{label}] rc={r.returncode} dt={dt:.2f}s", flush=True)
    if r.returncode != 0 and not allow_fail:
        print((r.stdout + "\n" + r.stderr)[-3500:], flush=True)
        sys.exit(r.returncode)
    return r.returncode, dt, r.stdout, r.stderr


def parse_goals(stderr_text: str) -> list[tuple[str, str]]:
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


def write_lib_antt(chosen: list[tuple[str, str]], path: Path) -> None:
    lines = [
        "from RattleGenerated.Prelude use ThisTarget",
        "mod proofs ⦃this_target : ThisTarget⦄ where",
        "from Prim.Native.Nat use zero, suc, ℕ, ◌≤◌, ◌<◌, ◌+◌, ◌*◌, ◌-◌",
        "from std.Bool use true, false",
        "from std.Logic use inl, inr",
        "from std.Path use refl, sym, ◌≡◌",
        f"from Rattle.{CRATE}.crate.needs use",
    ]
    for idx, (name, _) in enumerate(chosen):
        comma = "," if idx < len(chosen) - 1 else ""
        lines.append(f"    {name}-goal{comma}")
    lines.append("")
    for name, tac in chosen:
        lines.append(f"pub {name} {{𝓁}} : {name}-goal {{𝓁}}\n{name} known = {tac}\n")
    path.write_text("\n".join(lines))


def main() -> None:
    src = BASE / "rattle_weight_algebra.rt"
    (BASE / "SpecLib.antt").write_text(SPECLIB)
    (BASE / "Invariants.antt").write_text(INVARIANTS)

    run_cmd("bodies", [R, "bodies", *COMMON, "--interface", str(CORE / "core.rti"), "--codegen-interface", str(CORE / "core.rtc"), "--output", str(BUILD / "wa.rtb"), str(src)])
    run_cmd("object", [R, "object", "-O3", "--no-fallback", *COMMON, "--output", str(BUILD / "wa.rto"), str(BUILD / "wa.rtb")])
    run_cmd("imports", [R, "imports", "--library", *COMMON, "--output", str(BUILD / "wa.o"), str(CORE / "core.rto"), str(BUILD / "wa.rto")])
    run_cmd("shared_base", ["cc", "-shared", "-Wl,-z,nodelete", str(BUILD / "wa.o"), "-pthread", "-o", str(BUILD / "base.so")])

    rc_dry, _, _, err_dry = run_cmd(
        "theorem_dry",
        [
            R, "theorem", "--threads", "1", *COMMON, *INTERFACE, *LOGIC,
            "--spec", f"Lib.antt={BASE}/SpecLib.antt",
            "--antt", f"Invariants.antt={BASE}/Invariants.antt",
            "--output", str(BUILD / "wa_dry.theorem"), str(src),
        ],
        allow_fail=True,
    )
    goals = parse_goals(err_dry)
    if not goals and rc_dry != 0:
        print("DRY RUN FAILED:\n" + err_dry[:3500], flush=True)
        sys.exit(1)

    chosen = []
    for name, typ in goals:
        if "isqrt_ceil" in name or "*" in typ or "int8_lattice_roundtrip" in name or "repro_hard_gate" in name:
            chosen.append((name, "grind"))
        else:
            chosen.append((name, "omega"))

    write_lib_antt(chosen, BASE / "Lib.antt")
    print(f"Generated Lib.antt: {len(chosen)} obligations", flush=True)

    rc_th, _, _, err_th = run_cmd(
        "theorem",
        [
            R, "theorem", "--threads", "1", *COMMON, *INTERFACE, *LOGIC,
            "--spec", f"Lib.antt={BASE}/SpecLib.antt",
            "--antt", f"Invariants.antt={BASE}/Invariants.antt",
            "--antt", f"Lib.antt={BASE}/Lib.antt",
            "--output", str(BUILD / "wa.theorem"), str(src),
        ],
        allow_fail=True,
    )
    if rc_th != 0:
        failed_names = set(re.findall(r"\|\s+([A-Za-z0-9_]+-[A-Za-z0-9_-]+)\s+known\s*=", err_th))
        print(f"Retrying {len(failed_names)} goals with grind/omega flip: {sorted(failed_names)}", flush=True)
        if failed_names:
            chosen2 = [(n, ("omega" if t == "grind" else "grind") if n in failed_names else t) for n, t in chosen]
            write_lib_antt(chosen2, BASE / "Lib.antt")
            rc_th2, _, _, err_th2 = run_cmd(
                "theorem_retry",
                [
                    R, "theorem", "--threads", "1", *COMMON, *INTERFACE, *LOGIC,
                    "--spec", f"Lib.antt={BASE}/SpecLib.antt",
                    "--antt", f"Invariants.antt={BASE}/Invariants.antt",
                    "--antt", f"Lib.antt={BASE}/Lib.antt",
                    "--output", str(BUILD / "wa.theorem"), str(src),
                ],
                allow_fail=True,
            )
            if rc_th2 != 0:
                failed2 = set(re.findall(r"\|\s+([A-Za-z0-9_]+-[A-Za-z0-9_-]+)\s+known\s*=", err_th2))
                print(f"Retry2 {len(failed2)} goals with grind_qf: {sorted(failed2)}", flush=True)
                chosen3 = [(n, "grind_qf" if n in failed2 else t) for n, t in chosen2]
                write_lib_antt(chosen3, BASE / "Lib.antt")
                run_cmd(
                    "theorem_retry2",
                    [
                        R, "theorem", "--threads", "1", *COMMON, *INTERFACE, *LOGIC,
                        "--spec", f"Lib.antt={BASE}/SpecLib.antt",
                        "--antt", f"Invariants.antt={BASE}/Invariants.antt",
                        "--antt", f"Lib.antt={BASE}/Lib.antt",
                        "--output", str(BUILD / "wa.theorem"), str(src),
                    ],
                )
        else:
            print(err_th[:3500], flush=True)
            sys.exit(1)

    proved_so = OUT / "librattle_weight_algebra_proved.so"
    run_cmd("typing", [R, "typing", "--threads", "1", *COMMON, *INTERFACE, *LOGIC, "--output", str(BUILD / "wa.typing"), str(BUILD / "wa.theorem")])
    run_cmd("verdict", [R, "verdict", "-O3", "--no-fallback", "--threads", "1", *COMMON, *LOGIC, "--image", str(BUILD / "base.so"), "--output", str(proved_so), str(CORE / "core.theorem"), str(BUILD / "wa.theorem")])

    ax_p = OUT / "librattle_weight_algebra_proved.so.axioms"
    ax_txt = ax_p.read_text() if ax_p.exists() else ""
    ax_lines = [l for l in ax_txt.splitlines() if l.strip()]
    user_axioms = [l for l in ax_lines if re.match(r"^(axiom|unproved|admit|postulate|foreign\s+fn)\b", l.strip())]
    export_lines = [l for l in ax_lines if l.startswith("export rattle_weight_algebra_v1::")]
    assert len(user_axioms) == 0, f"UNEXPECTED USER AXIOMS: {user_axioms}"
    assert len(export_lines) == 13, f"Expected 10 proved C-ABI exports, got {len(export_lines)}"
    print(f"PROVED SO: {proved_so} bytes={proved_so.stat().st_size} sha256={sha256_file(proved_so)} user_axioms=0 proved_exports={len(export_lines)}", flush=True)

    # 8 deliberate adversarial negative mutants (every one MUST be REJECTED by Rattle prover!)
    orig_txt = src.read_text()
    mutants = [
        ("mut1_gronwall_drop_overflow_guard",
         "if term > cap || acc > cap - term {\n                out_factor_q16[0] = cap;\n                out_bound_q16[0] = cap;\n                return 105;\n            }",
         "if false { return 105; }"),
        ("mut2_coda_wrong_factor",
         "let _k = k_loops;\n    65536",
         "let _k = k_loops;\n    131072"),
        ("mut3_depth_oob_loop",
         "while k < n {\n        let m = target_margins_q16[k];",
         "while k <= n {\n        let m = target_margins_q16[k];"),
        ("mut4_lattice_roundtrip_broken",
         "let reverted: i64 = applied - dq64;",
         "let reverted: i64 = applied - dq64 + 1;"),
        ("mut5_quant_survival_ignore_scale_lock",
         "if scale_locked != 1 || quant_margin_q16 < min_margin_q16 {\n        return 2;\n    }",
         "if quant_margin_q16 < min_margin_q16 {\n        return 2;\n    }"),
        ("mut6_wilson_drop_k_le_n_underflow",
         "if n == 0 || n > 10000 || k > n {",
         "if n == 0 || n > 10000 {"),
        ("mut7_wilson_break_zero_case",
         "if k == 0 {\n        out_lcb_bps[0] = 0;\n        return 0;\n    }",
         "if k == 0 {\n        out_lcb_bps[0] = 1;\n        return 1;\n    }"),
        ("mut8_repro_gate_ignore_control_reg",
         "let b2: u64 = if control_regressions > 0 { 4 } else { 0 };",
         "let b2: u64 = 0;"),
        ("mut9_1neuron_drop_infeasible_check",
         "if lo_s > hi_s {\n        out_witness_q16[0] = 0;\n        return 1;\n    }",
         "if false {\n        out_witness_q16[0] = 0;\n        return 1;\n    }"),
        ("mut10_path_gate_ignore_conc",
         "let f1: u64 = if !conc_ok { 2 } else { 0 };",
         "let f1: u64 = 0;"),
        ("mut11_manual_certify_bypass_ctrl_reg",
         "let b3: u64 = if control_regressions > 0 { 8 } else { 0 };",
         "let b3: u64 = 0;"),
    ]

    mut_results = []
    for mname, old, new in mutants:
        assert old in orig_txt, f"Mutant anchor not found: {mname}"
        mdir = NEG / mname
        mdir.mkdir(parents=True, exist_ok=True)
        msrc = mdir / "mut.rt"
        msrc.write_text(orig_txt.replace(old, new, 1))
        rc_m, dt_m, _, _ = run_cmd(
            f"neg_{mname}",
            [
                R, "theorem", "--threads", "1", *COMMON, *INTERFACE, *LOGIC,
                "--spec", f"Lib.antt={BASE}/SpecLib.antt",
                "--antt", f"Invariants.antt={BASE}/Invariants.antt",
                "--antt", f"Lib.antt={BASE}/Lib.antt",
                "--output", str(mdir / "m.theorem"), str(msrc),
            ],
            allow_fail=True,
        )
        assert rc_m != 0, f"NEGATIVE MUTANT {mname} UNEXPECTEDLY PASSED!"
        mut_results.append({"name": mname, "rc": rc_m, "dt_s": round(dt_m, 2), "rejected": True})

    receipt = {
        "crate": CRATE,
        "toolchain": str(TC),
        "rattle_cdylib_sha256": sha256_file(TC / "rattle-cdylib"),
        "proved_so": str(proved_so),
        "proved_so_bytes": proved_so.stat().st_size,
        "proved_so_sha256": sha256_file(proved_so),
        "source_sha256": sha256_file(src),
        "obligations_proved": len(chosen),
        "unproved_flag_used": False,
        "fallback_used": False,
        "user_axioms": len(user_axioms), "proved_c_abi_exports": len(export_lines), "c_abi_boundary_note_lines": len(ax_lines),
        "negative_mutants_total": len(mut_results),
        "negative_mutants_rejected": sum(1 for m in mut_results if m["rejected"]),
        "negative_mutants": mut_results,
    }
    (OUT / "rattle_weight_algebra_receipt.json").write_text(json.dumps(receipt, indent=2))
    print("ALL PROOFS + TYPING + VERDICT + 11/11 NEGATIVE MUTANTS PASSED!", flush=True)
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
