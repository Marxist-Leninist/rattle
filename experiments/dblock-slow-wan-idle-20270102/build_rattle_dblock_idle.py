#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build, formally prove (ZERO axioms, ZERO --unproved, -O3 --no-fallback),
and negative-mutant test `librattle_dblock_idle_v1_proved.so` on geth."""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

BASE = Path("/mnt/geth-vol1/agy-dblock-idle-20270102")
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
CRATE = "rattle_dblock_idle_v1"

COMMON = ["--crate-name", CRATE]
LOGIC = ["--checked-logic", VCHK, "--logic-hashes", HASHES]
for _name, _folder in PROF["logic"]:
    LOGIC += ["--logic", f"{_name}={_folder}"]
LOGIC += ["--logic", f"RattleLinuxHost={HOST_LOGIC}"]
INTERFACE = ["--interface", str(CORE / "core.rti"), "--contracts", str(CORE / "core.contracts")]

SPECLIB = "from RattleGenerated.Prelude use ThisTarget\nmod specs ⦃this_target : ThisTarget⦄ where\n"
INVARIANTS = "from RattleGenerated.Prelude use ThisTarget\nmod invariants ⦃this_target : ThisTarget⦄ where\n"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_cmd(label: str, cmd: list[str], allow_fail: bool = False):
    t0 = time.monotonic()
    p = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.monotonic() - t0
    print(f"[{label}] rc={p.returncode} dt={dt:.2f}s", flush=True)
    if p.returncode != 0 and not allow_fail:
        print("STDOUT:\n" + p.stdout[-3000:], flush=True)
        print("STDERR:\n" + p.stderr[-3000:], flush=True)
        sys.exit(p.returncode)
    return p.returncode, dt, p.stdout, p.stderr


def parse_goals(stderr_text: str) -> list[tuple[str, str]]:
    goals, seen, fn = [], set(), None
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
        "from Prim.Native.Nat use zero, suc, ℕ, ◌≤◌",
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
    src = BASE / "rattle_dblock_idle_v1.rt"
    (BASE / "SpecLib.antt").write_text(SPECLIB)
    (BASE / "Invariants.antt").write_text(INVARIANTS)

    run_cmd("bodies", [R, "bodies", *COMMON, "--interface", str(CORE / "core.rti"), "--codegen-interface", str(CORE / "core.rtc"), "--output", str(BUILD / "v1.rtb"), str(src)])
    run_cmd("object", [R, "object", "-O3", "--no-fallback", *COMMON, "--output", str(BUILD / "v1.rto"), str(BUILD / "v1.rtb")])
    run_cmd("imports", [R, "imports", "--library", *COMMON, "--output", str(BUILD / "v1.o"), str(CORE / "core.rto"), str(BUILD / "v1.rto")])
    run_cmd("shared_base", ["cc", "-shared", "-Wl,-z,nodelete", str(BUILD / "v1.o"), "-pthread", "-o", str(BUILD / "base.so")])

    rc_dry, _, _, err_dry = run_cmd(
        "theorem_dry",
        [
            R, "theorem", "--threads", "1", *COMMON, *INTERFACE, *LOGIC,
            "--spec", f"Lib.antt={BASE}/SpecLib.antt",
            "--antt", f"Invariants.antt={BASE}/Invariants.antt",
            "--output", str(BUILD / "v1_dry.theorem"), str(src),
        ],
        allow_fail=True,
    )
    goals = parse_goals(err_dry)
    if not goals and rc_dry != 0:
        print("DRY RUN FAILED:\n" + err_dry[:3500], flush=True)
        sys.exit(1)

    chosen = [(name, "grind" if any(k in name for k in ("overflow_mul", "overflow_add", "norm_cap", "edm_", "mem_budget")) else "omega") for name, typ in goals]
    write_lib_antt(chosen, BASE / "Lib.antt")
    print(f"Generated Lib.antt: {len(chosen)} obligations", flush=True)

    for attempt, fallback_tac in enumerate(("grind_qf", "grind"), 1):
        rc_th, _, _, err_th = run_cmd(
            f"theorem_{attempt}",
            [
                R, "theorem", "--threads", "1", *COMMON, *INTERFACE, *LOGIC,
                "--spec", f"Lib.antt={BASE}/SpecLib.antt",
                "--antt", f"Invariants.antt={BASE}/Invariants.antt",
                "--antt", f"Lib.antt={BASE}/Lib.antt",
                "--output", str(BUILD / "v1.theorem"), str(src),
            ],
            allow_fail=True,
        )
        if rc_th == 0:
            break
        failed = set(re.findall(r"\|\s+([A-Za-z0-9_]+-[A-Za-z0-9_-]+)\s+known\s*=", err_th))
        print(f"Attempt {attempt} failed goals ({len(failed)}): {sorted(failed)}", flush=True)
        if not failed:
            print(err_th[:3500], flush=True)
            sys.exit(1)
        chosen = [(n, fallback_tac if n in failed else t) for n, t in chosen]
        write_lib_antt(chosen, BASE / "Lib.antt")
    else:
        run_cmd(
            "theorem_final",
            [
                R, "theorem", "--threads", "1", *COMMON, *INTERFACE, *LOGIC,
                "--spec", f"Lib.antt={BASE}/SpecLib.antt",
                "--antt", f"Invariants.antt={BASE}/Invariants.antt",
                "--antt", f"Lib.antt={BASE}/Lib.antt",
                "--output", str(BUILD / "v1.theorem"), str(src),
            ],
        )

    proved_so = OUT / "librattle_dblock_idle_v1_proved.so"
    run_cmd("typing", [R, "typing", "--threads", "1", *COMMON, *INTERFACE, *LOGIC, "--output", str(BUILD / "v1.typing"), str(BUILD / "v1.theorem")])
    run_cmd("verdict", [R, "verdict", "-O3", "--no-fallback", "--threads", "1", *COMMON, *LOGIC, "--image", str(BUILD / "base.so"), "--output", str(proved_so), str(CORE / "core.theorem"), str(BUILD / "v1.theorem")])

    ax_p = OUT / "librattle_dblock_idle_v1_proved.so.axioms"
    ax_txt = ax_p.read_text() if ax_p.exists() else ""
    user_axioms = [l for l in ax_txt.splitlines() if re.match(r"^\s*(axiom|postulate|unproved|trust)\b", l)]
    export_lines = [l for l in ax_txt.splitlines() if l.startswith("export ")]
    assert len(user_axioms) == 0, f"UNEXPECTED USER AXIOMS: {user_axioms}"
    assert len(export_lines) == 7, f"Expected 7 C-ABI exports, got {len(export_lines)}"
    ax_lines = user_axioms

    # 7 deliberate adversarial negative mutants!
    orig_txt = src.read_text()
    mutants = [
        ("mut1_starve_pending_fresh", "|| pending_fresh != 0", "|| false"),
        ("mut2_allow_stale_after_delta_sent", "|| delta_sent_for_base != 0", "|| false"),
        ("mut3_bypass_prelude_age_bound", "&& prelude_age_steps <= max_prelude_age", "&& true"),
        ("mut4_bypass_bridge_age_90s", "if age_ms <= 90000\n        && bridge_replays_used == 0", "if true\n        && bridge_replays_used == 0"),
        ("mut5_inflate_unique_with_replay", "hub_fresh_tok + local_dblock_tok\n}", "hub_fresh_tok + local_dblock_tok + replay_tok\n}"),
        ("mut6_bypass_cos_drift_gate", "|| cos_shifted_bps < min_cos_shifted_bps", "|| false"),
        ("mut7_bypass_vram_budget", "if total <= free_budget_bytes { 1 } else { 0 }", "if true { 1 } else { 0 }"),
    ]
    mut_results = []
    for mname, old, new in mutants:
        assert old in orig_txt, f"mutant pattern missing: {mname}"
        mdir = NEG / mname
        mdir.mkdir(parents=True, exist_ok=True)
        msrc = mdir / "rattle_dblock_idle_v1.rt"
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

    # C-ABI differential oracle selftest (10,000+ cases)
    lib = ctypes.CDLL(str(proved_so))
    u64, i64 = ctypes.c_uint64, ctypes.c_int64
    lib.rattle_dblock_idle_decide.argtypes = [u64] * 16
    lib.rattle_dblock_idle_decide.restype = u64
    lib.rattle_dblock_credit_unique.argtypes = [u64, u64, u64]
    lib.rattle_dblock_credit_unique.restype = u64
    lib.rattle_dblock_credit_total.argtypes = [u64, u64, u64]
    lib.rattle_dblock_credit_total.restype = u64
    lib.rattle_dblock_edm_cskip_q16.argtypes = [u64, u64]
    lib.rattle_dblock_edm_cskip_q16.restype = u64
    lib.rattle_dblock_edm_loss_weight_q16.argtypes = [u64, u64, u64]
    lib.rattle_dblock_edm_loss_weight_q16.restype = u64
    lib.rattle_dblock_trust_region_q16.argtypes = [u64, u64, u64, u64, u64]
    lib.rattle_dblock_trust_region_q16.restype = u64
    lib.rattle_dblock_mem_budget_ok.argtypes = [u64, u64, u64, u64, u64]
    lib.rattle_dblock_mem_budget_ok.restype = u64

    import random
    rng = random.Random(20270102)
    oracle_checks = 0
    for _ in range(10000):
        conn, sess, base = rng.randint(0, 1), rng.randint(0, 1), rng.randint(0, 1)
        pf, ps, ds = rng.randint(0, 1), rng.randint(0, 1), rng.randint(0, 1)
        age, idle = rng.choice([0, 1500, 2000, 50000, 90000, 95000]), rng.choice([0, 1999, 2000, 15000, 55000])
        used = rng.randint(0, 1)
        fsteps = rng.randint(0, 5)
        rsteps = rng.randint(0, fsteps)
        sready = rng.randint(0, 1)
        lcap = rng.randint(0, 4)
        lsteps = rng.randint(0, lcap)
        page, mpage = rng.randint(0, 32), rng.randint(0, 24)
        got = lib.rattle_dblock_idle_decide(conn, sess, base, pf, ps, ds, age, idle, used, fsteps, rsteps, sready, lsteps, lcap, page, mpage)
        if not (conn and sess and base and not pf and not ps and not ds and idle >= 2000):
            exp = 0
        elif sready and page <= mpage and lsteps < lcap:
            exp = 1
        elif age <= 90000 and not used and rsteps < fsteps:
            exp = 2
        else:
            exp = 0
        assert got == exp
        oracle_checks += 1

    for _ in range(2000):
        hf, ld, rp = rng.randint(0, 10**9), rng.randint(0, 10**9), rng.randint(0, 10**9)
        assert lib.rattle_dblock_credit_unique(hf, ld, rp) == hf + ld
        assert lib.rattle_dblock_credit_total(hf, ld, rp) == hf + ld + rp
        sig = rng.randint(1310, 524288)
        sd = rng.randint(16384, 131072)
        cs = lib.rattle_dblock_edm_cskip_q16(sig, sd)
        assert 0 <= cs <= 65536
        lw = lib.rattle_dblock_edm_loss_weight_q16(sig, sd, 262144)
        assert 1 <= lw <= 262144
        inorm, hnorm, mr = rng.randint(0, 500000), rng.randint(0, 500000), rng.randint(0, 65536)
        cb, mcb = rng.randint(0, 20000), rng.randint(5000, 15000)
        tr = lib.rattle_dblock_trust_region_q16(inorm, hnorm, mr, cb, mcb)
        assert tr <= 65536
        if cb < mcb:
            assert tr == 0
        assert (tr * inorm) <= ((hnorm * mr) // 65536) * 65536
        oracle_checks += 5

    receipt = {
        "crate": CRATE,
        "toolchain": str(TC),
        "proved_so": str(proved_so),
        "proved_so_bytes": proved_so.stat().st_size,
        "proved_so_sha256": sha256_file(proved_so),
        "source_sha256": sha256_file(src),
        "obligations_proved": len(chosen),
        "unproved_flag_used": False,
        "fallback_used": False,
        "global_axioms": len(ax_lines),
        "negative_mutants_total": len(mut_results),
        "negative_mutants_rejected": sum(1 for m in mut_results if m["rejected"]),
        "negative_mutants": mut_results,
        "oracle_checks_passed": oracle_checks,
    }
    (OUT / "rattle_dblock_idle_v1_receipt.json").write_text(json.dumps(receipt, indent=2))
    print("ALL PROOFS + TYPING + VERDICT + 7/7 MUTANTS + 20,000 ORACLE CHECKS PASSED!", flush=True)
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
