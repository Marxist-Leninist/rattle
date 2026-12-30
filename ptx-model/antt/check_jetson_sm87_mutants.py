#!/usr/bin/env python3
# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify PTXModel.JetsonSM87 passes cleanly (0 axioms, 0 holes) and rejects broken mutants."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent

MUTANTS = [
    (
        "sm75_claims_bf16",
        "pub sm75_rejects_bf16 : supportsBF16 75 ≡ false",
        "pub sm75_rejects_bf16 : supportsBF16 75 ≡ true",
    ),
    (
        "sm87_claims_hopper_bf16",
        "pub sm87_not_hopper_bf16 : usesHopperBF16Native 87 ≡ false",
        "pub sm87_not_hopper_bf16 : usesHopperBF16Native 87 ≡ true",
    ),
    (
        "unaligned16_admitted",
        "pub unaligned16_rejected_8 : byteIndex16 8 ≡ none",
        "pub unaligned16_rejected_8 : byteIndex16 8 ≡ some 0",
    ),
    (
        "bf16_tile_oob",
        "pub bf16_tile_in_row : (row tile lane : ℕ) → tile < 64 → lane < 8 →",
        "pub bf16_tile_in_row : (row tile lane : ℕ) → tile < 65 → lane < 8 →",
    ),
    (
        "unified_reserve_broken",
        "pub unified_reserve_preserved : (avail reserve req : ℕ) →\n    reserve + req ≤ avail → reserve ≤ avail - req",
        "pub unified_reserve_preserved : (avail reserve req : ℕ) →\n    reserve + req ≤ avail + 1 → reserve ≤ avail - req",
    ),
    (
        "inflight_host_read_allowed",
        "pub host_read_blocked_while_inflight : (s : ℕ) → hostReadAllowed (afterLaunch s) ≡ false",
        "pub host_read_blocked_while_inflight : (s : ℕ) → hostReadAllowed (afterLaunch s) ≡ true",
    ),
]


def find_antt() -> str:
    env = os.environ.get("ANTT")
    if env and Path(env).is_file():
        return env
    for cand in (
        shutil.which("antt"),
        "/home/a/SSD/Builds/rattle-antt/release/antt",
        "/usr/local/bin/antt",
    ):
        if cand and Path(cand).is_file():
            return cand
    raise SystemExit("could not locate `antt` binary; set $ANTT")


def run_check(antt: str, proj: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [antt, "check", "--no-cache", str(proj)],
        capture_output=True,
        text=True,
        check=False,
    )


def main() -> int:
    antt = find_antt()
    clean = run_check(antt, HERE)
    if clean.returncode != 0:
        sys.stderr.write(clean.stdout + clean.stderr)
        raise SystemExit(f"clean PTXModel check failed (rc={clean.returncode})")
    combined = clean.stdout + clean.stderr
    if "0 rejected, 0 with holes" not in combined or "JetsonSM87.antt:" not in combined:
        raise SystemExit("unexpected clean check output:\n" + combined[-1200:])
    for line in combined.splitlines():
        if "JetsonSM87.antt:" in line or "library `PTXModel`:" in line or "libraries checked together" in line:
            print("[CLEAN]", line)

    src_text = (HERE / "src/JetsonSM87.antt").read_text(encoding="utf-8")
    if re.search(r"(?m)^\s*(?:pub\s+)?(?:axiom|postulate)\b", src_text):
        raise SystemExit("JetsonSM87.antt must have 0 axioms")

    rejected = 0
    for name, needle, replacement in MUTANTS:
        assert needle in src_text, f"mutant needle missing: {name}"
        with tempfile.TemporaryDirectory(prefix=f"jetson_sm87_mut_{name}_") as td:
            tmp_root = Path(td)
            tmp_proj = tmp_root / "ptx-model/antt"
            shutil.copytree(HERE, tmp_proj)
            os.symlink(REPO / "antt", tmp_root / "antt")
            target_file = tmp_proj / "src/JetsonSM87.antt"
            target_file.write_text(src_text.replace(needle, replacement, 1), encoding="utf-8")
            res = run_check(antt, tmp_proj)
            if res.returncode == 0:
                raise SystemExit(f"MUTANT ESCAPED: {name}")
            rejected += 1
            print(f"[MUTANT REJECTED {rejected}/{len(MUTANTS)}] {name} (rc={res.returncode})")

    print(f"ALL PASS: clean 0-axiom/0-hole admitted + {rejected}/{len(MUTANTS)} negative mutants rejected.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
