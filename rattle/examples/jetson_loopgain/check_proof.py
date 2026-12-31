#!/usr/bin/env python3
# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Check LoopGainRecurrence.antt cleanly (0 axioms, 0 holes, 0 warnings) and reject 12 negative mutants."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent

MUTANTS = (
    (
        "gate_floor_zero_allows_collapse",
        "pub clamp_nonzero_jacobian_floor : (is_nan : Bool) (x gmin gmax : ℕ) →\n    0 < gmin → gmin ≤ gmax → 0 < clampF32Model is_nan x gmin gmax",
        "pub clamp_nonzero_jacobian_floor : (is_nan : Bool) (x gmin gmax : ℕ) →\n    0 ≤ gmin → gmin ≤ gmax → 0 < clampF32Model is_nan x gmin gmax",
        "clamp_nonzero_jacobian_floor",
    ),
    (
        "nan_gate_not_sanitized_to_floor",
        "pub smartfast_nan_revived : clampF32Model true 9999 60 650 ≡ 60",
        "pub smartfast_nan_revived : clampF32Model true 9999 60 650 ≡ 9999",
        "smartfast_nan_revived",
    ),
    (
        "step0_discontinuity_breaks_healthy_gate",
        "pub smartfast_healthy_unchanged : clampF32Model false 120 60 650 ≡ 120",
        "pub smartfast_healthy_unchanged : clampF32Model false 120 60 650 ≡ 60",
        "smartfast_healthy_unchanged",
    ),
    (
        "convex_residual_allows_unit_gamma",
        "pub clamp_strictly_convex_residual : (is_nan : Bool) (x gmin gmax : ℕ) →\n    gmin ≤ gmax → gmax < 1000 → 0 < 1000 - clampF32Model is_nan x gmin gmax",
        "pub clamp_strictly_convex_residual : (is_nan : Bool) (x gmin gmax : ℕ) →\n    gmin ≤ gmax → gmax ≤ 1000 → 0 < 1000 - clampF32Model is_nan x gmin gmax",
        "clamp_strictly_convex_residual",
    ),
    (
        "dblock_1pass_claims_slot1_covered",
        "pub dblock_1pass_orphans_slot1 : fast2CoversSlot 1 1 ≡ false",
        "pub dblock_1pass_orphans_slot1 : fast2CoversSlot 1 1 ≡ true",
        "dblock_1pass_orphans_slot1",
    ),
    (
        "dblock_1pass_claims_slot3_covered",
        "pub dblock_1pass_orphans_slot3 : fast2CoversSlot 3 1 ≡ false",
        "pub dblock_1pass_orphans_slot3 : fast2CoversSlot 3 1 ≡ true",
        "dblock_1pass_orphans_slot3",
    ),
    (
        "no_k6_claims_slot4_covered",
        "pub no_k6_orphans_slot4 : (slotTrained 4 2 2 || slotTrained 4 4 2) ≡ false",
        "pub no_k6_orphans_slot4 : (slotTrained 4 2 2 || slotTrained 4 4 2) ≡ true",
        "no_k6_orphans_slot4",
    ),
    (
        "bptt2_claims_1_live_pass",
        "pub bptt2_live_passes_bounded : (k : ℕ) → livePasses k 2 ≤ 2",
        "pub bptt2_live_passes_bounded : (k : ℕ) → livePasses k 2 ≤ 1",
        "bptt2_live_passes_bounded",
    ),
    (
        "ignore_index_leaks_nonzero_weight",
        "pub ignore_index_zero_weight : (bw mw nll ref_nll margin : ℕ) →\n    effTokenWeight false bw mw nll ref_nll margin ≡ 0",
        "pub ignore_index_zero_weight : (bw mw nll ref_nll margin : ℕ) →\n    effTokenWeight false bw mw nll ref_nll margin ≡ bw",
        "ignore_index_zero_weight",
    ),
    (
        "degraded_deep_boost_missing_mw_pos",
        "pub degraded_deep_gets_boost : (bw mw nll ref_nll margin : ℕ) →\n    0 < mw → ref_nll < nll + margin →",
        "pub degraded_deep_gets_boost : (bw mw nll ref_nll margin : ℕ) →\n    0 ≤ mw → ref_nll < nll + margin →",
        "degraded_deep_gets_boost",
    ),
    (
        "pretrain_allows_frozen_sat_kref",
        "pub pretrain_forces_kref_zero : (req : ℕ) → effectiveKRef true req ≡ 0",
        "pub pretrain_forces_kref_zero : (req : ℕ) → effectiveKRef true req ≡ req",
        "pretrain_forces_kref_zero",
    ),
    (
        "cold_staging_leaks_when_warm_exists",
        "pub cold_staging_excluded_when_warm_exists : (h : ℕ) → 0 < h →\n    backendEligible true true false h ≡ false",
        "pub cold_staging_excluded_when_warm_exists : (h : ℕ) → 0 < h →\n    backendEligible true true false h ≡ true",
        "cold_staging_excluded_when_warm_exists",
    ),
)


def find_antt(explicit: str | None) -> str:
    if explicit and Path(explicit).is_file():
        return explicit
    for cand in (
        os.environ.get("ANTT"),
        shutil.which("antt"),
        "/usr/local/bin/antt",
    ):
        if cand and Path(cand).is_file():
            return cand
    raise SystemExit("could not locate `antt` binary; set --antt or $ANTT")


def check_source(antt: str, lib: Path, source: str, extra_report: bool = False) -> tuple[int, str, str]:
    with tempfile.TemporaryDirectory(prefix="loopgain-proof-") as td:
        root = Path(td)
        (root / "src").mkdir()
        (root / "src/Lib.antt").write_text(source, encoding="utf-8")
        cfg = {
            "name": "LoopGainProof",
            "src": "src",
            "native-extensions": ["nat"],
            "mounts": {"std": str(lib), "native": str(lib / "native")},
        }
        (root / "antt-project.json").write_text(json.dumps(cfg), encoding="utf-8")
        res = subprocess.run(
            [antt, "check", "--no-cache", "-j", "2", str(root)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=300,
        )
        rep_out = ""
        if extra_report and res.returncode == 0:
            rep = subprocess.run(
                [antt, "report", "--no-cache", str(root)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=300,
            )
            rep_out = rep.stdout
            if rep.returncode != 0:
                raise RuntimeError(f"antt report failed rc={rep.returncode}\n{rep_out[-1200:]}")
        return res.returncode, res.stdout, rep_out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--antt", default=None)
    ap.add_argument("--lib", type=Path, default=None)
    ap.add_argument("--source", type=Path, default=None)
    args = ap.parse_args()

    antt = find_antt(args.antt)
    src_path = args.source
    if src_path is None:
        for cand in (HERE / "proof/src/Lib.antt", HERE / "src/LoopGainRecurrence.antt", HERE / "LoopGainRecurrence.antt"):
            if cand.is_file():
                src_path = cand
                break
    if src_path is None or not src_path.is_file():
        raise ValueError("source .antt not found")

    lib = args.lib
    if lib is None:
        for cand in (HERE.parents[2] / "antt/lib", HERE.parents[1] / "antt/lib"):
            if cand.is_dir():
                lib = cand
                break
    if lib is None or not lib.is_dir():
        raise ValueError("antt/lib not found")
    lib = lib.resolve(strict=True)

    source = src_path.read_text(encoding="utf-8")
    if re.search(r"(?m)^\s*(?:pub\s+)?(?:axiom|postulate)\b", source):
        raise SystemExit("LoopGainRecurrence.antt must contain 0 axioms/postulates")

    rc, out, rep = check_source(antt, lib, source, extra_report=True)
    if rc != 0 or "Lib.antt: 54 declaration(s) admitted, 0 rejected, 0 with holes" not in out:
        raise RuntimeError(f"clean check failed rc={rc}\n{out[-1600:]}")
    if "warning:" in out[out.find("src/Lib.antt:"):]:
        raise RuntimeError("clean check emitted warnings:\n" + out[-1200:])

    rep_json = json.loads(rep)
    if rep_json.get("verdict") != "accepted":
        raise RuntimeError(f"unexpected report verdict: {rep_json.get('verdict')}")
    if rep_json.get("axioms") or rep_json.get("on_trust_by_module"):
        raise RuntimeError(f"unexpected axioms/trust in report: {rep_json}")

    rejected = []
    for name, old, new, goal in MUTANTS:
        if source.count(old) != 1:
            raise ValueError(f"stale negative control {name}")
        mrc, mout, _ = check_source(antt, lib, source.replace(old, new, 1))
        focus = mout[mout.find("src/Lib.antt:"):]
        if (
            mrc != 1
            or goal not in focus
            or "Parse:" in focus
            or "Scope:" in focus
            or not any(tok in focus for tok in ("TypeMismatch", "Tactic", "goal"))
        ):
            raise RuntimeError(f"mutant {name} failed unexpectedly (rc={mrc}):\n{focus[-1200:]}")
        rejected.append(name)

    print(
        json.dumps(
            {
                "status": "PASS",
                "verdict": rep_json["verdict"],
                "declarations": 54,
                "axioms": 0,
                "holes": 0,
                "warnings": 0,
                "rejected_mutations": rejected,
                "rejected_count": len(rejected),
                "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
