#!/usr/bin/env python3
# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify LoopGateMath.antt with zero axioms/holes/warnings and reject 16 adversarial mutants."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent

MUTANTS = (
    # 1. Gate floor zero allows collapse
    (
        "gate_floor_zero_allows_collapse",
        "pub gate_guarded_nonzero_floor : (isNan : Bool) (s gMin gMax : ℕ) →\n    0 < gMin → gMin ≤ gMax → 0 < gateGuarded isNan s gMin gMax",
        "pub gate_guarded_nonzero_floor : (isNan : Bool) (s gMin gMax : ℕ) →\n    0 ≤ gMin → gMin ≤ gMax → 0 < gateGuarded isNan s gMin gMax",
    ),
    # 2. NaN not sanitized to floor
    (
        "gate_nan_not_sanitized",
        "pub gate_nan_revived_concrete : gateGuarded true 0 60 650 ≡ 60",
        "pub gate_nan_revived_concrete : gateGuarded true 0 60 650 ≡ 650",
    ),
    # 3. Strict convexity broken when gMax = 1000
    (
        "gate_convex_allows_unit_ceiling",
        "pub gate_guarded_strict_convex : (isNan : Bool) (s gMin gMax : ℕ) →\n    gMin ≤ gMax → gMax < 1000 → 0 < 1000 - gateGuarded isNan s gMin gMax",
        "pub gate_guarded_strict_convex : (isNan : Bool) (s gMin gMax : ℕ) →\n    gMin ≤ gMax → gMax ≤ 1000 → 0 < 1000 - gateGuarded isNan s gMin gMax",
    ),
    # 4. Strict interior ceiling broken when s = 1000
    (
        "gate_strict_ceil_allows_s1000",
        "pub gate_affine_strict_lt_ceil : (s gMin gMax : ℕ) →\n    s < 1000 → gMin < gMax → gateAffine s gMin gMax < gMax",
        "pub gate_affine_strict_lt_ceil : (s gMin gMax : ℕ) →\n    s ≤ 1000 → gMin < gMax → gateAffine s gMin gMax < gMax",
    ),
    # 5. Derivative dead-zone when s = 0
    (
        "gate_deriv_allows_s_zero",
        "pub gate_deriv_strictly_positive : (s gMin gMax : ℕ) →\n    0 < s → s < 1000 → gMin < gMax → 0 < gateDerivNum s gMin gMax",
        "pub gate_deriv_strictly_positive : (s gMin gMax : ℕ) →\n    0 ≤ s → s < 1000 → gMin < gMax → 0 < gateDerivNum s gMin gMax",
    ),
    # 6. Wrong midpoint evaluation
    (
        "gate_wrong_midpoint",
        "pub gate_midpoint_concrete : gateAffine 500 60 650 ≡ 355",
        "pub gate_midpoint_concrete : gateAffine 500 60 650 ≡ 350",
    ),
    # 7. Anti-collapse equilibrium holds without condition (weakened bound)
    (
        "anti_collapse_weakened_hypothesis",
        "pub anti_collapse_equilibrium : (m delta lam s : ℕ) →\n    m * delta * s + 2 * lam * s < lam * 1000 →\n    collapseForce m delta s < barrierRestore lam s",
        "pub anti_collapse_equilibrium : (m delta lam s : ℕ) →\n    m * delta * s + 2 * lam * s ≤ lam * 1000 →\n    collapseForce m delta s < barrierRestore lam s",
    ),
    # 8. Barrier bounded fails without s <= 1000
    (
        "barrier_unbounded_without_s_cap",
        "pub barrier_grad_bounded : (isNan : Bool) (lam s : ℕ) →\n    s ≤ 1000 → barrierAbsScaled isNan lam s ≤ lam",
        "pub barrier_grad_bounded : (isNan : Bool) (lam s : ℕ) →\n    s ≤ 2000 → barrierAbsScaled isNan lam s ≤ lam",
    ),
    # 9. Barrier non-zero at midpoint
    (
        "barrier_nonzero_at_midpoint",
        "pub barrier_zero_at_midpoint : (lam : ℕ) → barrierAbsScaled false lam 500 ≡ 0",
        "pub barrier_zero_at_midpoint : (lam : ℕ) → barrierAbsScaled false lam 500 ≡ lam",
    ),
    # 10. Per-token hinge false non-flip claim
    (
        "per_token_hinge_reversed_claim",
        "pub per_token_hinge_sign_flip_counterexample :\n    tokMaskedNeg false 4 false 4 true 0 true 0 <\n    tokMaskedPos false 0 false 0 true 2 true 3",
        "pub per_token_hinge_sign_flip_counterexample :\n    tokMaskedPos false 0 false 0 true 2 true 3 <\n    tokMaskedNeg false 4 false 4 true 0 true 0",
    ),
    # 11. Sequence-mean hinge claims strict sign even when inactive
    (
        "seq_hinge_strict_when_inactive",
        "pub seq_hinge_never_flips_sign : (act : Bool) (neg pos : ℕ) →\n    pos < neg → seqHingePos act pos ≤ seqHingeNeg act neg",
        "pub seq_hinge_never_flips_sign : (act : Bool) (neg pos : ℕ) →\n    pos < neg → seqHingePos act pos < seqHingeNeg act neg",
    ),
    # 12. Ignore index leaks gradient
    (
        "ignore_index_leaks_weight",
        "pub seq_hinge_ignore_index_zero : (w : ℕ) → ignoreIndexMask 100 w ≡ 0",
        "pub seq_hinge_ignore_index_zero : (w : ℕ) → ignoreIndexMask 100 w ≡ w",
    ),
    # 13. Projected momentum fails to clear floor downward latch
    (
        "projected_momentum_keeps_floor_latch",
        "pub floor_clears_downward_latch : projectMomentumDir 1 1 ≡ 0",
        "pub floor_clears_downward_latch : projectMomentumDir 1 1 ≡ 1",
    ),
    # 14. Projected momentum destroys floor upward escape
    (
        "projected_momentum_kills_upward_escape",
        "pub floor_preserves_upward_escape : projectMomentumDir 1 2 ≡ 2",
        "pub floor_preserves_upward_escape : projectMomentumDir 1 2 ≡ 0",
    ),
    # 15. Budget scaling distorts within-budget gates
    (
        "budget_distorts_within_budget",
        "pub orin_k6_overshoot_damped : budgetScale 300 1500 500 ≡ 100",
        "pub orin_k6_overshoot_damped : budgetScale 300 1500 500 ≡ 300",
    ),
    # 16. Governed LR allows zero when lrMin = 0
    (
        "governed_lr_allows_zero_min",
        "pub governed_lr_nonzero : (baseLr multPct lrMin lrMax : ℕ) →\n    0 < lrMin → lrMin ≤ lrMax → 0 < governedGateLr baseLr multPct lrMin lrMax",
        "pub governed_lr_nonzero : (baseLr multPct lrMin lrMax : ℕ) →\n    0 ≤ lrMin → lrMin ≤ lrMax → 0 < governedGateLr baseLr multPct lrMin lrMax",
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


def find_lib(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit)
    for cand in (
        HERE.parents[2] / "antt" / "lib",
    ):
        if (cand / "antt-project.json").is_file():
            return cand
    raise SystemExit("could not locate antt/lib directory; set --lib")


def check_source(antt: str, lib: Path, source: str) -> tuple[int, str, str]:
    with tempfile.TemporaryDirectory(prefix="loopgate-proof-") as td:
        root = Path(td)
        (root / "src").mkdir()
        (root / "src/Lib.antt").write_text(source, encoding="utf-8")
        cfg = {
            "name": "LoopGateMathProof",
            "src": "src",
            "native-extensions": ["nat"],
            "mounts": {"std": str(lib), "native": str(lib / "native")},
        }
        (root / "antt-project.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        proc = subprocess.run(
            [antt, "check", "--no-cache", "."],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=120,
        )
        return proc.returncode, proc.stdout, proc.stderr


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--antt", default=None)
    parser.add_argument("--lib", default=None)
    parser.add_argument("--skip-mutants", action="store_true")
    args = parser.parse_args()

    antt = find_antt(args.antt)
    lib = find_lib(args.lib)
    proof_path = HERE / "proof/src/Lib.antt"
    source = proof_path.read_text(encoding="utf-8")

    # Verify zero axioms/postulates/holes in source
    code_only = "\n".join(ln for ln in source.splitlines() if not ln.lstrip().startswith("--"))
    for forbidden in ("postulate ", "axiom ", "sorry", "?_"):
        if forbidden in code_only:
            raise SystemExit(f"forbidden token `{forbidden}` in {proof_path}")

    rc, out, err = check_source(antt, lib, source)
    combined = out + "\n" + err
    if rc != 0:
        raise SystemExit(f"positive check failed (rc={rc}):\n{combined}")
    if "warning:" in combined.lower():
        raise SystemExit(f"positive check produced warnings:\n{combined}")
    m = re.search(r"\./src/Lib\.antt:\s*(\d+)\s*declaration\(s\)\s*admitted,\s*0 rejected,\s*0 with holes", combined)
    if not m:
        raise SystemExit(f"could not parse admission summary:\n{combined}")
    admitted = int(m.group(1))

    mutants_rejected = 0
    if not args.skip_mutants:
        for name, needle, replacement in MUTANTS:
            if needle not in source:
                raise SystemExit(f"mutant `{name}` needle not found in {proof_path}")
            mutated = source.replace(needle, replacement, 1)
            mrc, mout, merr = check_source(antt, lib, mutated)
            if mrc == 0:
                raise SystemExit(f"MUTANT ACCEPTED (PROOF TOO WEAK): {name}\n{mout}\n{merr}")
            mutants_rejected += 1

    receipt = {
        "proof": str(proof_path.relative_to(HERE)),
        "proof_sha256": hashlib.sha256(proof_path.read_bytes()).hexdigest(),
        "admitted": admitted,
        "rejected": 0,
        "holes": 0,
        "axioms": 0,
        "warnings": 0,
        "mutants_tested": 0 if args.skip_mutants else len(MUTANTS),
        "mutants_rejected": mutants_rejected,
        "verdict": "PASS",
    }
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
