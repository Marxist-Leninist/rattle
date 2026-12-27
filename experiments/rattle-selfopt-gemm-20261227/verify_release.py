#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline verifier for the Rattle Proof-Guided Self-Optimizing Multi-Regime SM75 GEMM release."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    manifest = json.loads((ROOT / "RELEASE.json").read_text())
    files = manifest["files"]
    checked = 0
    for rel, info in sorted(files.items()):
        p = ROOT / rel
        assert p.exists(), f"Missing file: {rel}"
        raw = p.read_bytes()
        assert len(raw) == info["bytes"], f"Size mismatch: {rel}"
        assert hashlib.sha256(raw).hexdigest() == info["sha256"], f"SHA-256 mismatch: {rel}"
        checked += 1

    # Verify build receipt: strict 7 stages, zero unproved, zero fallback, zero axioms
    brec = json.loads((ROOT / "build_receipt.json").read_text())
    assert brec["zero_unproved"] is True
    assert brec["zero_fallback"] is True
    assert brec["zero_global_axioms"] is True
    stages = [s["stage"] for s in brec["steps"]]
    assert stages == ["bodies", "object", "imports", "shared-image", "theorem", "typing", "verdict"]
    assert all(s["returncode"] == 0 for s in brec["steps"])

    # Verify qualification report: 100% correctness, 100% poison-fill replay, proved selfopt selection, mutant rejection
    qrep = json.loads((ROOT / "qualification_report.json").read_text())
    assert qrep["proved_so_loaded"] is True
    assert qrep["correctness"]["all_passed"] is True
    assert qrep["replay_audit"]["all_passed"] is True
    for reg in ("tiny", "medium", "large"):
        sel = qrep["selfopt_selection"][reg]
        assert sel["used_proved_so"] is True
        assert sel["unproved_mutant_rejected"] is True
        assert sel["admitted_beats_c0"] is True

    print(json.dumps({
        "status": "PASSED",
        "files_verified": checked,
        "rattle_stages_passed": len(stages),
        "correctness_runs": qrep["correctness"]["total_runs"],
        "tensor_checks": qrep["correctness"]["total_tensor_checks"],
        "replay_checks": qrep["replay_audit"]["total_checks"],
        "exact_1x_index_vs_pytorch100": qrep["confirmatory_auto_selfopt"]["combined_index_exact_1x_vs_pytorch100"],
        "exact_20x_index_vs_pytorch100": qrep["confirmatory_auto_selfopt"]["combined_index_exact_20x_vs_pytorch100"],
        "large_index_vs_pytorch100": qrep["confirmatory_auto_selfopt"]["combined_index_large_vs_pytorch100"],
    }, indent=2))


if __name__ == "__main__":
    main()
