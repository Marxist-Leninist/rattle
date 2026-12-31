#!/usr/bin/env python3
# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Check CLBThreeNode.antt cleanly (0 axioms, 0 holes) and reject all 10 negative mutants."""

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
    (
        "oob_guard_removed",
        "braIf p 11,",
        "braIf p 2,",
        "dualMergeFusedExact",
    ),
    (
        "dual_fma_dropped",
        "fmaF32 acc bValue s0 acc,",
        "addU32 offset offset 0,",
        "dualMergeFusedExact",
    ),
    (
        "misaligned_accepted",
        "vec128MisalignedFaults :\n    runThreads clbVecCode (clbVecRegs 4) [ 0 ] clbVecMem 16 ≡ none",
        "vec128MisalignedFaults :\n    runThreads clbVecCode (clbVecRegs 4) [ 0 ] clbVecMem 16 ≡ some clbVecExpected",
        "vec128MisalignedFaults",
    ),
    (
        "zero_jetson_admitted",
        "ltb 0 normJet\n    && ltb 0 normW1",
        "leb 0 normJet\n    && ltb 0 normW1",
        "consensusRejectsZeroJetsonMotion",
    ),
    (
        "peer_disagree_admitted",
        "&& eqb dot12 1",
        "&& leb 0 dot12",
        "consensusRejectsPeerDisagreement",
    ),
    (
        "excess_boost_admitted",
        "&& leb boostAlphaPct 50",
        "&& leb boostAlphaPct 90",
        "consensusRejectsExcessiveBoost",
    ),
    (
        "neg_tensor_admitted",
        "&& eqb dotTensorPos 1",
        "&& leb 0 dotTensorPos",
        "perTensorRejectsNegative",
    ),
    (
        "offline_cap_broken",
        "ltb stepsDone 64",
        "leb stepsDone 64",
        "offlineCapEnforcedAt64",
    ),
    (
        "vast_busy_ignored",
        "&& eqb inferBusy 0 && eqb inferStaging 0",
        "&& leb 0 inferBusy && eqb inferStaging 0",
        "vastYieldsWhenInferBusy",
    ),
    (
        "vast_vram_guard_dropped",
        "leb 1950 freeMib",
        "leb 1000 freeMib",
        "vastYieldsWhenVramLow",
    ),
)


def find_antt(explicit: Path | None) -> Path:
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit)
    env_bin = os.environ.get("ANTT_BIN")
    if env_bin:
        candidates.append(Path(env_bin))
    found = shutil.which("antt")
    if found:
        candidates.append(Path(found))
    for parent in HERE.parents:
        candidates.append(parent / "antt/target/release/antt")
        candidates.append(parent / "prebuilt/antt")
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand.resolve()
    raise FileNotFoundError("antt executable not found; pass --antt or set ANTT_BIN")


def run_check(antt: Path, lib: Path, proof_src_dir: Path, clb_source: str) -> tuple[int, str]:
    with tempfile.TemporaryDirectory(prefix="clb3_antt_") as td:
        proj = Path(td) / "proj"
        shutil.copytree(proof_src_dir, proj / "src")
        (proj / "src/CLBThreeNode.antt").write_text(clb_source, encoding="utf-8")
        (proj / "antt-project.json").write_text(
            json.dumps(
                {
                    "name": "PTXModelV4",
                    "mounts": {
                        "native": str(lib / "native"),
                        "std": str(lib),
                    },
                    "native-extensions": ["nat"],
                },
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
        cmd = [str(antt), "check", "--no-cache", str(proj)]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        return res.returncode, res.stdout + "\n" + res.stderr


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--antt", type=Path, default=None)
    ap.add_argument("--lib", type=Path, default=None)
    args = ap.parse_args()

    antt = find_antt(args.antt)
    proof_src = HERE / "proof/src"
    clb_path = proof_src / "CLBThreeNode.antt"
    if not clb_path.is_file():
        raise FileNotFoundError(f"missing {clb_path}")

    lib = args.lib
    if lib is None:
        for parent in HERE.parents:
            cand = parent / "antt/lib"
            if cand.is_dir():
                lib = cand
                break
    if lib is None or not lib.is_dir():
        raise FileNotFoundError("antt/lib not found; pass --lib")
    lib = lib.resolve(strict=True)

    source = clb_path.read_text(encoding="utf-8")
    if re.search(r"(?m)^\s*(?:pub\s+)?(?:axiom|postulate)\b", source):
        raise SystemExit("CLBThreeNode.antt must contain 0 axioms/postulates")

    rc, out = run_check(antt, lib, proof_src, source)
    if rc != 0 or "CLBThreeNode.antt:" not in out or "0 rejected, 0 with holes" not in out:
        raise RuntimeError(f"clean AnTT check failed rc={rc}\n{out[-1600:]}")
    m_decl = re.search(r"CLBThreeNode\.antt:\s*(\d+)\s+declaration\(s\)\s+admitted,\s*0 rejected,\s*0 with holes", out)
    if not m_decl:
        raise RuntimeError(f"could not parse CLBThreeNode.antt admission line:\n{out[-1200:]}")
    declarations = int(m_decl.group(1))

    rejected = []
    for name, old, new, goal in MUTANTS:
        if source.count(old) != 1:
            raise ValueError(f"stale negative control {name}")
        mrc, mout = run_check(antt, lib, proof_src, source.replace(old, new, 1))
        focus = mout[mout.find("CLBThreeNode.antt:"):] if "CLBThreeNode.antt:" in mout else mout
        if mrc != 1 or "Parse:" in focus or "Scope:" in focus:
            raise RuntimeError(f"mutant {name} failed unexpectedly (rc={mrc}):\n{focus[-1200:]}")
        if goal not in focus:
            raise RuntimeError(f"mutant {name} did not trip expected goal {goal}:\n{focus[-1200:]}")
        rejected.append(name)

    print(
        json.dumps(
            {
                "status": "PASS",
                "verdict": "accepted",
                "declarations": declarations,
                "axioms": 0,
                "holes": 0,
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
