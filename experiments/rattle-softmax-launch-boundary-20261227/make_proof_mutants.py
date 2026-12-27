#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate four valid-syntax wrong implementations with unchanged contracts.

Run each .rt through build_launch_guard.py with a fresh output directory. An
expected rejection counts only after bodies/object succeed and the actual
theorem checker rejects the implementation; generation is not that evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

MUTATIONS = [
    {
        "name": "elements_u32_overflow_accepted",
        "old": "if elements > 4294967295 { return -1; }",
        "new": "if elements > 4294967296 { return -1; }",
        "function": "rattle_launch_elements", "inputs": [1048576, 4096],
        "expected": -1, "mutated_value": 4294967296,
        "violated_property": "A 2^32 element count is accepted despite the u32 maximum.",
    },
    {
        "name": "grid_floor_drops_partial_cta",
        "old": "    (rows + 7) / 8\n", "new": "    rows / 8\n",
        "function": "rattle_launch_grid", "inputs": [9, 8],
        "expected": 2, "mutated_value": 1,
        "violated_property": "Floor division omits a partial final CTA.",
    },
    {
        "name": "adjacent_spans_misclassified_overlap",
        "old": "if a + a_bytes <= b { return 1; }",
        "new": "if a + a_bytes < b { return 1; }",
        "function": "rattle_launch_disjoint", "inputs": [0, 4, 4, 4],
        "expected": 1, "mutated_value": 0,
        "violated_property": "Adjacent half-open spans are incorrectly treated as overlapping.",
    },
    {
        "name": "inactive_tail_warp_accepted",
        "old": "if row >= rows { return -1; }",
        "new": "if row > rows { return -1; }",
        "function": "rattle_launch_small_row", "inputs": [0, 1, 1],
        "expected": -1, "mutated_value": 1,
        "violated_property": "The first row beyond the batch is incorrectly accepted.",
    },
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, default=Path(__file__).with_name("rattle_softmax_launch.rt"))
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    src = args.source.read_text()
    if args.output_dir.exists():
        ap.error("refusing to overwrite an existing mutation directory")
    for item in MUTATIONS:
        if src.count(item["old"]) != 1:
            ap.error(f"mutation anchor must occur exactly once: {item['name']}")
    args.output_dir.mkdir(parents=True)
    receipt = {"schema": "rattle.softmax.launch.source-mutants.v1",
               "status": "generated_not_proof_checked",
               "source_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
               "mutants": []}
    for item in MUTATIONS:
        body = src.replace(item["old"], item["new"], 1)
        path = args.output_dir / (item["name"] + ".rt")
        path.write_text(body)
        receipt["mutants"].append({**item, "file": path.name,
                                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                    "proof_rejection_observed": False})
    with (args.output_dir / "manifest.json").open("x") as f:
        json.dump(receipt, f, indent=2)
        f.write("\n")
    print(json.dumps({"status": receipt["status"], "mutants": len(receipt["mutants"]), "directory": str(args.output_dir)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
