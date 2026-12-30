#!/usr/bin/env python3
# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Check the jetson proof, then require each negative control to fail in the intended declaration."""
import argparse, hashlib, json, os, subprocess, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
MUTANTS = (
    ("pair", "2 * i + 1 < 2 * n", "2 * i + 2 < 2 * n", "pair_inside"),
    ("alias", "2 * i + x ≡ 2 * j + y", "i + x ≡ j + y", "unique_lane"),
    ("head", "i < 524288", "i < 524289", "head_inside"),
    ("duplicate", "i + k ≡ s + 16 * b", "i + j ≡ s + 16 * b", "window_unique"),
    ("lost_row", "(i + (r + 16 - i) ≡ r + 16)", "(i + (r + 16 - i) ≡ r + 15)", "covers_earlier"),
    ("threshold", "ltb limit peak", "ltb peak limit", "above_limit"),
    ("stale", "ltb old new", "ltb new old", "boundary"),
    ("mid_window", "eqb offset 0", "eqb offset 1", "boundary"),
)

def check(antt, lib, source):
    with tempfile.TemporaryDirectory(prefix="jetson-proof-") as td:
        root = Path(td)
        (root / "src").mkdir()
        (root / "src/Lib.antt").write_text(source, encoding="utf-8")
        config = {"name": "Jetson", "native-extensions": ["nat"],
                  "mounts": {"std": str(lib), "native": str(lib / "native")}}
        (root / "antt-project.json").write_text(json.dumps(config), encoding="utf-8")
        result = subprocess.run([antt, "check", "--no-cache", "-j", "1", str(root)],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", timeout=600)
        return result.returncode, result.stdout

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--antt", default=os.environ.get("ANTT", "antt"))
    parser.add_argument("--lib", type=Path, default=HERE.parents[2] / "antt/lib")
    args = parser.parse_args()
    source = (HERE / "proof/src/Lib.antt").read_text(encoding="utf-8")
    lib = args.lib.resolve(strict=True)
    rc, output = check(args.antt, lib, source)
    if rc or "Lib.antt: 16 declaration(s) admitted, 0 rejected, 0 with holes" not in output:
        raise RuntimeError(output[-1700:])
    hits = []
    for name, old, new, goal in MUTANTS:
        if source.count(old) != 1:
            raise ValueError("stale negative control " + name)
        rc, output = check(args.antt, lib, source.replace(old, new))
        focus = output[output.find("src/Lib.antt:"):]
        if (rc != 1 or goal not in focus or "Parse:" in focus or "Scope:" in focus
                or not any(t in focus for t in ["TypeMismatch", "Tactic", "goal"])):
            raise RuntimeError(name + "\n" + focus[-1400:])
        hits.append(name)
    print(json.dumps(dict(declarations=16, holes=0, rejected_mutations=hits,
                          source_sha256=hashlib.sha256(source.encode()).hexdigest())))

if __name__ == "__main__":
    main()
