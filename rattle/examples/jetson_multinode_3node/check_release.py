#!/usr/bin/env python3
# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify the jetson_multinode_3node source package without a GPU, binary execution, or network access."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = Path("rattle/examples/jetson_multinode_3node")


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise SystemExit(msg)


def digest(file: Path) -> str:
    require(file.is_file() and not file.is_symlink(), f"missing or redirected path {file.name}")
    return hashlib.sha256(file.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def check(folder: Path) -> dict:
    report = json.loads((folder / "manifest.json").read_bytes())
    files = report["files"]
    for name, expected in files.items():
        path = folder / name
        require(path.resolve().is_relative_to(folder.resolve()), f"invalid manifest path {name}")
        require(digest(path) == expected, f"unexpected contents in {name}")
        if name.endswith(".py"):
            ast.parse(path.read_bytes(), filename=name)

    sm87 = (folder / "sm_87.ptx").read_text(encoding="utf-8")
    require(".target sm_87\n" in sm87 and sm87.count(".visible .entry ") == 5, "unexpected sm_87.ptx kernel list")
    sm75 = (folder / "sm_75.ptx").read_text(encoding="utf-8")
    require(".target sm_75\n" in sm75 and sm75.count(".visible .entry ") == 2, "unexpected sm_75.ptx kernel list")
    proof = (folder / "proof/src/CLBThreeNode.antt").read_text(encoding="utf-8")
    require(not re.search(r"(?m)^\s*(?:pub\s+)?(?:axiom|postulate)\b", proof), "CLBThreeNode.antt contains axiom/postulate")

    return {
        "files": len(files),
        "sm87_ptx_sha256": digest(folder / "sm_87.ptx"),
        "sm75_ptx_sha256": digest(folder / "sm_75.ptx"),
        "proof_sha256": digest(folder / "proof/src/CLBThreeNode.antt"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--peer", type=Path, action="append", default=[], help="another repository root")
    args = ap.parse_args()
    local = check(HERE)
    peers = []
    for root in args.peer:
        other = root.resolve(strict=True) / BASE
        require(digest(other / "manifest.json") == digest(HERE / "manifest.json"), f"manifest mismatch in {root}")
        peers.append(check(other))
    print(json.dumps({"local": local, "peers": peers}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
