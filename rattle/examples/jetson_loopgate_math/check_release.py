# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify the jetson_loopgate_math source package without loading a GPU or executing binaries."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = Path("rattle/examples/jetson_loopgate_math")


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise SystemExit(msg)


def digest(file: Path) -> str:
    require(file.is_file() and not file.is_symlink(), f"missing or redirected path {file.name}")
    return hashlib.sha256(file.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def check(folder: Path) -> dict:
    report = json.loads((folder / "manifest.json").read_bytes())
    for name, expected in report["files"].items():
        path = folder / name
        require(path.resolve().is_relative_to(folder.resolve()), f"invalid manifest path {name}")
        require(digest(path) == expected, f"unexpected contents in {name}")
        if name.endswith(".py"):
            ast.parse(path.read_bytes(), filename=name)
    sm87 = (folder / "sm_87.ptx").read_text("utf-8")
    sm75 = (folder / "sm_75.ptx").read_text("utf-8")
    require(".target sm_87\n" in sm87 and sm87.count(".visible .entry ") == 6, "unexpected sm_87 kernel list")
    require(".target sm_75\n" in sm75 and sm75.count(".visible .entry ") == 5, "unexpected sm_75 kernel list")
    require("tanh.approx.f32 " in sm87 and "tanh.approx.f32 " in sm75, "missing tanh.approx.f32")
    require("bf16" not in sm75, "sm_75.ptx must not contain BF16 instructions")
    result = {
        "files": len(report["files"]),
        "sm87_ptx": digest(folder / "sm_87.ptx"),
        "sm75_ptx": digest(folder / "sm_75.ptx"),
        "proof": digest(folder / "proof/src/Lib.antt"),
    }
    if folder.parts[-3:] == BASE.parts:
        root = folder.parents[2]
        ptx_proof = root / "ptx-model/antt/src/LoopGateMath.antt"
        if ptx_proof.is_file():
            require(digest(ptx_proof) == result["proof"], "ptx-model/antt/src/LoopGateMath.antt drifted from proof/src/Lib.antt")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--peer", type=Path, action="append", default=[], help="another repository root")
    args = parser.parse_args()
    local = check(HERE)
    peers = []
    for root in args.peer:
        other = root / BASE
        peer_res = check(other)
        require(peer_res == local, f"peer mismatch at {root}")
        peers.append(str(root))
    print(json.dumps({"local": local, "peers": peers}, sort_keys=True))


if __name__ == "__main__":
    main()
