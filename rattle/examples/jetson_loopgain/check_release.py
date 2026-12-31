# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify the source package without loading a GPU, executing binaries or downloading files."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

from certified_gates import REPORTS, require

HERE = Path(__file__).resolve().parent
BASE = Path("rattle/examples/jetson_loopgain")


def digest(file):
    require(file.is_file() and not file.is_symlink(), f"missing or redirected path {file.name}")
    return hashlib.sha256(file.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def read(file):
    return json.loads(file.read_bytes())


def check_files(folder, manifest):
    for name, expected in manifest.items():
        path = folder / name
        require(path.resolve().is_relative_to(folder.resolve()), "invalid manifest path")
        require(digest(path) == expected, f"unexpected contents in {name}")


def check(folder):
    report = read(folder / "manifest.json")
    check_files(folder, report["files"])
    require(report["reports"] == {name: sha for name, (sha, _) in REPORTS.items()}, "receipt pin mismatch")
    for name in report["files"]:
        if name.endswith(".py"):
            ast.parse((folder / name).read_bytes(), filename=name)
    src = (folder / "sm_87.ptx").read_text("utf8")
    require(".target sm_87\n" in src and src.count(".visible .entry ") == 5, "unexpected kernel list")
    result = {"files": len(report["files"]), "ptx": digest(folder / "sm_87.ptx"), "backend": "standalone"}
    if folder.parts[-3:] != BASE.parts:
        return result
    root = folder.parents[2]
    for name, pin in report["siblings"].items():
        other = folder.parent / name
        path = other / "manifest.json"
        require(digest(path) == pin, f"mismatched {name} example")
        manifest = read(path)
        if name == "jetson_multinode_3node":
            require(len(manifest["files"]) == 16, "incomplete three-node release")
            check_files(other, manifest["files"])
            result["three_node_files"] = len(manifest["files"])
        elif name == "jetson":
            check_files(other, manifest["files"])
            result["backend"] = "portable"
            if (root / "rattle/compiler/backend/ptx").exists() or (root / "rattle/compiler/cli/emit_ptx").exists():
                check_files(root, manifest["backend"])
                adapter = digest(root / "rattle/compiler/backend/ptx/src/lib.rt")
                require(adapter in manifest["adapters"], "unrecognized PTX host adapter")
                result["backend"] = manifest["adapters"][adapter]
        else:
            check_files(other, manifest)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--peer", type=Path, action="append", default=[], help="another repository root")
    args = parser.parse_args()
    result = check(HERE)
    peers = []
    for root in args.peer:
        other = root.resolve(strict=True) / BASE
        require(digest(other / "manifest.json") == digest(HERE / "manifest.json"), "release manifests differ")
        peers.append(check(other))
    print(json.dumps({"local": result, "peers": peers}, sort_keys=True))


if __name__ == "__main__":
    main()
