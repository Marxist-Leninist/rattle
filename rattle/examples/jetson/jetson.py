#!/usr/bin/env python3
# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""One offline entry point for Rattle, RAF and standalone Jetson deployments."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
LOCATION = Path("rattle/examples/jetson")
TARGETS = ["sm_70", "sm_75", "sm_80", "sm_87", "sm_90"]


def verify(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(path):
    # The package and all backend files are text, including the PTX.
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def verify_tree(package, required=False):
    manifest = json.loads((package / "manifest.json").read_bytes())
    verify(manifest["schema"] == 1 and manifest["targets"] == TARGETS, "target list changed")
    for name, expected in manifest["files"].items():
        verify(digest(package / name) == expected, f"changed Jetson file {name}")
    result = {"version": manifest["version"], "ptx": digest(package / "sm_87.ptx")}
    result["backend"] = "portable"
    if len(package.parents) >= 3 and package.parts[-3:] == LOCATION.parts:
        tree = package.parents[2]
        if (tree / "rattle/compiler/backend/ptx").exists() or (tree / "rattle/compiler/cli/emit_ptx").exists():
            for name, expected in manifest["backend"].items():
                verify(digest(tree / name) == expected, f"changed backend source {name}")
            key = digest(tree / "rattle/compiler/backend/ptx/src/lib.rt")
            verify(key in manifest["adapters"], "unknown public library entry point")
            result["backend"] = manifest["adapters"][key]
    verify(not required or result["backend"] != "portable", "native PTX source tree required")
    return result


def check_schedule():
    from row_order import coordinates, can_switch
    seen = 0
    for start in range(1, 25001, 16):
        end = min(25000, start + 15)
        block = set()
        for j in range(start, end + 1):
            rows = coordinates(j, 1, 25000)
            verify(len(rows) == 16, "wrong batch size")
            for i, (source, row) in enumerate(rows):
                if end - start < 15:
                    verify((source, row) == (j, i), "partial window reordered")
                else:
                    verify(source == start + i and (row - i) % 16 == j - start, "wrong inverse")
            block.update(rows)
        verify(block == {(s, i) for s in range(start, end + 1) for i in range(16)}, "lost or repeated row")
        seen += len(block)
    verify(can_switch(1, 2, 0, 16, 1, True), "boundary refused")
    for args in [(2,2,0,16,1,True), (1,2,1,16,1,True), (1,2,0,15,1,True),
                 (1,2,0,16,1,False), (True,2,0,16,1,True)]:
        verify(not can_switch(*args), "invalid change admitted")
    return seen


def executable(name):
    file = shutil.which(str(name))
    if not file:
        raise FileNotFoundError(f"executable unavailable: {name}")
    return Path(file).resolve()


def run(args, work):
    return subprocess.run(args, cwd=work, check=True, stdout=subprocess.PIPE,
                          encoding="utf-8", timeout=900).stdout.strip()


def regenerate(args, work):
    compiler = executable(args.rattle)
    emitter = executable(args.emit_ptx)
    std = args.std.resolve() if args.std else compiler.parent / "std"
    host = args.host or ("x86_64-windows" if os.name == "nt" else "x86_64-linux")
    targets = run([emitter, "--print", "target-list"], work).split()
    verify(targets == TARGETS, f"wrong emit_ptx target list {targets}")
    run([compiler, "bodies", "--target", host, "--library-crates", "core,os,access,heap,global,alloc,std",
         "--crate-name", "jetson", "--output", "jetson.bodies", "--interface", std / "core.interface",
         "--codegen-interface", std / "core.codegen-interface", HERE / "src/lib.rt"], work)
    out = work / "jetson.ptx"
    run([emitter, "--target", "sm_87", "--crate-name", "jetson", "--output", out,
         "jetson.bodies", std / "core.bodies"], work)
    verify(digest(out) == digest(HERE / "sm_87.ptx"), "source and reference PTX differ")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "build", "device"])
    parser.add_argument("--peer", type=Path, action="append", default=[], help="another repository root")
    parser.add_argument("--require-backend", action="store_true", help="reject standalone deployments")
    parser.add_argument("--prove", action="store_true", help="check the AnTT proof and all negative controls")
    parser.add_argument("--antt", default=os.environ.get("ANTT", "antt"))
    parser.add_argument("--lib", type=Path, help="AnTT standard library")
    parser.add_argument("--from-source", action="store_true", help="regenerate and compare the PTX first")
    parser.add_argument("--rattle", default="rattle")
    parser.add_argument("--emit-ptx", default="emit_ptx")
    parser.add_argument("--host", choices=["x86_64-windows", "x86_64-linux"])
    parser.add_argument("--std", type=Path, help="path to matching core interface and bodies")
    parser.add_argument("--ptxas", default="ptxas")
    parser.add_argument("--out", type=Path, help="new file for the assembled SM87 CUBIN")
    args = parser.parse_args()
    if args.action == "build" and not args.out:
        parser.error("build needs --out FILE")
    if args.action == "check" and args.out:
        parser.error("check writes no CUBIN")
    if args.out and args.out.exists():
        parser.error("choose a new --out path")
    report = verify_tree(HERE, args.require_backend)
    report["peers"] = []
    for root in args.peer:
        other = root.resolve(strict=True) / LOCATION
        verify(digest(other / "manifest.json") == digest(HERE / "manifest.json"), "peer manifest differs")
        report["peers"].append(verify_tree(other, args.require_backend)["backend"])
    report["rows"] = check_schedule()
    with tempfile.TemporaryDirectory(prefix="rattle-jetson-") as directory:
        work = Path(directory)
        if args.prove:
            command = [sys.executable, "-B", HERE / "check_proof.py", "--antt", executable(args.antt)]
            if args.lib:
                command.extend(["--lib", args.lib.resolve(strict=True)])
            report["proof"] = json.loads(run(command, work))
        ptx = regenerate(args, work) if args.from_source else HERE / "sm_87.ptx"
        report["regenerated"] = args.from_source
        if args.action != "check":
            binary = work / "jetson.cubin"
            run([executable(args.ptxas), "-O3", "-arch=sm_87", ptx, "-o", binary], work)
            data = binary.read_bytes()
            verify(data.startswith(b"\x7fELF"), "invalid ptxas output")
            report["cubin"] = hashlib.sha256(data).hexdigest()
            if args.action == "device":
                command = [sys.executable, "-B", HERE / "check_device.py", binary, "--sha256", report["cubin"]]
                report["device"] = json.loads(run(command, work))
            if args.out:
                with args.out.open("xb") as f:
                    f.write(data)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
