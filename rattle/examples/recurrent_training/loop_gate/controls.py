#!/usr/bin/env python3
# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Prove the gate library, run the driver and check type-correct wrong programs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
SOURCES = ("Rattle.json", "math/src/lib.rt", "math/proofs/Lib.antt", "src/main.rt", "proofs/Lib.antt")
CHANGES = [
    ("weighted_sum", "fresh as u64 * gate as u64", "prior as u64 * gate as u64"),
    ("blend", "numerator + 500000", "numerator + 499999"),
    ("retain", "n + 999999", "n + 999998"),
    ("trained", "pass < window as u16", "pass <= window as u16"),
    ("streak", "if !exposed { return prior; }", "if !exposed { return 0; }"),
    ("release", "if !inward { return false; }", "if inward { return false; }"),
    ("reverses", "    up < down", "    up <= down"),
    ("project_gate", "if ticks > high - current { return high; }",
     "if ticks > high - current { return current; }"),
]
EXPECTED = [
    "project 60001 60000", "blend 60000000 60", "retain 883600 883600", "trained false true",
    "streak 8 7", "release true false", "reversal true false",
]


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def require(ok, why):
    if not ok:
        raise ValueError(why)


def invoke(cwd, *args):
    command = [os.environ.get("CARGO_RATTLE", "cargo-rattle"), *args]
    p = subprocess.run(command, text=True, cwd=cwd, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, timeout=600, encoding="utf8")
    return p.returncode, p.stdout


def verify(out):
    out.mkdir(exist_ok=True, parents=True)
    pins = {file: digest(ROOT / file) for file in SOURCES}
    status, log = invoke(ROOT, "prove", "--no-cache")
    (out / "proof.log").write_text(log, encoding="utf8")
    require(status == 0 and "Proved `loop_gate`, `gate_check`" in log, log[-1800:])
    exe = ROOT / "target" / "prove" / "bin" / "gate_check"
    actual = subprocess.check_output([exe], text=True, timeout=10).splitlines()
    require(actual == EXPECTED, "unexpected program output")
    report = dict(compiler=invoke(ROOT, "--version")[1].strip(), files=pins, contracts=8,
                  stdout=actual, unconfined=["gate_check::main (argument parsing and output)"],
                  binary_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(), negative=[])
    original = (ROOT / "math/src/lib.rt").read_text(encoding="utf8")
    for name, before, after in CHANGES:
        require(original.count(before) == 1, f"bad mutation for {name}")
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            test = Path(tmp)
            for file in SOURCES:
                (test / file).parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(ROOT / file, test / file)
            (test / "math/src/lib.rt").write_text(original.replace(before, after, 1), encoding="utf8")
            rc, log = invoke(test, "check")
            require(rc == 0, log[-1600:])
            rc, log = invoke(test, "prove", "--no-cache")
            (out / f"{name}.log").write_text(log, encoding="utf8")
            require(rc != 0 and f"`{name}` has goals" in log and "goal " in log and
                    not any(w in log for w in ("ResourceLimit", "Parse:", "out of memory")), log[-1600:])
            report["negative"].append(dict(function=name, check=0, proof=rc, original=before, changed=after))
            print("Rejected", name, flush=True)
    status, log = invoke(ROOT, "status")
    (out / "status.log").write_text(log, encoding="utf8")
    require(status == 0 and "8 proved, 0 proved up to assumptions, 0 unproved" in log, log[-1200:])
    require(all(digest(ROOT / f) == h for f, h in pins.items()), "inputs changed during proof")
    require(report["binary_sha256"] == hashlib.sha256(exe.read_bytes()).hexdigest(), "binary changed")
    (out / "receipt.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print("Proved eight functions and rejected all eight mutations.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="directory for the receipt and proof logs")
    verify(parser.parse_args().out.resolve())
