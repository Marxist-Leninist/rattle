# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Inspect an existing local certificate pair and test rejection without launching modified files."""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import json
import os
import shutil
from unittest.mock import patch
import certified_gates as gates


def run(path):
    expected = {"schedule_gate": 31, "serving_gate": 1}
    checked = gates.check_receipts(path)
    gates.require({k: r["expected_exit"] for k, r in checked.items()} == expected, "wrong receipts")
    count = 0
    with TemporaryDirectory() as tmp, patch.object(gates.subprocess, "run") as launch:
        base = Path(tmp).resolve()
        for name in gates.REPORTS:
            here = "cert_" + name
            (base / here).mkdir()
            for f in ("source.rt", "Proof.antt", "report.json", "program"):
                shutil.copyfile(path / here / f, base / here / f)
        gates.require(gates.check_receipts(base) == checked, "different copy")
        for name in gates.REPORTS:
            folder = base / ("cert_" + name)
            for f in ("source.rt", "Proof.antt", "report.json", "program"):
                p = folder / f
                original = p.read_bytes()
                for data in (b"", original[:-1] + bytes([original[-1] ^ 1])):
                    p.write_bytes(data)
                    try:
                        gates.verify_certified_arm64_gates(base)
                    except ValueError as exc:
                        gates.require("certificate" in str(exc), "unexpected refusal")
                        count += 1
                    else:
                        raise AssertionError("modified file accepted")
                    finally:
                        p.write_bytes(original)
                if os.name == "posix":
                    backup = p.with_suffix(".save")
                    p.rename(backup)
                    try:
                        p.symlink_to(backup.name)
                        try:
                            gates.verify_certified_arm64_gates(base)
                        except ValueError as exc:
                            gates.require("redirected" in str(exc), "wrong path handling")
                            count += 1
                        else:
                            raise AssertionError("redirected input accepted")
                    finally:
                        if p.is_symlink():
                            p.unlink()
                        backup.rename(p)
        launch.assert_not_called()
        gates.require(gates.check_receipts(base) == checked, "bad restoration")
    return {"rejected": count, "unexpected_launches": 0, "receipts": checked}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path)
    ap.add_argument("--exercise", action="store_true", help="also run the two pinned programs on ARM64 Linux")
    args = ap.parse_args()
    result = run(args.directory)
    if args.exercise:
        result["hardware"] = gates.verify_certified_arm64_gates(args.directory)
    print(json.dumps(result, sort_keys=True))
