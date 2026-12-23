#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Prepare actual Rattle goals; optional theorem/typing using completed proof."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
import sys

sys.dont_write_bytecode = True
here = Path(__file__).resolve().parent

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--proof", type=Path, help="Completed Lib.antt; omit for --trial goal generation.")
    a = ap.parse_args()
    compiler = Path(os.environ["RATTLE_BIN"]).resolve(strict=True)
    source = Path(os.environ["RATTLE_PROOF_SOURCE"]).resolve(strict=True)
    cache = Path(os.environ["RATTLE_CORE_CACHE"]).resolve(strict=True)
    default_helper = here.parents[1] / "library/child_process/verification/rattle_lifecycle/verify.py"
    helper = Path(os.environ.get("RATTLE_PROOF_HELPER", default_helper)).resolve(strict=True)
    spec = importlib.util.spec_from_file_location("rattle_proof_tools", helper)
    tools = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tools)
    with tempfile.TemporaryDirectory(prefix="rattle-freestanding-goals-") as directory:
        work = Path(directory)
        deps = cache / "core"
        common = [
            "--crate-name", "stack_contract", "--library-crates", "core", "--threads", "1",
            "--checked-logic", str(cache / "checked_logic"),
            "--interface", str(deps / "core.rti"), "--codegen-interface", str(deps / "core.rtc"),
            "--contracts", str(deps / "core.contracts"), *tools.make_logic(source, work),
        ]
        theorem, typing = work / "stack_contract.theorem", work / "stack_contract.typing"
        args = [str(compiler), "theorem", *common, "--output", str(theorem)]
        if not a.proof:
            # Trial output is not a proof receipt. Status and generated goals
            # are returned without pretending a theorem was checked.
            return subprocess.run(args + ["--trial", str(here / "stack_contract.rt")],
                                  cwd=work, timeout=120).returncode
        proof = a.proof.resolve(strict=True)
        subprocess.run(args + ["--antt", "Lib.antt=" + str(proof),
                               str(here / "stack_contract.rt")],
                       cwd=work, check=True, timeout=120)
        subprocess.run([str(compiler), "typing", *common, "--output", str(typing),
                        str(theorem)], cwd=work, check=True, timeout=120)
        print(json.dumps({"scope": "bounded stack arithmetic only",
                          "source": sha(here / "stack_contract.rt"),
                          "proof_source": sha(proof), "compiler": sha(compiler),
                          "theorem": sha(theorem), "typing": sha(typing)}, indent=2))
        return 0

if __name__ == "__main__":
    raise SystemExit(main())
