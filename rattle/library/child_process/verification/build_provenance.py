#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Bind the checked native build to its existing lifecycle proof inputs.

This rechecks a receipt and its input identities; it does not rerun a theorem.
Core's theorem, compiler correctness and the hosted executable remain outside
this gate. Before/after byte observations do not exclude transient concurrent
changes between observations.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
BUILD_CRATES = ("core", "os", "access", "global", "alloc", "heap", "std")
CORE_INPUTS = ("src", "specs", "lemmas", "proofs", "strict")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def require_same(label, expected, actual):
    if expected != actual:
        raise RuntimeError("Checked-build input differs: " + label)


def collect(child_process, library, compiler):
    child_process = Path(child_process).resolve(strict=True)
    library = Path(library).resolve(strict=True)
    compiler = Path(compiler).resolve(strict=True)
    if not compiler.is_file() or not os.access(compiler, os.X_OK):
        raise RuntimeError("RATTLE must identify an executable compiler file")
    proof = child_process / "verification/rattle_lifecycle"
    receipt_path = proof / "receipt.json"
    receipt_bytes = receipt_path.read_bytes()
    prior = json.loads(receipt_bytes)
    if not isinstance(prior, dict):
        raise RuntimeError("Lifecycle receipt must be an object")
    verifier_path = proof / "verify.py"
    verifier_hash = digest(verifier_path)
    # Check the recorded identity before importing the existing receipt loader.
    require_same("lifecycle verifier", prior.get("verifier_sha256"), verifier_hash)
    spec = importlib.util.spec_from_file_location("checked_build_lifecycle", verifier_path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    require_same("lifecycle verifier during import", verifier_hash, digest(verifier_path))
    loaded, receipt_hash = helper.load_reuse_receipt(receipt_path)
    require_same("receipt during import", hashlib.sha256(receipt_bytes).hexdigest(), receipt_hash)
    require_same("receipt contents", prior, loaded)

    compiler_hash = digest(compiler)
    require_same("Rattle compiler", prior.get("compiler_sha256"), compiler_hash)
    helper_hash = digest(child_process / "src/lifecycle.rt")
    rules_hash = digest(proof / "Lib.antt")
    require_same("lifecycle helper", prior.get("helper_sha256"), helper_hash)
    require_same("lifecycle proof rules", prior.get("proof_rules_sha256"), rules_hash)

    core_sources = {}
    for name in CORE_INPUTS:
        path = library / "core" / name
        core_sources[name] = ({"missing": True}
                              if not path.exists() and not path.is_symlink()
                              else helper.tree_fingerprint(path))
    require_same("core source and contract inputs",
                 prior["dependency_provenance"].get("core_sources"), core_sources)
    # Non-core crates have no theorem claim here. Record their actual compilation
    # inputs so a persistent change during the checked build is also rejected.
    build_sources = {name: helper.tree_fingerprint(library / name / "src")
                     for name in BUILD_CRATES}
    require_same("core source during observation", core_sources["src"], build_sources["core"])
    require_same("lifecycle receipt after observation", receipt_hash, digest(receipt_path))
    require_same("lifecycle verifier after observation", verifier_hash, digest(verifier_path))
    require_same("Rattle compiler after observation", compiler_hash, digest(compiler))
    return {
        "schema": "rattle-checked-build-inputs-v1",
        "scope": "receipt validation and before/after input identities",
        "compiler_path": str(compiler),
        "compiler_sha256": compiler_hash,
        "library_path": str(library),
        "child_process_path": str(child_process),
        "lifecycle_receipt_sha256": receipt_hash,
        "lifecycle_verifier_sha256": verifier_hash,
        "lifecycle_helper_sha256": helper_hash,
        "lifecycle_rules_sha256": rules_hash,
        "core_sources": core_sources,
        "build_source_fingerprints": build_sources,
        "core_theorem_checked": prior.get("core_theorem_checked") is True,
        "whole_native_verdict": False,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--child-process", type=Path, required=True)
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--compiler", type=Path, required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", type=Path)
    mode.add_argument("--check", type=Path)
    a = p.parse_args()
    observed = collect(a.child_process, a.library, a.compiler)
    if a.record:
        with a.record.open("x") as out:
            json.dump(observed, out, indent=2, sort_keys=True)
            out.write("\n")
    else:
        require_same("recorded build observation", json.loads(a.check.read_text()), observed)
    print("PASS checked-build input identities; no new theorem asserted")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(1)
