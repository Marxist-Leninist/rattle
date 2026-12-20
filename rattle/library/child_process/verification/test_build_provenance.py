#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for build input binding, using synthetic proof receipts.

The receipt loader and fingerprint implementation are the actual lifecycle
runner. These tests do not invoke a prover and make no theorem claim.
"""
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


guard = load(HERE / "build_provenance.py", "build_provenance_tests")
helper = load(HERE / "rattle_lifecycle/verify.py", "lifecycle_provenance_tests")


class BuildProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="rattle-build-inputs-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.child = self.root / "child_process"
        self.proof = self.child / "verification/rattle_lifecycle"
        self.proof.mkdir(parents=True)
        (self.child / "src").mkdir()
        shutil.copyfile(HERE / "rattle_lifecycle/verify.py", self.proof / "verify.py")
        (self.proof / "Lib.antt").write_text("-- synthetic rules\n")
        (self.child / "src/lifecycle.rt").write_text("// synthetic helper\n")
        self.library = self.root / "library"
        for name in guard.BUILD_CRATES:
            path = self.library / name / "src"
            path.mkdir(parents=True)
            (path / "lib.rt").write_text("// " + name + " fixture\n")
        for name in ("specs", "proofs", "strict"):
            path = self.library / "core" / name
            path.mkdir()
            (path / "Lib.antt").write_text("-- synthetic " + name + "\n")
        self.compiler = self.root / "compiler"
        self.compiler.write_text("#!/bin/sh\nexit 0\n")
        self.compiler.chmod(0o700)
        core_sources = {name: ({"missing": True} if name == "lemmas"
                              else helper.tree_fingerprint(self.library / "core" / name))
                        for name in guard.CORE_INPUTS}
        self.receipt = {
            "status": "passed", "same_production_bytes": True,
            "scope": "production_lifecycle_helper_theorem_and_typing_given_core_contracts",
            "steps": [{"name": name, "accepted": True}
                      for name in sorted(helper.REQUIRED_PROOF_STEPS)],
            "proof_inputs_unchanged": True, "core_theorem_checked": False,
            "compiler_sha256": guard.digest(self.compiler),
            "verifier_sha256": guard.digest(self.proof / "verify.py"),
            "helper_sha256": guard.digest(self.child / "src/lifecycle.rt"),
            "proof_rules_sha256": guard.digest(self.proof / "Lib.antt"),
            "dependency_provenance": {
                "version": helper.PROVENANCE_VERSION, "core_sources": core_sources,
            },
        }
        self.save_receipt()

    def save_receipt(self):
        (self.proof / "receipt.json").write_text(json.dumps(self.receipt))

    def observe(self):
        return guard.collect(self.child, self.library, self.compiler)

    def command(self, *options):
        return subprocess.run([
            sys.executable, "-B", str(HERE / "build_provenance.py"),
            "--child-process", str(self.child), "--library", str(self.library),
            "--compiler", str(self.compiler), *map(str, options),
        ], capture_output=True, text=True)

    def test_matching_inputs_pass_and_record_no_new_theorem(self):
        snapshot = self.root / "observed.json"
        self.assertEqual(self.command("--record", snapshot).returncode, 0)
        self.assertEqual(self.command("--check", snapshot).returncode, 0)
        observed = json.loads(snapshot.read_text())
        self.assertFalse(observed["whole_native_verdict"])
        self.assertFalse(observed["core_theorem_checked"])

    def test_wrong_compiler_rejected(self):
        self.compiler.write_text("#!/bin/sh\nexit 1\n")
        with self.assertRaisesRegex(RuntimeError, "Rattle compiler"):
            self.observe()

    def test_changed_core_source_rejected(self):
        (self.library / "core/src/lib.rt").write_text("// changed\n")
        with self.assertRaisesRegex(RuntimeError, "core source"):
            self.observe()

    def test_added_core_source_rejected(self):
        (self.library / "core/src/extra.rt").write_text("// added\n")
        with self.assertRaisesRegex(RuntimeError, "core source"):
            self.observe()

    def test_changed_core_contract_rejected(self):
        (self.library / "core/specs/Lib.antt").write_text("-- changed\n")
        with self.assertRaisesRegex(RuntimeError, "core source"):
            self.observe()

    def test_changed_strict_overlay_rejected(self):
        (self.library / "core/strict/RawAlignment.antt").write_text("-- changed overlay\n")
        with self.assertRaisesRegex(RuntimeError, "core source"):
            self.observe()

    def test_added_optional_core_directory_rejected(self):
        (self.library / "core/lemmas").mkdir()
        with self.assertRaisesRegex(RuntimeError, "core source"):
            self.observe()

    def test_missing_fault_control_rejected(self):
        self.receipt["steps"] = [s for s in self.receipt["steps"] if s["name"] != "broken_gate"]
        self.save_receipt()
        with self.assertRaisesRegex(RuntimeError, "successful proof/control steps"):
            self.observe()

    def test_changed_verifier_rejected_before_import(self):
        (self.proof / "verify.py").write_text("raise AssertionError('must not import')\n")
        with self.assertRaisesRegex(RuntimeError, "lifecycle verifier"):
            self.observe()

    def test_changed_helper_rejected(self):
        (self.child / "src/lifecycle.rt").write_text("// changed\n")
        with self.assertRaisesRegex(RuntimeError, "lifecycle helper"):
            self.observe()

    def test_changed_noncore_source_during_build_rejected(self):
        snapshot = self.root / "observed.json"
        self.assertEqual(self.command("--record", snapshot).returncode, 0)
        (self.library / "std/src/lib.rt").write_text("// changed\n")
        result = self.command("--check", snapshot)
        self.assertEqual(result.returncode, 1)
        self.assertIn("recorded build observation", result.stderr)

    def test_rebound_receipt_during_build_rejected(self):
        snapshot = self.root / "observed.json"
        self.assertEqual(self.command("--record", snapshot).returncode, 0)
        self.compiler.write_text("#!/bin/sh\nexit 1\n")
        self.receipt["compiler_sha256"] = guard.digest(self.compiler)
        self.save_receipt()
        result = self.command("--check", snapshot)
        self.assertEqual(result.returncode, 1)
        self.assertIn("recorded build observation", result.stderr)

    def test_record_refuses_existing_path(self):
        snapshot = self.root / "observed.json"
        self.assertEqual(self.command("--record", snapshot).returncode, 0)
        before = snapshot.read_bytes()
        self.assertEqual(self.command("--record", snapshot).returncode, 1)
        self.assertEqual(snapshot.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
