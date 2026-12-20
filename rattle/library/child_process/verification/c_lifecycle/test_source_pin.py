#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for proof admission, not a replacement for the C proof.

The integration tests use labelled synthetic prover responses to exercise the
runner's entry and final acceptance gates without invoking external provers.
All synthetic receipts live in automatically removed temporary directories.
"""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import verify

REVIEWED = (HERE.parents[1] / "linux.c").read_bytes()
EXPECTED_SHA256 = "69a39446eda3df4e14fc53059b2001bb05588e173c7996dc43a1a0a4c2e4cd37"


def variants():
    return {
        "macro": REVIEWED.replace(
            b"void rt_child_release(int32_t fd) {",
            b"#define close(fd) (0)\nvoid rt_child_release(int32_t fd) {", 1),
        "signature": REVIEWED.replace(
            b"void rt_child_release(int32_t fd) {",
            b"void rt_child_release(uint32_t fd) {", 1),
        "header": REVIEWED.replace(
            b"#include <unistd.h>", b'#include "unreviewed_unistd.h"', 1),
    }


class ReviewedSourceTests(unittest.TestCase):
    def test_reviewed_source_is_accepted(self):
        self.assertEqual(verify.sha(REVIEWED), EXPECTED_SHA256)
        self.assertEqual(verify.require_reviewed_source(REVIEWED), EXPECTED_SHA256)

    def test_context_changes_can_leave_every_extracted_function_unchanged(self):
        # These are the false correspondences the old body-only gate missed.
        for label in ("macro", "header"):
            with self.subTest(label=label):
                changed = variants()[label]
                self.assertNotEqual(REVIEWED, changed)
                for name in verify.spec.FUNCTIONS:
                    old_body, _ = verify.extract(REVIEWED.decode(), name)
                    new_body, _ = verify.extract(changed.decode(), name)
                    self.assertEqual(old_body, new_body)
                with self.assertRaisesRegex(ValueError, "Unreviewed production translation unit"):
                    verify.require_reviewed_source(changed)

    def test_source_changes_fail_before_host_tools_or_extraction(self):
        for label, changed in variants().items():
            with self.subTest(label=label), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                source, output = root / "linux.c", root / "out"
                source.write_bytes(changed)
                argv = ["verify.py", "--source", str(source), "--out", str(output)]
                with mock.patch.object(sys, "argv", argv), \
                     mock.patch.object(verify, "linux_constants") as host, \
                     mock.patch.object(verify, "extract") as extract, \
                     mock.patch.object(verify, "run") as external, \
                     contextlib.redirect_stdout(io.StringIO()), \
                     contextlib.redirect_stderr(io.StringIO()):
                    result = verify.main()
                receipt = json.loads((output / "receipt.json").read_text())
                self.assertEqual(result, 1)
                self.assertFalse(receipt["accepted"])
                self.assertFalse(receipt["reviewed_source_checked_at_start"])
                self.assertFalse(receipt["reviewed_source_checked_at_finish"])
                self.assertEqual(receipt["reviewed_source_sha256"], EXPECTED_SHA256)
                self.assertEqual(receipt["source_sha256"], verify.sha(changed))
                self.assertIn("Unreviewed production translation unit", receipt["error"])
                host.assert_not_called()
                extract.assert_not_called()
                external.assert_not_called()

    def exercise_acceptance_gate(self, *, change_after_proof):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source, output = root / "linux.c", root / "out"
            source.write_bytes(REVIEWED)
            argv = ["verify.py", "--source", str(source), "--out", str(output)]

            def synthetic_prover(command, **kwargs):
                if "-version" in command:
                    return subprocess.CompletedProcess(
                        command, 0, "unit-test double; no formal proof performed\n", "")
                report_path = Path(command[command.index("-wp-report-json") + 1])
                names = command[command.index("-wp-fct") + 1].split(",")
                label = report_path.parent.name
                mutant = label in verify.spec.MUTATIONS
                records = {}
                for name in names:
                    goal = (verify.spec.MUTATIONS[label][3] if mutant
                            else name + "_synthetic_test_goal")
                    records[name] = {goal: {"wp:main": {
                        "total": 1, "valid": 0 if mutant else 1,
                        "unknown": 1 if mutant else 0,
                    }}}
                aggregate = {"total": len(names),
                             "valid": 0 if mutant else len(names),
                             "unknown": len(names) if mutant else 0}
                report_path.write_text(json.dumps({
                    "wp:global": {"wp:main": aggregate},
                    "wp:functions": records,
                }))
                if change_after_proof and label == list(verify.spec.MUTATIONS)[-1]:
                    source.write_bytes(variants()["macro"])
                return subprocess.CompletedProcess(command, 0, "synthetic gate-test output", "")

            with mock.patch.object(sys, "argv", argv), \
                 mock.patch.object(verify, "linux_constants", return_value={}), \
                 mock.patch.object(verify, "run", side_effect=synthetic_prover), \
                 contextlib.redirect_stdout(io.StringIO()), \
                 contextlib.redirect_stderr(io.StringIO()):
                result = verify.main()
            return result, json.loads((output / "receipt.json").read_text())

    def test_unchanged_source_passes_both_gates_with_synthetic_prover(self):
        result, receipt = self.exercise_acceptance_gate(change_after_proof=False)
        self.assertEqual(result, 0)
        self.assertTrue(receipt["accepted"])
        self.assertTrue(receipt["reviewed_source_checked_at_start"])
        self.assertTrue(receipt["reviewed_source_checked_at_finish"])
        self.assertEqual(receipt["source_sha256"], EXPECTED_SHA256)
        self.assertIn("no formal proof performed", receipt["frama_c_version"])

    def test_source_changed_after_proof_is_not_accepted(self):
        result, receipt = self.exercise_acceptance_gate(change_after_proof=True)
        self.assertEqual(result, 1)
        self.assertFalse(receipt["accepted"])
        self.assertTrue(receipt["reviewed_source_checked_at_start"])
        self.assertFalse(receipt["reviewed_source_checked_at_finish"])
        self.assertIn("Unreviewed production translation unit", receipt["error"])
        self.assertIn("no formal proof performed", receipt["frama_c_version"])


if __name__ == "__main__":
    unittest.main()
