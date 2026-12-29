# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for `cargo rattle prove --run-tests`."""

import argparse
import io
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest import mock

from test_build import make_compiler, write
from test_cargo_rattle import cargo_rattle, run_cargo_rattle
from test_prove import make_kit


def _prove_args(project_dir, compiler_dir, **overrides):
    base = dict(
        manifest_path=str(Path(project_dir) / "Rattle.json"),
        target_dir=None,
        compiler=str(compiler_dir),
        release=False,
        unchecked=False,
        features=[],
        all_features=False,
        no_default_features=False,
        locked=False,
        offline=False,
        quiet=False,
        verbose=False,
        jobs=None,
        lib=False,
        bin=None,
        package=[],
        recheck=False,
        no_cache=True,
        keep_proved=None,
        proved=None,
        check_kit=False,
        step_limit=None,
        message_format="human",
        no_values=False,
        no_unfold=False,
        unfold_seconds=cargo_rattle._UNFOLD_SECONDS,
        fill=False,
        fill_seconds=None,
        warnings="warn",
        no_lint_contracts=False,
        run_tests=False,
    )
    base.update(overrides)
    return argparse.Namespace(**base)


class ProveRunTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)

    def tearDown(self):
        self._td.cleanup()

    def _make_project(self, with_test=True):
        proj = self.tmp / "pkg"
        write(proj / "Rattle.json", '{"name": "pkg", "version": "0.1.0", "crates": {"pkg": {"root": "src/main.rt"}}}\n')
        src = "fn main() {}\n"
        if with_test:
            src += "\n#[test]\nfn it_works() {}\n"
        write(proj / "src/main.rt", src)
        comp = make_compiler(self.tmp / "compiler")
        make_kit(comp)
        return proj, comp

    def test_check_kit_rejects_run_tests(self):
        proj, comp = self._make_project()
        args = _prove_args(proj, comp, check_kit=True, run_tests=True)
        with self.assertRaises(SystemExit) as cm:
            cargo_rattle.cmd_prove(args)
        self.assertIn("--run-tests", str(cm.exception))

    def test_json_format_rejects_run_tests(self):
        proj, comp = self._make_project()
        args = _prove_args(proj, comp, message_format="json", run_tests=True)
        with self.assertRaises(SystemExit) as cm:
            cargo_rattle.cmd_prove(args)
        self.assertIn("--run-tests", str(cm.exception))

    def test_run_tests_runs_after_proof_and_suppresses_not_run_note(self):
        proj, comp = self._make_project(with_test=True)
        args = _prove_args(proj, comp, run_tests=True, bin="pkg", package=["dep"], offline=True)
        captured = []

        def fake_run_package_tests(targs):
            captured.append(targs)

        err = io.StringIO()
        with mock.patch.object(cargo_rattle.Prove, "run", return_value=([], {})), \
             mock.patch.object(cargo_rattle, "run_package_tests", side_effect=fake_run_package_tests), \
             redirect_stderr(err):
            cargo_rattle.cmd_prove(args)

        self.assertEqual(len(captured), 1)
        targs = captured[0]
        self.assertEqual(targs.manifest_path, str(proj / "Rattle.json"))
        self.assertEqual(targs.bin, ["pkg"])
        self.assertEqual(targs.package, [])
        self.assertTrue(targs.offline)
        self.assertFalse(targs.json)
        self.assertNotIn("`prove` ran no tests", err.getvalue())

    def test_default_prove_does_not_run_tests_and_keeps_note(self):
        proj, comp = self._make_project(with_test=True)
        args = _prove_args(proj, comp, run_tests=False)
        err = io.StringIO()
        with mock.patch.object(cargo_rattle.Prove, "run", return_value=([], {})), \
             mock.patch.object(cargo_rattle, "run_package_tests") as mock_tests, \
             redirect_stderr(err):
            cargo_rattle.cmd_prove(args)

        mock_tests.assert_not_called()
        self.assertIn("`prove` ran no tests", err.getvalue())

    def test_refused_proof_does_not_run_tests(self):
        proj, comp = self._make_project(with_test=True)
        args = _prove_args(proj, comp, run_tests=True)
        err = io.StringIO()
        with mock.patch.object(cargo_rattle.Prove, "run", side_effect=cargo_rattle.Refused("proof failed", 101)), \
             mock.patch.object(cargo_rattle, "run_package_tests") as mock_tests, \
             redirect_stderr(err):
            with self.assertRaises(SystemExit) as cm:
                cargo_rattle.cmd_prove(args)

        self.assertEqual(cm.exception.code, 101)
        mock_tests.assert_not_called()

    def test_failing_test_exits_nonzero(self):
        proj, comp = self._make_project(with_test=True)
        args = _prove_args(proj, comp, run_tests=True)
        err = io.StringIO()
        with mock.patch.object(cargo_rattle.Prove, "run", return_value=([], {})), \
             mock.patch.object(cargo_rattle, "run_package_tests", side_effect=SystemExit(cargo_rattle.FAILED)), \
             redirect_stderr(err):
            with self.assertRaises(SystemExit) as cm:
                cargo_rattle.cmd_prove(args)

        self.assertEqual(cm.exception.code, cargo_rattle.FAILED)

    def test_cli_help_lists_run_tests(self):
        code, out, _ = run_cargo_rattle("prove", "--help")
        self.assertEqual(code, 0)
        self.assertIn("--run-tests", out)


if __name__ == "__main__":
    unittest.main()
