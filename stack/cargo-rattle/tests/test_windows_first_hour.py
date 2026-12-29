# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0

"""What a first hour on Windows ran into: what goes to a pipe is UTF-8, and a program that still runs, a folder
too deep to start a program from and a file in UTF-16 are each named for what they are. The system is faked, so
these run on every system.

Run: python3 -m unittest discover -s tests -v
"""

import contextlib
import io
import os
import subprocess
import unittest
from types import SimpleNamespace
from unittest import mock

from test_cargo_rattle import cargo_rattle


class Printed(unittest.TestCase):
    def written(self, windows, terminal, environ=()):
        raw = io.BytesIO()
        out = io.TextIOWrapper(raw, encoding="cp1252", newline="\n")
        out.isatty = lambda: terminal
        with mock.patch.object(cargo_rattle, "IS_WINDOWS", windows), \
                mock.patch.dict(os.environ, dict(environ), clear=True), \
                mock.patch.object(cargo_rattle.sys, "stdout", out), \
                mock.patch.object(cargo_rattle.sys, "stderr", out):
            cargo_rattle._safe_streams()
            out.write("J\u00f6rg")
            out.flush()
        return raw.getvalue()

    def test_a_pipe_of_windows_gets_utf8(self):
        self.assertEqual(self.written(True, False), "J\u00f6rg".encode("utf-8"))

    def test_a_console_elsewhere_and_a_chosen_encoding_stay(self):
        for case in ((True, True), (False, False), (True, False, {"PYTHONIOENCODING": "cp1252"})):
            self.assertEqual(self.written(*case), "J\u00f6rg".encode("cp1252"), case)


class Said(unittest.TestCase):
    def test_a_program_that_still_runs(self):
        error = PermissionError(13, "Access is denied", "C:\\p\\target\\debug\\p.exe")
        with mock.patch.object(cargo_rattle.os, "name", "nt"), \
                mock.patch.object(cargo_rattle.os.path, "abspath", str):
            self.assertIn("still running", cargo_rattle.explain_os_error(error))
            other = PermissionError(13, "Access is denied", "C:\\p\\Rattle.json")
            self.assertNotIn("still running", cargo_rattle.explain_os_error(other))

    def test_a_program_in_a_folder_too_deep_to_start_from(self):
        error = OSError(22, "The filename or extension is too long")
        error.winerror = 206
        program = "C:\\" + "c" * 260 + "\\q.exe"
        args = SimpleNamespace(rest=[])
        with mock.patch.object(cargo_rattle, "run_build",
                               return_value=(SimpleNamespace(quiet=True), [program])), \
                mock.patch.object(cargo_rattle, "_same_drive", return_value=False), \
                mock.patch.object(subprocess, "Popen", side_effect=error):
            with self.assertRaises(SystemExit) as stopped:
                cargo_rattle.cmd_run(args)
        self.assertIn("%d characters long" % len(program), str(stopped.exception))
        self.assertIn("--target-dir", str(stopped.exception))

    def test_fmt_names_utf16(self):
        for mark in (b"\xff\xfe", b"\xfe\xff"):
            text, why = cargo_rattle._fmt_decide(mark + "fn main() {}\r\n".encode("utf-16-le"))
            self.assertIsNone(text)
            self.assertIn("UTF-16", why)

    def test_a_build_says_where_utf16_comes_from(self):
        build = SimpleNamespace(seen_output=["", "error: src/main.rt isn't UTF-8\n"],
                                project=SimpleNamespace(folder=None))
        for windows in (True, False):
            said = io.StringIO()
            with mock.patch.object(cargo_rattle, "IS_WINDOWS", windows), \
                    mock.patch.object(cargo_rattle, "cargo_dependency_help", return_value=None), \
                    contextlib.redirect_stderr(said):
                cargo_rattle.Build.fail(build, SimpleNamespace(name="p"))
            self.assertEqual("UTF-16" in said.getvalue(), windows)


if __name__ == "__main__":
    unittest.main()
