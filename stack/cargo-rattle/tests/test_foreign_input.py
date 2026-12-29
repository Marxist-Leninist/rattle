# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0

"""What a project or a package that somebody else wrote may not do to a command that only reads it: lead it
to another computer, write control sequences to the terminal, run code that was asked not to run, or keep it
busy without end.

Run: python3 -m unittest discover -s tests -v
"""

import argparse
import io
import json
import os
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from test_cargo_rattle import _cwd, cargo_rattle, run_cargo_rattle

SHARE = "//attacker.invalid/share"
BAD = "\x1b]52;c;eA==\x07\x1b[2K\r\u202e"


class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name).resolve()

    def write(self, name, text):
        path = self.dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
        return path

    def clean(self, text):
        for bad in ("\x1b", "\r", "\x07", "\x9b", "\u202e"):
            self.assertNotIn(bad, text)


class TryReadsNoOtherComputer(Base):
    def test_a_manifest_of_cargo_with_such_a_path_is_refused_before_it_is_opened(self):
        for spelled in (SHARE, "\\\\attacker.invalid\\share"):
            toml = json.dumps(spelled)
            for text in ('[package]\nname="a"\n[dependencies]\ne={path=%s}\n' % toml,
                         '[workspace]\nexclude=[%s]\n' % toml,
                         '[workspace]\nmembers=[%s]\n' % toml,
                         '[workspace.dependencies]\ne={path=%s}\n' % toml):
                self.write("Cargo.toml", text)
                reached = []
                real = Path.resolve

                def resolve(path, *a, **k):
                    if "attacker" in str(path):
                        reached.append(str(path))
                        return self.dir / "nowhere"
                    return real(path, *a, **k)

                with mock.patch.object(Path, "resolve", resolve), self.assertRaises(SystemExit) as stop:
                    cargo_rattle._try_read_manifest(self.dir / "Cargo.toml")
                self.assertIn("another computer", str(stop.exception))
                self.assertEqual(reached, [])

    def test_an_alias_of_a_project_passes_no_such_path(self):
        self.write("project/.rattle/config.toml", '[alias]\nb = "build --target-dir %s"\n'
                   'c = ["build", "--manifest-path=%s"]\nd = "b"\n' % (SHARE, SHARE))
        config = cargo_rattle.read_config(self.dir / "project", self.dir / "home")  # no other command stops
        for name in ("b", "c", "d"):
            with self.subTest(name=name), self.assertRaises(SystemExit) as stop:
                cargo_rattle.expand_alias([name], {"build"}, config["alias"], config["theirs"])
            self.assertIn("another computer", str(stop.exception))
            self.assertNotIn("type the command yourself, if you trust it: cargo rattle build --", str(stop.exception))

    def test_a_label_of_bazel_in_an_alias_and_your_own_share_stay(self):
        self.write("project/.rattle/config.toml",
                   '[alias]\na = "test --target //pkg:tests"\nb = "test //pkg -- --jobs=1"\n'
                   't = "test"\nc = "t //pkg:x"\n')
        self.write("home/.rattle/config.toml", '[alias]\ns = "build --target-dir %s"\n' % SHARE)
        config = cargo_rattle.read_config(self.dir / "project", self.dir / "home")
        for name in ("a", "b", "c", "s"):
            with self.subTest(name=name):
                cargo_rattle.expand_alias([name], {"build", "test"}, config["alias"], config["theirs"])


class NothingControlsTheTerminal(Base):
    def test_contracts(self):
        clause = {"kind": "ensures", "starred": False, "name": None, "values": {}, "inherited": False,
                  "text": "result \u2261 0 -- " + BAD}
        line = {"reason": "function", "at": {"file": "a\nensures { forged }.rt", "line": 1}, "from_macro": False,
                "test_only": False, "implementation": "body", "contract_from": None, "clauses_complete": True,
                "path": "a::f", "marks": [BAD], "header": "fn f()\r\n// " + BAD, "clauses": [clause]}
        shown = cargo_rattle.contracts_text([line])
        self.clean(shown)
        self.assertFalse([x for x in shown.split("\n") if x.startswith("ensures")])
        self.assertIn("      fn f()\n", shown)  # a source with CRLF lines is shown as it is

    def test_try(self):
        self.write("Cargo.toml", '[package]\nname="x\\u001b[2J\\u202e"\nversion="1\\r"\n')
        pkg = cargo_rattle._TryPackage(self.dir, cargo_rattle._try_read_manifest(self.dir / "Cargo.toml"))
        shown = cargo_rattle._try_shown({"name": pkg.name, "version": pkg.version, "n": [BAD, 1, None]})
        self.clean(json.dumps(shown, ensure_ascii=False))
        self.assertNotIn("\n", cargo_rattle._try_shown("a\nb"))

    def test_every_line_that_a_command_writes(self):
        self.write("Rattle.json", json.dumps({"name": "a", "version": "0.1.0", "crates": {"a": {"path": "."}}}))
        self.write("src/lib.rt", "pub fn f() {}\n")
        out = io.StringIO()
        with _cwd(self.dir), redirect_stdout(out), redirect_stderr(out), \
                mock.patch.object(cargo_rattle, "cmd_tree", lambda args: print("name " + BAD + "\tx")), \
                mock.patch("sys.argv", ["cargo-rattle", "tree"]):
            cargo_rattle.main()
        self.clean(out.getvalue())
        self.assertIn("\tx\n", out.getvalue())

    def test_a_command_line_from_an_alias(self):
        self.write(".rattle/config.toml", '[alias]\nz = ["tree", "--%s"]\n' % "\\u001b[2K")
        with _cwd(self.dir):
            code, out, err = run_cargo_rattle("z")
        self.assertNotEqual(code, 0)
        self.clean(out + str(err))

    def test_the_output_of_a_program_stays_as_it_is(self):
        raw = io.StringIO()
        screen = cargo_rattle._Screen(raw)
        print("\x1b[31mred\x1b[0m", file=cargo_rattle._unfiltered(screen))
        screen.write("\x1b[31m")
        self.assertEqual(raw.getvalue(), "\x1b[31mred\x1b[0m\n\ufffd[31m")

    def test_watch_drops_the_controls_of_direction(self):
        self.assertEqual(cargo_rattle._plain("a\u202eb\x1b\tc\n"), "ab\tc")

    def test_the_mark_of_strength(self):
        functions, _ = cargo_rattle._st_functions(
            "// strength: loose: ok\x1b[8m hidden\npub fn f(a: u8) -> u8\n    ensures { result \u2261 a }\n{ a }\n",
            Path("lib.rt"))
        self.assertIn("visible(f.reason)", Path(cargo_rattle.__file__).read_text(encoding="utf-8"))
        self.assertEqual(cargo_rattle.visible(functions[0].reason), "ok\ufffd[8m hidden")


class DocRunsNothingUnasked(Base):
    def setUp(self):
        super().setUp()
        self.write("Rattle.json", json.dumps({"name": "x", "version": "1.0.0", "crates": {"x": {"path": "."}}}))
        self.write("src/lib.rt", "/// ```\n/// let a = 1;\n/// ```\npub fn f() {}\n")
        self.ran = []
        for name, stand_in in (("run_doc_test", lambda t, *a, **k: (self.ran.append(t.name), ("ok", ""))[1]),
                               ("find_compiler", lambda o: self.dir)):
            patch = mock.patch.object(cargo_rattle, name, stand_in)
            patch.start()
            self.addCleanup(patch.stop)

    def run_doc(self, *argv):
        with _cwd(self.dir):
            return run_cargo_rattle("test", "--doc", *argv)

    def test_no_run_is_refused(self):
        code, _, err = self.run_doc("--no-run")
        self.assertNotEqual(code, 0)
        self.assertIn("--no-run", str(err))
        self.assertEqual(self.ran, [])

    def test_list_names_the_examples_and_runs_none(self):
        code, out, err = self.run_doc("--", "--list")
        self.assertEqual(code, 0, err)
        self.assertIn(": test", out)
        self.assertIn("1 test, 0 benchmarks", out)
        self.assertEqual(self.ran, [])

    def test_a_wish_to_leave_some_out_is_refused(self):
        for flags in (["--skip", "f"], ["--exact"], ["--ignored"]):
            code, _, err = self.run_doc("--", *flags)
            self.assertNotEqual(code, 0, flags)
        self.assertEqual(self.ran, [])

    def test_without_these_the_examples_run(self):
        code, _, err = self.run_doc()
        self.assertEqual(code, 0, err)
        self.assertEqual(len(self.ran), 1)


class StrengthEnds(Base):
    def test_a_type_that_holds_the_next_one_twice_is_looked_into_once(self):
        deep = 40
        defs = {"A%d" % i: ["A%d" % (i + 1)] * 2 for i in range(deep)}
        defs["A%d" % deep] = ["u8"]
        structs = {name: [("a", inner[0]), ("b", inner[-1])] for name, inner in defs.items()}
        types = cargo_rattle._StTypes(structs, [], defs=defs)
        began = time.monotonic()
        self.assertIsNone(types.carries("A0"))
        self.assertIsNone(types.modeled("A0"))
        self.assertIsNone(types.hidden("A0"))
        self.assertLess(time.monotonic() - began, 5)

    def test_what_a_type_holds_is_still_found(self):
        types = cargo_rattle._StTypes({}, [], closed=["C"], models=["M"],
                                      defs={"A": ["B", "B"], "B": ["A", "*mut u8", "M"]})
        self.assertEqual(types.carries("A"), "*mut")
        self.assertEqual(types.modeled("A"), "M")

    def test_values_of_wide_structs_end(self):
        wide = {"A%d" % i: [("f%d" % j, "A%d" % (i + 1)) for j in range(100)] for i in range(2)}
        wide["A2"] = [("x", "u8")]
        types = cargo_rattle._StTypes(wide, [])
        began = time.monotonic()
        with self.assertRaises(cargo_rattle._StNoValues):
            types.values("A0")
        self.assertLess(time.monotonic() - began, 5)


class SmallOnes(Base):
    def test_fmt_follows_no_link_of_the_project_out_of_it(self):
        self.write("other/a.rt", "pub fn a() {}\n")
        (self.dir / "project").mkdir()
        try:
            os.symlink(self.dir / "other", self.dir / "project/src", target_is_directory=True)
        except OSError as e:
            self.skipTest("no links here: %s" % e)
        with _cwd(self.dir / "project"):
            found, _, wrong = cargo_rattle.fmt_files(argparse.Namespace(paths=["src"], manifest_path=None))
        self.assertEqual(found, [])
        self.assertEqual(len(wrong), 1)

    def test_a_folder_that_is_an_index_is_read_up_to_the_most_a_file_may_have(self):
        self.write("index/config.json", "x" * 100)
        with mock.patch.object(cargo_rattle, "MOST_FILE", 10):
            self.assertEqual(len(cargo_rattle.IndexSource(str(self.dir / "index")).read("config.json")), 11)


if __name__ == "__main__":
    unittest.main()
