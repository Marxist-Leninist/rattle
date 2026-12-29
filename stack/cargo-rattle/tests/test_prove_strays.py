# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0

"""A file in specs/, lemmas/ or proofs/ that is no .antt file (a README, the notes of a person or of a coding
agent, `Types.antt.later`) is left out by `prove`, and one line says so. It is never read, never copied, never
part of what `status` compares, and it never looks as if it had been checked. A name that is close to a module's
gets a hint. A link, a pipe, a file for Bazel, a source that is no proof, and two names that a disk which ignores
case would make one, are still refused.

Run: python3 -m unittest discover -s tests -v
"""

import json
import os
import re
import unittest
from pathlib import Path

import test_prove
from test_build import write
from test_cargo_rattle import cargo_rattle


def notes_lines(err):
    return [line for line in err.splitlines() if line.startswith("note: ") and ".antt file, so" in line]


class Strays(test_prove.ProveBase):
    def lib(self, files, name="sift"):
        return self.package(self.work / "p", {name: ("lib", ["std"], files)})

    def test_a_note_in_specs_and_proofs_is_left_out_and_said_once_with_its_name(self):
        pkg = self.lib({"specs/Lib.antt": "-- s\n", "proofs/Lib.antt": "-- p\n",
                        "specs/AGENTS.md": "# hello\n", "proofs/notes.txt": "x\n"})
        status, _, err = self.prove(pkg)
        self.assertEqual(status, 0, err)
        lines = notes_lines(err)
        self.assertEqual(len(lines), 1, err)
        self.assertIn("2 files", lines[0])
        self.assertIn('"crates/sift/specs/AGENTS.md"', lines[0])
        self.assertIn('"crates/sift/proofs/notes.txt"', lines[0])
        self.assertIn("nothing in them is checked", lines[0])
        self.assertIn("Proved `sift`", err)
        # no step was given it, and no copy of it was made
        for command, _ in self.exec.calls:
            self.assertFalse([w for w in command if "AGENTS.md" in w or "notes.txt" in w], command)
        copies = [p.name for p in (pkg / "target" / "prove" / "in").rglob("*") if p.is_file()]
        self.assertNotIn("AGENTS.md", copies)
        self.assertNotIn("notes.txt", copies)

    def test_a_folder_with_no_note_has_no_line(self):
        pkg = self.lib({"specs/Lib.antt": "-- s\n"})
        status, _, err = self.prove(pkg)
        self.assertEqual(status, 0, err)
        self.assertEqual(notes_lines(err), [])

    def test_a_name_that_is_close_to_a_module_has_a_hint_and_comes_first(self):
        pkg = self.lib({"proofs/Lib.antt": "-- p\n", "proofs/AAA.md": "x", "proofs/Types.antt.later": "x",
                        "proofs/Old.ANTT": "x", "proofs/Gone.antt~": "x"})
        status, _, err = self.prove(pkg)
        self.assertEqual(status, 0, err)
        line = notes_lines(err)[0]
        for name in ("Types.antt.later", "Old.ANTT", "Gone.antt~"):
            self.assertRegex(line, re.escape(name) + r'" \(not read: a module\'s name ends in exactly \.antt\)')
        self.assertRegex(line, r'"crates/sift/proofs/AAA\.md"(?!\s*\()')
        self.assertLess(line.index("Types.antt.later"), line.index("AAA.md"))

    def test_at_most_five_names_then_and_n_more(self):
        pkg = self.lib({"proofs/Lib.antt": "-- p\n", **{"proofs/n%d.md" % i: "x" for i in range(8)}})
        status, _, err = self.prove(pkg)
        self.assertEqual(status, 0, err)
        line = notes_lines(err)[0]
        self.assertIn("8 files", line)
        self.assertEqual(line.count("crates/sift/"), 5)
        self.assertTrue(line.endswith("and 3 more"), line)

    def test_two_crates_with_notes_give_one_line_for_the_run(self):
        pkg = self.package(self.work / "p", {
            "low": ("lib", ["std"], {"specs/README.md": "x"}),
            "app": ("bin", ["std", "low"], {"src/other.rt": "\n"})})
        write(pkg / "crates/app/specs/NOTES.md", "x")
        status, _, err = self.prove(pkg)
        self.assertEqual(status, 0, err)
        self.assertEqual(len(notes_lines(err)), 1, err)
        self.assertIn("README.md", err)

    def test_a_name_with_control_characters_is_shown_as_text(self):
        names = ["x\x1b[2Jy.md", "a\nb.md", "z\u202eevil.md"]
        pkg = self.lib({"proofs/Lib.antt": "-- p\n"})
        made = []
        for name in names:
            try:
                write(pkg / "crates/sift/proofs" / name, "x")
                made.append(name)
            except (OSError, ValueError):
                pass
        self.assertTrue(made)
        status, _, err = self.prove(pkg)
        self.assertEqual(status, 0, err)
        self.assertNotIn("\x1b", err)
        self.assertNotIn("\u202e", err)
        self.assertEqual(len(notes_lines(err)), 1, err)
        self.assertEqual(len([l for l in err.splitlines() if "evil" in l or "\\n" in l]), 1)

    def test_a_hidden_file_is_named_and_the_litter_of_a_file_manager_is_not(self):
        pkg = self.lib({"proofs/Lib.antt": "-- p\n", "proofs/.hidden": "x", "proofs/.DS_Store": "x",
                        "specs/Thumbs.db": "x"})
        status, _, err = self.prove(pkg)
        self.assertEqual(status, 0, err)
        line = notes_lines(err)[0]
        self.assertIn("a file", line)
        self.assertIn(".hidden", line)
        self.assertNotIn("DS_Store", err)
        self.assertNotIn("Thumbs", err)

    def test_only_litter_gives_no_line(self):
        pkg = self.lib({"proofs/Lib.antt": "-- p\n", "proofs/.DS_Store": "x"})
        status, _, err = self.prove(pkg)
        self.assertEqual(status, 0, err)
        self.assertEqual(notes_lines(err), [])

    def test_a_folder_that_is_named_like_a_module_is_said_not_to_be_one(self):
        pkg = self.lib({"proofs/Lib.antt": "-- p\n", "proofs/Types.antt/inner.antt": "-- p\n"})
        status, _, err = self.prove(pkg)
        self.assertEqual(status, 0, err)
        self.assertIn('"crates/sift/proofs/Types.antt/" (a folder, not a module)', notes_lines(err)[0])

    def test_a_note_in_src_is_no_business_of_this_line(self):
        pkg = self.lib({"proofs/Lib.antt": "-- p\n", "src/NOTES.md": "x"})
        status, _, err = self.prove(pkg)
        self.assertEqual(status, 0, err)
        self.assertEqual(notes_lines(err), [])

    def test_json_has_a_line_of_its_own_for_what_was_left_out(self):
        pkg = self.lib({"proofs/Lib.antt": "-- p\n", "proofs/AGENTS.md": "x", "proofs/Old.antt.later": "x", "specs/Types.antt/inner.antt": "x"})
        status, out, err = self.prove(pkg, "--message-format", "json")
        self.assertEqual(status, 0, err)
        self.assertEqual(len(notes_lines(err)), 1, err)  # the line for a person stays
        lines = [json.loads(line) for line in out.splitlines()]
        left = [l for l in lines if l["reason"] == "left-out"]
        self.assertEqual(len(left), 1, lines)
        self.assertEqual((left[0]["version"], left[0]["count"]), (1, 3))
        files = {f["file"]: (f["kind"], f["hint"]) for f in left[0]["files"]}
        self.assertEqual(files["crates/sift/proofs/AGENTS.md"], ("file", None))
        self.assertEqual(files["crates/sift/proofs/Old.antt.later"][0], "file")
        self.assertIn("not read", files["crates/sift/proofs/Old.antt.later"][1])
        self.assertEqual(files["crates/sift/specs/Types.antt"], ("folder", "a folder, not a module"))
        self.assertEqual(lines[-1]["reason"], "prove-finished")
        self.assertEqual(lines[-1]["left_out"], 3)
        self.assertLess(lines.index(left[0]), len(lines) - 1)

    def test_json_without_a_note_has_no_such_line_and_no_count(self):
        pkg = self.lib({"proofs/Lib.antt": "-- p\n"})
        status, out, err = self.prove(pkg, "--message-format", "json")
        self.assertEqual(status, 0, err)
        lines = [json.loads(line) for line in out.splitlines()]
        self.assertEqual([l["reason"] for l in lines], ["prove-finished"])
        self.assertNotIn("left_out", lines[0])

    def test_json_names_at_most_fifty_and_counts_all(self):
        pkg = self.lib({"proofs/Lib.antt": "-- p\n", **{"proofs/n%03d.md" % i: "x" for i in range(60)}})
        status, out, err = self.prove(pkg, "--message-format", "json")
        self.assertEqual(status, 0, err)
        left = next(json.loads(l) for l in out.splitlines() if '"left-out"' in l)
        self.assertEqual((left["count"], len(left["files"])), (60, 50))

    # --- what is still refused

    def test_a_source_that_is_no_proof_is_still_refused(self):
        for rel in ("proofs/helper.rt", "specs/helper.rs", "lemmas/x.rt"):
            self.setUp()
            pkg = self.lib({rel: "x"})
            status, _, err = self.prove(pkg)
            self.assertEqual(status, 1, rel)
            self.assertRegex(err, r"may have only \.antt files|is not an \.antt file")
            self.assertNotIn("Proved", err)

    def test_a_link_named_like_a_note_is_still_refused(self):
        pkg = self.lib({"proofs/Lib.antt": "-- p\n"})
        try:
            os.symlink(pkg / "Rattle.json", pkg / "crates/sift/proofs/notes.md")
        except (OSError, NotImplementedError, AttributeError):
            self.skipTest("no symbolic links here")
        status, _, err = self.prove(pkg)
        self.assertEqual(status, 1, err)
        self.assertIn("symbolic link", err)
        self.assertNotIn("Proved", err)

    def test_a_file_for_bazel_is_still_refused_whatever_its_case(self):
        pkg = self.lib({"proofs/Lib.antt": "-- p\n", "proofs/Build.Bazel": "x"})
        status, _, err = self.prove(pkg)
        self.assertEqual(status, 1, err)
        self.assertIn("file for Bazel", err)

    def test_names_that_differ_only_in_case_are_refused(self):
        pkg = self.lib({"proofs/Lib.antt": "-- p\n"})
        write(pkg / "crates/sift/proofs/LIB.ANTT", "-- other\n")
        names = sorted(p.name for p in (pkg / "crates/sift/proofs").iterdir())
        if len(names) < 2:
            self.skipTest("this disk ignores case: the two are one file here")
        status, _, err = self.prove(pkg)
        self.assertEqual(status, 1, err)
        self.assertIn("differ only in upper and lower case", err)
        self.assertNotIn("Proved", err)

    def test_two_modules_that_differ_only_in_case_are_refused(self):
        pkg = self.lib({"proofs/Lib.antt": "-- p\n"})
        write(pkg / "crates/sift/proofs/lib.antt", "-- other\n")
        if len(list((pkg / "crates/sift/proofs").iterdir())) < 2:
            self.skipTest("this disk ignores case: the two are one file here")
        status, _, err = self.prove(pkg)
        self.assertEqual(status, 1, err)
        self.assertIn("differ only in upper and lower case", err)

    # --- what the others do with the same folder, and the hashes

    def test_a_note_changes_no_input_that_status_and_the_cache_compare(self):
        pkg = self.lib({"specs/Lib.antt": "-- s\n", "proofs/Lib.antt": "-- p\n", "proofs/notes.md": "one\n"})
        folder = pkg / "crates/sift"
        sums = lambda: {k: cargo_rattle.sha256_file(v) for k, v in cargo_rattle._proof_input_files("sift", folder).items()}
        before = sums()
        self.assertEqual(self.prove(pkg)[0], 0)
        first = self.run_in(pkg, "status", "--json", "--compiler", str(self.compiler))
        write(folder / "proofs/notes.md", "two, and much longer\n")
        write(folder / "proofs/Later.antt.later", "x")
        write(folder / "specs/AGENTS.md", "x")
        self.assertEqual(sums(), before)  # the files that a record keeps the sum of: no note is one
        self.assertEqual(sorted(before), ["sift:proofs/Lib.antt", "sift:specs/Lib.antt", "sift:src/lib.rt"])
        self.assertEqual(self.run_in(pkg, "status", "--json", "--compiler", str(self.compiler)), first)
        write(folder / "proofs/Lib.antt", "-- p changed\n")  # the control: a proof is one
        self.assertNotEqual(sums(), before)

    def test_check_build_and_fmt_do_not_read_a_note(self):
        pkg = self.lib({"proofs/Lib.antt": "-- p\n", "proofs/notes.md": "x", "specs/Later.antt.later": "x"})
        for command in ("check", "build"):
            status, _, err = self.run_in(pkg, command, "--compiler", str(self.compiler))
            self.assertNotIn("not an .antt", err)
            self.assertNotIn("may have only", err)
            self.assertNotIn("notes.md", err)
            self.assertNotIn("Later.antt.later", err)


if __name__ == "__main__":
    unittest.main()
