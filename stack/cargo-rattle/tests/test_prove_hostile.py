# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0

"""`prove` with a project, a kit or a target folder that came from a stranger: no file is written or
read outside the folders that `prove` owns, and nothing hangs. Links and pipes are POSIX only.

Run: python3 -m unittest discover -s tests -v
"""

import json
import os
import signal
import unittest
from pathlib import Path
from unittest import mock

from test_prove import ProveBase, seal
from test_build import write
from test_cargo_rattle import cargo_rattle

POSIX = os.name != "nt"


class Hung(Exception):
    pass


class within:
    def __init__(self, seconds=20):
        self.seconds = seconds

    def __enter__(self):
        def stop(*_):
            raise Hung("it went on for %d seconds" % self.seconds)
        self.old = signal.signal(signal.SIGALRM, stop)
        signal.alarm(self.seconds)

    def __exit__(self, *_):
        signal.alarm(0)
        signal.signal(signal.SIGALRM, self.old)


@unittest.skipUnless(POSIX, "links and pipes")
class Target(ProveBase):
    def pkg(self):
        return self.package(self.work / "p", {"sift": ("lib", ["std"], {})})

    def test_a_link_in_the_place_of_the_lock_does_not_truncate_what_it_leads_to(self):
        pkg = self.pkg()
        victim = self.tmp / "victim.txt"
        victim.write_text("mine")
        (pkg / "target").mkdir()
        (pkg / "target/prove.lock").symlink_to(victim)
        status, _, err = self.prove(pkg)
        self.assertEqual(victim.read_text(), "mine", err)
        self.assertNotIn("Traceback", err)

    def test_a_link_in_the_place_of_the_proof_folder_is_refused_and_not_followed(self):
        pkg = self.pkg()
        elsewhere = self.tmp / "elsewhere"
        elsewhere.mkdir()
        (elsewhere / "keep").write_text("mine")
        (pkg / "target").mkdir()
        (pkg / "target/prove").symlink_to(elsewhere)
        status, _, err = self.prove(pkg)
        self.assertNotIn("Traceback", err)
        self.assertEqual((elsewhere / "keep").read_text(), "mine")
        self.assertEqual(sorted(os.listdir(elsewhere)), ["keep"], "something was written through the link")
        self.assertEqual(status, 1, err)
        self.assertIn("is a link", err)


class Crate(ProveBase):
    def test_a_crate_with_more_source_than_the_limit_is_not_copied(self):
        pkg = self.package(self.work / "p", {"sift": ("lib", ["std"], {"proofs/Big.antt": "-- " + "x" * 5000})})
        with mock.patch.object(cargo_rattle, "_PROVE_CRATE_BYTES", 4000):
            status, _, err = self.prove(pkg)
        self.assertNotEqual(status, 0)
        self.assertIn("more than", err)
        self.assertEqual(self.exec.calls, [])
        pkg = self.package(self.work / "q", {"sift": ("lib", ["std"], {"proofs/A.antt": "-- a", "proofs/B.antt": "-- b"})})
        with mock.patch.object(cargo_rattle, "_PROVE_CRATE_FILES", 2):
            status, _, err = self.prove(pkg)
        self.assertNotEqual(status, 0)
        self.assertIn("more than", err)


@unittest.skipUnless(POSIX, "links and pipes")
class Kit(ProveBase):
    def pkg(self):
        return self.package(self.work / "p", {"sift": ("lib", ["std"], {})})

    def test_a_folder_of_the_kit_that_is_a_link_is_refused(self):
        outside = self.tmp / "outside"
        outside.mkdir()
        (self.kit / "prebuilt/checked_logic").rename(outside / "checked_logic")
        (self.kit / "prebuilt/checked_logic").symlink_to(outside / "checked_logic")
        seal(self.compiler)
        status, _, err = self.prove(self.pkg())
        self.assertNotEqual(status, 0)
        self.assertIn("link", err)
        self.assertEqual(self.exec.calls, [], "a step ran with a result that is not in the kit")
        status, _, err = self.run_in(self.pkg(), "prove", "--check-kit", "--compiler", str(self.compiler))
        self.assertNotEqual(status, 0, err)

    def test_a_recipe_that_is_a_pipe_does_not_stop_the_check(self):
        (self.kit / "recipe.json").unlink()
        os.mkfifo(self.kit / "recipe.json")
        with within():
            status, _, err = self.prove(self.pkg())
        self.assertNotEqual(status, 0)
        self.assertNotIn("Traceback", err)

    def test_a_kit_file_with_a_huge_size_is_not_read_whole(self):
        data = json.loads((self.kit / "KIT.json").read_text())
        (self.kit / "KIT.json").write_text(" " * (70 << 20) + json.dumps(data))
        status, _, err = self.prove(self.pkg())
        self.assertNotEqual(status, 0)
        self.assertIn("proof kit", err)

    def test_a_kit_that_lists_a_place_outside_itself_is_refused(self):
        data = json.loads((self.kit / "KIT.json").read_text())
        for bad in ("../secret", "/etc/passwd", "a/../../b", ""):
            files = dict(data["files"])
            files[bad] = [1, "0" * 64]
            (self.kit / "KIT.json").write_text(json.dumps(dict(data, files=files)))
            status, _, err = self.prove(self.pkg())
            self.assertNotEqual(status, 0, bad)
            self.assertIn("outside", err, bad)
            self.assertNotIn("Traceback", err, bad)

    def test_a_recipe_that_writes_outside_the_folder_of_a_recheck_is_refused(self):
        recipe = json.loads((self.kit / "recipe.json").read_text())
        for field, value in (("writes", ["../../escaped/x"]), ("writes", ["/tmp/escaped-x"]),
                             ("copy_from", "../../../etc")):
            changed = [dict(s) for s in recipe]
            changed[0][field] = value
            if field == "copy_from":
                changed[0]["writes"] = ["bazel-out/x"]
            (self.kit / "recipe.json").write_text(json.dumps(changed))
            seal(self.compiler)
            status, _, err = self.prove(self.pkg(), "--recheck")
            self.assertNotEqual(status, 0, (field, value))
            self.assertIn("outside", err, (field, value))
            self.assertEqual(self.exec.calls, [])
            self.assertFalse((self.pkg() / "target/escaped").exists())
            self.assertFalse((self.tmp / "work/escaped").exists())


if __name__ == "__main__":
    unittest.main()
