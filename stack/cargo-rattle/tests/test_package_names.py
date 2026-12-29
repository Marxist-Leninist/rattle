# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for Cargo-style package names with dashes and underscores (#13)."""

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
CARGO_RATTLE = TESTS_DIR.parent / "cargo-rattle"
REPO_ROOT = TESTS_DIR.parent.parent.parent


def run_cli(*args, cwd):
    env = os.environ.copy()
    env.pop("RATTLE_COMPILER", None)
    r = subprocess.run(
        [sys.executable, str(CARGO_RATTLE), *args],
        cwd=str(cwd), capture_output=True, text=True, env=env,
    )
    return r.returncode, r.stdout, r.stderr


def write_pkg(folder: Path, name: str, version: str = "0.1.0", crates=None):
    folder.mkdir(parents=True, exist_ok=True)
    if crates is None:
        crates = {name.replace("-", "_"): {"path": "."}}
    (folder / "Rattle.json").write_text(
        json.dumps({"name": name, "version": version, "crates": crates}, indent=2) + "\n",
        encoding="utf-8",
    )
    (folder / "src").mkdir(exist_ok=True)
    (folder / "src" / "lib.rt").write_text("pub fn answer() -> u32 { 42 }\n", encoding="utf-8")


class NewAndInitPackageNames(unittest.TestCase):
    def test_new_my_app_dash_and_underscore_normalize_crate_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for pkg in ("my-app", "my_app"):
                with self.subTest(pkg=pkg):
                    code, out, err = run_cli("new", pkg, cwd=root)
                    self.assertEqual(code, 0, out + err)
                    manifest = json.loads((root / pkg / "Rattle.json").read_text(encoding="utf-8"))
                    self.assertEqual(manifest["name"], pkg)
                    self.assertEqual(list(manifest["crates"]), ["my_app"])
                    self.assertTrue((root / pkg / "src" / "main.rt").is_file())

    def test_new_lib_with_dash_normalizes_crate_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            code, out, err = run_cli("new", "--lib", "tokio-util", cwd=root)
            self.assertEqual(code, 0, out + err)
            manifest = json.loads((root / "tokio-util" / "Rattle.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["name"], "tokio-util")
            self.assertEqual(list(manifest["crates"]), ["tokio_util"])
            self.assertTrue((root / "tokio-util" / "src" / "lib.rt").is_file())

    def test_init_accepts_dash_and_underscore_folder_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for pkg, expected_crate in (("serde-json", "serde_json"), ("rand_core", "rand_core")):
                with self.subTest(pkg=pkg):
                    folder = root / pkg
                    folder.mkdir()
                    code, out, err = run_cli("init", cwd=folder)
                    self.assertEqual(code, 0, out + err)
                    manifest = json.loads((folder / "Rattle.json").read_text(encoding="utf-8"))
                    self.assertEqual(manifest["name"], pkg)
                    self.assertEqual(list(manifest["crates"]), [expected_crate])

    def test_invalid_package_names_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for bad in ("_lead", "-lead", "2fast", "My-App", "a.b", "a/b", "std"):
                with self.subTest(bad=bad):
                    code, _, err = run_cli("new", "okdir", "--name=" + bad, cwd=root)
                    self.assertEqual(code, 1, bad)
                    self.assertFalse((root / "okdir").exists(), bad)
                    self.assertTrue(err.strip())


class PackAddLockAndCollisions(unittest.TestCase):
    def test_pack_accepts_dash_and_underscore(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for pkg in ("my-app", "my_app"):
                with self.subTest(pkg=pkg):
                    folder = root / pkg
                    write_pkg(folder, pkg)
                    code, out, err = run_cli("pack", str(folder), cwd=root)
                    self.assertEqual(code, 0, out + err)
                    archive = root / ("%s-0.1.0.zip" % pkg)
                    self.assertTrue(archive.is_file())
                    with zipfile.ZipFile(archive) as z:
                        manifest = json.loads(z.read("%s-0.1.0/Rattle.json" % pkg))
                    self.assertEqual(manifest["name"], pkg)
                    self.assertEqual(list(manifest["crates"]), ["my_app"])

    def test_add_path_refuses_dash_underscore_collision(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_pkg(root / "a-b", "a-b")
            write_pkg(root / "a_b", "a_b")
            prog = root / "prog"
            prog.mkdir()
            code, out, err = run_cli("add", "--path", "../a-b", cwd=prog)
            self.assertEqual(code, 0, out + err)
            code, out, err = run_cli("add", "--path", "../a_b", cwd=prog)
            self.assertEqual(code, 1, out + err)
            self.assertIn("a_b", err)
            self.assertIn("a-b", err)

    def test_lock_refuses_a_b_dash_and_underscore_together(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_pkg(root / "a-b", "a-b")
            write_pkg(root / "a_b", "a_b")
            prog = root / "prog"
            prog.mkdir()
            (prog / "Rattle.json").write_text(json.dumps({
                "packages": {
                    "a-b": {"version": "0.1.0", "path": "../a-b"},
                    "a_b": {"version": "0.1.0", "path": "../a_b"},
                }
            }, indent=2) + "\n", encoding="utf-8")
            code, out, err = run_cli("lock", cwd=prog)
            self.assertEqual(code, 1, out + err)
            self.assertIn("a-b", err)
            self.assertIn("a_b", err)
            self.assertIn("crate name", err)
            self.assertFalse((prog / "Rattle.lock.json").exists())

    def test_locked_refuses_lock_file_with_colliding_packages(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_pkg(root / "a-b", "a-b")
            prog = root / "prog"
            prog.mkdir()
            (prog / "Rattle.json").write_text(json.dumps({
                "packages": {
                    "a-b": {"version": "0.1.0", "path": "../a-b"},
                }
            }, indent=2) + "\n", encoding="utf-8")
            (prog / "Rattle.lock.json").write_text(json.dumps({
                "format_version": 1,
                "requires": {},
                "packages": [
                    {"name": "a-b", "version": "0.1.0", "source": {"kind": "path", "path": "../a-b"}, "requires": {}},
                    {"name": "a_b", "version": "0.1.0", "source": {"kind": "path", "path": "../a_b"}, "requires": {}},
                ],
            }, indent=2) + "\n", encoding="utf-8")
            code, out, err = run_cli("lock", "--locked", cwd=prog)
            self.assertEqual(code, 1, out + err)
            self.assertIn("a-b", err)
            self.assertIn("a_b", err)
            self.assertIn("crate name", err)

    def test_vendor_refuses_colliding_packages(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_pkg(root / "a-b", "a-b")
            write_pkg(root / "a_b", "a_b")
            prog = root / "prog"
            prog.mkdir()
            (prog / "Rattle.json").write_text(json.dumps({
                "packages": {
                    "a-b": {"version": "0.1.0", "path": "../a-b"},
                    "a_b": {"version": "0.1.0", "path": "../a_b"},
                }
            }, indent=2) + "\n", encoding="utf-8")
            code, out, err = run_cli("vendor", cwd=prog)
            self.assertEqual(code, 1, out + err)
            self.assertIn("a-b", err)
            self.assertIn("a_b", err)
            self.assertIn("crate name", err)


class ThreeToolsAgreeOnPackageNames(unittest.TestCase):
    """cargo-rattle, crate_index.py, and rattle/bazel/crates.bzl must accept the same names."""

    def test_all_three_tools_accept_and_reject_the_same_names(self):
        cli_src = CARGO_RATTLE.read_text(encoding="utf-8")
        idx_src = (REPO_ROOT / ".github" / "scripts" / "crate_index.py").read_text(encoding="utf-8")
        bzl_src = (REPO_ROOT / "rattle" / "bazel" / "crates.bzl").read_text(encoding="utf-8")

        m_cli = re.search(r'_NAME_OK\s*=\s*re\.compile\(r"([^"]+)"\)', cli_src)
        m_idx = re.search(r'_NAME\s*=\s*re\.compile\(r"([^"]+)"\)', idx_src)
        self.assertIsNotNone(m_cli)
        self.assertIsNotNone(m_idx)
        cli_re = re.compile(m_cli.group(1))
        idx_re = re.compile(m_idx.group(1))

        # Mirror crates.bzl's exact Starlark predicate after asserting the source has it.
        self.assertIn('_consists_of(name, _LETTERS + _DIGITS + "_-")', bzl_src)
        letters = set("abcdefghijklmnopqrstuvwxyz")
        allowed = letters | set("0123456789_-")

        def bzl_ok(name: str) -> bool:
            return bool(name) and name[0] in letters and all(ch in allowed for ch in name)

        valid = ["a", "http", "my-app", "my_app", "serde_json", "tokio-util", "rand_core",
                 "a-b", "a_b", "x2-y_3"]
        invalid = ["", "2fast", "_lead", "-lead", "My-App", "a.b", "a/b", "a b", "my-app\n"]

        for name in valid:
            with self.subTest(valid=name):
                self.assertIsNotNone(cli_re.fullmatch(name))
                self.assertIsNotNone(idx_re.fullmatch(name))
                self.assertTrue(bzl_ok(name))
        for name in invalid:
            with self.subTest(invalid=name):
                self.assertIsNone(cli_re.fullmatch(name))
                self.assertIsNone(idx_re.fullmatch(name))
                self.assertFalse(bzl_ok(name))


if __name__ == "__main__":
    unittest.main()
