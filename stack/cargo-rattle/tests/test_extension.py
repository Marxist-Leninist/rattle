# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for browser extensions: what `new --extension` writes, and what `cargo rattle extension` refuses and makes.

The last class builds an extension and calls it from Node.js as its pages would. It runs only when $RATTLE_WEB_KIT
names a web kit (../make-web-kit.sh) and `node` is on PATH.

Run: python3 -B -m unittest discover -s tests -p test_extension.py -v
"""

import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from test_cargo_rattle import _cwd, cargo_rattle, run_cargo_rattle

KIT = os.environ.get("RATTLE_WEB_KIT")


class Base(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="cargo-rattle-extension-")
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name).resolve()

    def run_in(self, folder, *argv):
        with _cwd(folder):
            return run_cargo_rattle(*argv)

    def started(self, name="tell-time"):
        """A new extension, as `new` writes it."""
        code, _, err = self.run_in(self.tmp, "new", name, "--extension")
        self.assertEqual(code, 0, err)
        return self.tmp / name

    def manifest(self, package, **changes):
        """Change the manifest of an extension. None takes a key out."""
        file = package / "extension" / "manifest.json"
        manifest = {**json.loads(file.read_text("utf-8")), **changes}
        file.write_text(json.dumps({key: value for key, value in manifest.items() if value is not None}), "utf-8")


class New(Base):
    def test_a_library_with_pages(self):
        package = self.started()
        made = sorted(it.relative_to(package).as_posix() for it in package.rglob("*") if it.is_file())
        self.assertEqual(made, [".gitignore", "AGENTS.md", "CLAUDE.md", "GEMINI.md", "Rattle.json", "extension/manifest.json",
                                "extension/popup.css", "extension/popup.html", "extension/popup.js", "proofs/Lib.antt", "src/lib.rt"])
        self.assertEqual(json.loads((package / "extension/manifest.json").read_text("utf-8"))["name"], "tell-time")

    def test_its_pages_pass_the_checks_and_its_function_can_be_called(self):
        package = self.started()
        manifest = cargo_rattle.extension_manifest(package / "extension", "0.1.0")
        self.assertEqual(manifest["version"], "0.1.0")
        self.assertIn("'wasm-unsafe-eval'", manifest["content_security_policy"]["extension_pages"])
        text = (package / "src/lib.rt").read_text("utf-8")
        self.assertEqual(cargo_rattle.web_functions(text), (["reading_time"], {}, []))

    def test_a_program_and_an_extension_exclude_each_other(self):
        code, _, err = self.run_in(self.tmp, "new", "both", "--extension", "--bin")
        self.assertNotEqual(code, 0)
        self.assertIn("not allowed with", err)


class Functions(unittest.TestCase):
    def test_which_functions_javascript_can_call(self):
        texts, numbers, others = cargo_rattle.web_functions("""
// pub fn in_a_comment(text: &str) -> String {
/* pub fn in_another(text: &str) -> String { */
pub fn greet(name: &str) -> String { String::from(name) }
#[total]
pub fn double(x: u8) -> u8
    requires { x < 128 }
{
    x + x
}
pub const fn mix(
    a: u64, // the first
    b: f64,
) -> bool {
    a > 1 && b > 1.0
}
pub fn tick() {}
pub fn borrowed<'a>(text: &'a str) -> &'a str { text }
pub fn two(a: &str, b: &str) -> String { String::new() }
pub fn wide(x: u128) -> u128 { x }
pub unsafe fn raw(text: &str) -> String { String::new() }
fn own(text: &str) -> String { String::new() }
pub(crate) fn near(text: &str) -> String { String::new() }
mod tests {
    pub fn inside(text: &str) -> String { String::new() }
}
""")
        self.assertEqual(texts, ["greet"])
        self.assertEqual(numbers, {"double": [["u8"], "u8"], "mix": [["u64", "f64"], "bool"], "tick": [[], ""]})
        self.assertEqual(others, ["borrowed", "two", "wide"])


class Refusals(Base):
    """Each thing that a browser would refuse, said in one go and before it is loaded."""

    def refused(self, package):
        with self.assertRaises(SystemExit) as stop:
            cargo_rattle.extension_manifest(package / "extension", "0.1.0")
        return str(stop.exception)

    def write(self, package, name, text=""):
        file = package / "extension" / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text, "utf-8")

    def test_the_manifest(self):
        for changes, said in (
                ({"manifest_version": 2}, "`manifest_version` has to be 3"),
                ({"name": "x" * 76}, "`name` has to be a text of 1 to 75 characters"),
                ({"name": None}, "`name` has to be"),
                ({"version": "1.2.3-beta"}, "the version 1.2.3-beta is not one to four numbers"),
                ({"version": "1.70000"}, "the version 1.70000 is not"),
                ({"version": "01.2"}, "the version 01.2 is not"),
                ({"description": "x" * 133}, "`description` is longer than 132"),
                ({"icons": {"16": "none.png"}}, "`icons` in manifest.json names none.png"),
                ({"action": {"default_popup": "gone.html#top"}}, "`action.default_popup` in manifest.json names gone.html#top"),
                ({"content_scripts": [{"js": ["a.js"]}]}, "`content_scripts.js` in manifest.json names a.js"),
                ({"options_page": "https://example.com/"}, "has to bring all of its code"),
                ({"content_security_policy": {"extension_pages": "script-src 'self'"}}, "needs 'wasm-unsafe-eval'")):
            with self.subTest(said=said):
                package = self.started("m%d" % len(list(self.tmp.iterdir())))
                self.manifest(package, **changes)
                self.assertIn(said, self.refused(package))

    def test_the_pages(self):
        for name, text, said in (
                ("a.html", "<script>alert(1)</script>", "a.html has a script inside the page"),
                ("a.html", "<button onclick=go()>", "a.html has the attribute `onclick`"),
                ("a.html", "<script src=https://cdn.example/x.js></script>", "a.html names https://cdn.example/x.js"),
                ("in/a.html", "<script src=b.js></script>", "in/a.html names b.js"),
                ("_notes.txt", "", "_notes.txt: a browser refuses names that start with _"),
                ("rattle.js", "", "rattle.js is written by this command")):
            with self.subTest(said=said):
                package = self.started("p%d" % len(list(self.tmp.iterdir())))
                self.write(package, name, text)
                self.assertIn(said, self.refused(package))

    def test_what_is_fine(self):
        package = self.started()
        self.write(package, "in/a.html", "<link rel=stylesheet href=../popup.css><script type=module src=/popup.js></script>"
                                         "<script type=module src=../rattle.js></script><p>onclick=</p>"
                                         "<script type=application/json>{}</script>")
        self.write(package, "_locales/en/messages.json", "{}")
        self.write(package, "worker.js", "import { rattle } from './rattle.js';")
        self.manifest(package, background={"service_worker": "worker.js", "type": "module"}, version="1.0.0.65535")
        self.assertEqual(cargo_rattle.extension_manifest(package / "extension", "0.1.0")["version"], "1.0.0.65535")

    def test_a_worker_that_imports_is_a_module(self):
        package = self.started()
        self.write(package, "worker.js", "import { rattle } from './rattle.js';")
        self.manifest(package, background={"service_worker": "worker.js"})
        self.assertIn('needs "type": "module"', self.refused(package))

    def test_everything_is_said_at_once(self):
        package = self.started()
        self.manifest(package, manifest_version=2, name="")
        self.assertEqual(self.refused(package).count("\n  - "), 2)

    @unittest.skipIf(os.name == "nt", "a link needs a right of its own on Windows")
    def test_a_link(self):
        package = self.started()
        (package / "extension" / "notes.txt").symlink_to("/etc/hostname")
        self.assertIn("notes.txt is a link", self.refused(package))

    def test_no_kit(self):
        package = self.started()
        with mock.patch.object(cargo_rattle.sys, "platform", "linux"), mock.patch.dict(os.environ, {"RATTLE_WEB_KIT": str(self.tmp)}):
            code, _, err = self.run_in(package, "extension")
        self.assertEqual(code, 1)
        self.assertIn("make-web-kit.sh", err)


CALLS = """
import { readFile } from 'node:fs/promises';
globalThis.fetch = async (file) => ({ arrayBuffer: async () => { const it = await readFile(file); return it.buffer.slice(it.byteOffset, it.byteOffset + it.length); } });
const { rattle } = await import(process.argv[2]);
const show = (it) => typeof it === 'bigint' ? `${it}n` : it;
const said = {};
for (const [name, ...given] of [
  ['echo', ''], ['echo', 'h\\u00e9llo \\u{1f600}'], ['echo', 'x'.repeat(200000)], ['seen', ''], ['seen', ''],
  ['stop', 'here'], ['seen', ''],
  ['least', 4294967295, 7], ['top', 4294967294], ['top', 4294967295], ['big', 18446744073709551614n], ['minus', -5n], ['byte', 300], ['short', -2],
  ['half', 5], ['not', true], ['not', 0], ['size', 3000000000], ['nothing'], ['big'],
]) {
  const key = `${name}(${given.map((it) => String(show(it)).slice(0, 12))})`;
  const answer = await rattle[name](...given).then(show, (error) => `! ${error.message}`);
  (said[key] ??= []).push(answer === given[0] && String(answer).length > 99 ? 'the same' : answer ?? null);
}
console.log(JSON.stringify({ names: Object.keys(rattle).sort(), said }));
"""
CALLED = """
#![dialect(Rust)]
use std::cell::Cell;

thread_local! { static SEEN: Cell<u32> = const { Cell::new(0) }; }

pub fn echo(text: &str) -> String { String::from(text) }
pub fn seen(text: &str) -> String { SEEN.with(|it| it.set(it.get() + 1)); format!("{text}{}", SEEN.with(|it| it.get())) }
pub fn stop(text: &str) -> String { panic!("the end of {text}") }
pub fn least(a: u32, b: u32) -> u32 { if a < b { a } else { b } }
pub fn top(a: u32) -> u32 { a + 1 }
pub fn big(a: u64) -> u64 { a + 1 }
pub fn minus(a: i64) -> i64 { a - 1 }
pub fn byte(a: u8) -> u8 { a }
pub fn short(a: i16) -> i16 { a - 1 }
pub fn half(a: f64) -> f64 { a / 2.0 }
pub fn not(a: bool) -> bool { !a }
pub fn size(a: usize) -> usize { a + 1 }
pub fn nothing() {}
"""


@unittest.skipUnless(KIT and shutil.which("node"), "set RATTLE_WEB_KIT to a web kit, with Node.js on PATH, to run these")
class Built(Base):
    def built(self, package, *argv):
        code, _, err = self.run_in(package, "extension", *argv)
        self.assertEqual(code, 0, err)
        return package / "target" / "extension" / package.name

    def test_the_starter(self):
        package = self.started()
        folder = self.built(package, "--zip")
        self.assertEqual(sorted(it.name for it in folder.iterdir()),
                         ["manifest.json", "popup.css", "popup.html", "popup.js", "rattle.js", "rattle.wasm"])
        with zipfile.ZipFile(package / "target/extension/tell-time-0.1.0.zip") as archive:
            self.assertEqual(archive.read("rattle.wasm"), (folder / "rattle.wasm").read_bytes())
            self.assertEqual({it.external_attr >> 16 for it in archive.infolist()}, {0o644})

    def test_calls_from_javascript(self):
        package = self.started()
        (package / "src/lib.rt").write_text(CALLED, "utf-8")
        folder = self.built(package)
        script = self.tmp / "calls.mjs"
        script.write_text(CALLS, "utf-8")
        ran = subprocess.run(["node", str(script), str(folder / "rattle.js")], capture_output=True, text=True, timeout=120)
        self.assertEqual(ran.returncode, 0, ran.stderr)
        got = json.loads(ran.stdout)
        self.assertEqual(got["names"], sorted(re.findall(r"^pub fn (\w+)", CALLED, re.M)))
        self.assertRegex(got["said"].pop("stop(here)")[0], r"(?s)^! stop stopped: .*src/lib.rt:\d+:\d+:\nthe end of here$")
        self.assertIn("overflow", got["said"].pop("top(4294967295)")[0])
        self.assertIn("BigInt", got["said"].pop("big()")[0])
        self.assertEqual(got["said"], {
            "echo()": [""], "echo(h\u00e9llo \U0001f600)": ["h\u00e9llo \U0001f600"], "echo(xxxxxxxxxxxx)": ["the same"],
            "seen()": ["1", "2", "1"],  # a panic starts the program again
            "least(4294967295,7)": [7], "top(4294967294)": [4294967295], "big(184467440737)": ["18446744073709551615n"],
            "minus(-5n)": ["-6n"], "byte(300)": [44], "short(-2)": [-3], "half(5)": [2.5], "not(true)": [False],
            "not(0)": [True], "size(3000000000)": [3000000001], "nothing()": [None]})

    def test_a_file_that_is_gone_leaves_the_folder_that_a_browser_has_loaded(self):
        package = self.started()
        (package / "extension" / "more").mkdir()
        (package / "extension" / "more" / "notes.txt").write_text("x", "utf-8")
        folder = self.built(package)
        inode = folder.stat().st_ino
        self.assertTrue((folder / "more" / "notes.txt").is_file())
        shutil.rmtree(package / "extension" / "more")
        self.assertEqual(self.built(package), folder)
        self.assertFalse((folder / "more").exists())
        self.assertEqual(folder.stat().st_ino, inode)

    def test_an_error_in_the_code(self):
        package = self.started()
        (package / "src/lib.rt").write_text("pub fn greet(text: &str) -> String { text }\n", "utf-8")
        code, out, err = self.run_in(package, "extension")
        self.assertNotEqual(code, 0)
        self.assertIn("could not compile", err)
        self.assertFalse((package / "target/extension/tell-time").exists())


if __name__ == "__main__":
    unittest.main()
