# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for `cargo rattle prove --target x86_64-windows`, `--axiom`, `--link-exe`,
and `cargo rattle status` with Windows proof records."""

import json
import os
import unittest
from pathlib import Path
from unittest import mock

from test_build import Base, make_compiler, write
from test_cargo_rattle import cargo_rattle
from test_prove import Exec, make_kit, seal


def make_windows_kit(compiler):
    """Build a stand-in proof kit that includes `checked_windows_logic` and `windows_logic.hashes`."""
    kit = make_kit(compiler)
    recipe = json.loads((kit / "recipe.json").read_text(encoding="utf-8"))
    recipe.append({
        "label": "//bazel:checked_windows_logic",
        "mnemonic": "RattleLogic",
        "args": [
            "logic", "--logic-hashes", "windows_logic.hashes",
            "--logic", "std=antt/lib/src",
            "--logic", "native=antt/lib/native/src",
            "--logic", "RattleWindows=logic/windows/calls/src",
            "--logic", "RattleWindowsHost=logic/windows/host/src",
        ],
        "copy_from": None,
        "writes": [],
    })
    write(kit / "recipe.json", json.dumps(recipe))
    write(kit / "windows_logic.hashes", "std x\nRattleWindows y\nRattleWindowsHost z\n")
    write(kit / "source/logic/windows/calls/src/Lib.antt", "-- windows calls\n")
    write(kit / "source/logic/windows/host/src/Lib.antt", "-- windows host\n")
    write(kit / "prebuilt/checked_windows_logic/libraries", "x")
    seal(compiler)
    return kit


class WindowsProveTargetTests(Base):
    def setUp(self):
        super().setUp()
        self.root = self.tmp / "app"
        self.root.mkdir(parents=True, exist_ok=True)
    def _make_app(self, with_windows_file=False):
        write(self.root / "Rattle.json", json.dumps({
            "name": "winapp",
            "version": "0.1.0",
            "crates": {"winapp": {"path": ".", "deps": ["std"]}},
        }))
        write(
            self.root / "src/main.rt",
            '#![targets("x86_64-linux", "x86_64-windows")]\n'
            "fn main() -> u8\n"
            "    ensures { result == 0 }\n"
            "{\n"
            "    0\n"
            "}\n",
        )
        write(
            self.root / "proofs/Lib.antt",
            "mod proofs {l} where\n",
        )
        if with_windows_file:
            write(self.root / "src/platform.rt", "pub fn id() -> u8 { 1 }\n")
            write(self.root / "src/platform.windows.rt", "pub fn id() -> u8 { 2 }\n")

    def _run_cli(self, argv, fake_exec, home=None):
        env_patch = {}
        if home is not None:
            env_patch["HOME"] = str(home)
            env_patch["XDG_DATA_HOME"] = str(home / ".local/share")
        out_lines, err_lines = [], []
        import io
        buf_out, buf_err = io.StringIO(), io.StringIO()
        code = 0
        with mock.patch.object(cargo_rattle, "_prove_exec", fake_exec), \
             mock.patch.dict(os.environ, env_patch, clear=False), \
             mock.patch("sys.argv", ["cargo-rattle"] + argv), \
             mock.patch("sys.stdout", buf_out), \
             mock.patch("sys.stderr", buf_err):
            prev = os.getcwd()
            os.chdir(self.root)
            try:
                cargo_rattle.main()
            except SystemExit as exc:
                code = exc.code if isinstance(exc.code, int) else 1
                if isinstance(exc.code, str) and exc.code:
                    buf_err.write(exc.code + "\n")
            finally:
                os.chdir(prev)
        return code, buf_out.getvalue(), buf_err.getvalue()

    def test_prove_windows_target_steps_and_verdict(self):
        comp = make_compiler(self.tmp / "comp")
        make_windows_kit(comp)
        self._make_app(with_windows_file=True)
        fake = Exec()
        home = self.tmp / "home"
        code, out, err = self._run_cli(
            ["prove", "--compiler", str(comp), "--target", "x86_64-windows",
             "--axiom", "winapi", "--message-format", "json"],
            fake,
            home=home,
        )
        self.assertEqual(code, 0, f"stderr:\n{err}\nstdout:\n{out}")

        steps = fake.steps()
        self.assertNotIn("bodies", steps, "Windows MIR proving must not run `bodies`")
        self.assertIn("interface", steps)
        self.assertIn("theorem", steps)
        self.assertIn("verdict", steps)

        for cmd, _ in fake.calls:
            idx = cmd.index("--target")
            self.assertEqual(cmd[idx + 1], "x86_64-windows", f"missing --target in {cmd}")

        verdict_cmd = [cmd for cmd, _ in fake.calls if cmd[1] == "verdict"][0]
        self.assertIn("--axiom", verdict_cmd)
        self.assertEqual(verdict_cmd[verdict_cmd.index("--axiom") + 1], "winapi")
        self.assertNotIn("--bodies", verdict_cmd)
        self.assertTrue(
            any("windows_logic.hashes" in str(x) for x in verdict_cmd),
            f"verdict should use windows_logic.hashes: {verdict_cmd}",
        )
        self.assertTrue(
            any("checked_windows_logic" in str(x) for x in verdict_cmd),
            f"verdict should use checked_windows_logic: {verdict_cmd}",
        )

        # Output artifact is <name>.exe.verdict.txt and record records x86_64-windows
        verdict_bin = self.root / "target/prove/bin/winapp.exe.verdict.txt"
        self.assertTrue(verdict_bin.is_file())
        record = json.loads((self.root / "target/prove/record.json").read_text(encoding="utf-8"))
        self.assertEqual(record["target"], "x86_64-windows")

        # JSON finish line reports x86_64-windows
        json_lines = [json.loads(line) for line in out.strip().splitlines() if line.strip()]
        end = [l for l in json_lines if l.get("reason") == "prove-finished"][-1]
        self.assertEqual(end["verdict"], "proved")
        self.assertEqual(end["target"], "x86_64-windows")

        # Human stderr reports x86_64-windows without the stale "not for Windows" disclaimer
        self.assertIn("for x86_64-windows", err)
        self.assertNotIn("not for Windows", err)
        self.assertIn("WinLoad.MappedImage", err)

        # `cargo rattle status --json` accepts the Windows proof record cleanly
        code_s, out_s, err_s = self._run_cli(["status", "--compiler", str(comp), "--json"], fake, home=home)
        self.assertEqual(code_s, 0, f"status stderr:\n{err_s}")
        report = json.loads(out_s)
        self.assertEqual(report["proof_target"], "x86_64-windows")
        crate_rep = [c for c in report["crates"] if c["name"] == "winapp"][0]
        self.assertEqual(crate_rep["state"], "proved", f"unexpected status: {crate_rep}")
        self.assertEqual(
            [f for f in crate_rep["unproved_files"] if f.endswith(".windows.rt")],
            [],
            "status for x86_64-windows must not mark .windows.rt as unproved",
        )

        # Tampering with winapp.exe.verdict.txt invalidates status
        verdict_bin.write_bytes(b"tampered")
        code_t, out_t, _ = self._run_cli(["status", "--compiler", str(comp), "--json"], fake, home=home)
        self.assertEqual(code_t, 0)
        rep_t = json.loads(out_t)
        crate_t = [c for c in rep_t["crates"] if c["name"] == "winapp"][0]
        self.assertEqual(crate_t["state"], "unproved")

    def test_prove_windows_link_exe_uses_verdict_not_unproved(self):
        comp = make_compiler(self.tmp / "comp")
        make_windows_kit(comp)
        self._make_app()
        fake = Exec()
        home = self.tmp / "home"
        code, out, err = self._run_cli(
            ["prove", "--compiler", str(comp), "--target", "x86_64-windows", "--link-exe"],
            fake,
            home=home,
        )
        self.assertEqual(code, 0, f"stderr:\n{err}\nstdout:\n{out}")
        build_cmds = [cmd for cmd, _ in fake.calls if cmd[1] == "build"]
        self.assertEqual(len(build_cmds), 1, f"expected one build call, got: {fake.steps()}")
        bcmd = build_cmds[0]
        self.assertIn("--verdict", bcmd)
        self.assertNotIn("--unproved", bcmd, "verified --link-exe MUST NOT pass --unproved!")
        self.assertNotIn("--unchecked", bcmd)
        self.assertEqual(bcmd[bcmd.index("--target") + 1], "x86_64-windows")
        self.assertTrue((self.root / "target/prove/bin/winapp.exe").is_file())
        self.assertTrue((self.root / "target/prove/bin/winapp.exe.verdict.txt").is_file())

    def test_prove_windows_refused_without_windows_kit(self):
        comp = make_compiler(self.tmp / "comp")
        make_kit(comp)  # Linux-only kit (no checked_windows_logic)
        self._make_app()
        fake = Exec()
        code, _, err = self._run_cli(
            ["prove", "--compiler", str(comp), "--target", "x86_64-windows"],
            fake,
        )
        self.assertNotEqual(code, 0)
        self.assertIn("checked_windows_logic", err)

    def test_link_exe_and_axiom_refused_on_linux_target(self):
        comp = make_compiler(self.tmp / "comp")
        make_kit(comp)
        self._make_app()
        fake = Exec()
        code1, _, err1 = self._run_cli(
            ["prove", "--compiler", str(comp), "--link-exe"],
            fake,
        )
        self.assertNotEqual(code1, 0)
        self.assertIn("--link-exe", err1)
        code2, _, err2 = self._run_cli(
            ["prove", "--compiler", str(comp), "--axiom", "winapi"],
            fake,
        )
        self.assertNotEqual(code2, 0)
        self.assertIn("--axiom", err2)


if __name__ == "__main__":
    unittest.main()
