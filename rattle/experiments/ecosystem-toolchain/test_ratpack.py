#!/usr/bin/env python3
"""Regression suite. In-memory resolver and CLI tests need no filesystem writes."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import ratpack as r


def fixture(name, version="1.0.0", deps=None, source=b"fn main() {}"):
    mf = {"schema": 1, "name": name, "version": version,
          "library": name in r.LIBRARIES, "root": "src/main.rs",
          "dependencies": deps or {}, "files": ["src/main.rs"]}
    prefix = name + "/" + version + "/"
    return {prefix + "package.json": r.canonical(mf),
            prefix + "src/main.rs": source}


class ResolverTests(unittest.TestCase):
    def setUp(self):
        self.data = fixture("app", deps={"math": "1.0.0", "core": "1.0.0"})
        self.data.update(fixture("math", deps={"core": "1.0.0"}))
        self.data.update(fixture("core"))
        self.compiler = b"fixture compiler identity"

    def read(self, path):
        return self.data[path]

    def resolve(self, compiler=None):
        return r.resolve(self.read, "app", "1.0.0", compiler or self.compiler)

    def change(self, obj, name="app", version="1.0.0"):
        key = name + "/" + version + "/package.json"
        mf = r.parse(self.data[key])
        mf.update(obj)
        self.data[key] = r.canonical(mf)

    def test_topological_diamond_and_deterministic(self):
        first, _ = self.resolve()
        second, _ = self.resolve()
        self.assertEqual(first, second)
        self.assertEqual([p["name"] for p in first["packages"]], ["core", "math", "app"])

    def test_exact_versions_conflict(self):
        self.change({"dependencies": {"core": "2.0.0"}}, name="math")
        self.data.update(fixture("core", "2.0.0"))
        with self.assertRaisesRegex(r.PackError, "version conflict"):
            self.resolve()

    def test_cycle(self):
        self.change({"dependencies": {"app": "1.0.0"}}, name="math")
        with self.assertRaisesRegex(r.PackError, "cycle"):
            self.resolve()

    def test_range_rejected(self):
        for version in ("^1.0", "1١.0.0"):
            self.change({"dependencies": {"math": version}})
            with self.assertRaisesRegex(r.PackError, "exact version"):
                self.resolve()

    def test_duplicate_json_rejected(self):
        key = "app/1.0.0/package.json"
        self.data[key] = self.data[key].replace(b'"schema":1', b'"schema":1,"schema":1')
        with self.assertRaisesRegex(r.PackError, "duplicate JSON"):
            self.resolve()

    def test_undeclared_module_not_staged(self):
        self.data["app/1.0.0/src/injected.rt"] = b"not listed"
        _, snapshot = self.resolve()
        self.assertNotIn("src/injected.rt", snapshot["app"])

    def test_forbidden_paths(self):
        for path in ("src/../x.rt", "/src/x.rt", "src/x,y.rt", "src/a\\b.rt", "src//x.rt"):
            with self.subTest(path=path):
                self.change({"files": ["src/main.rs", path]})
                with self.assertRaises(r.PackError):
                    self.resolve()

    def test_bad_library_class(self):
        self.change({"library": True})
        with self.assertRaisesRegex(r.PackError, "classification"):
            self.resolve()

    def test_manifest_identity(self):
        self.change({"name": "different"})
        with self.assertRaisesRegex(r.PackError, "identity"):
            self.resolve()

    def test_source_hash_and_compiler_tamper(self):
        lock, _ = self.resolve()
        with self.assertRaisesRegex(r.PackError, "lock mismatch"):
            r.check_lock(lock, self.resolve(b"changed compiler")[0])
        self.data["math/1.0.0/src/main.rs"] += b"\n"
        with self.assertRaisesRegex(r.PackError, "lock mismatch"):
            r.check_lock(lock, self.resolve()[0])

    def test_manifest_bytes_bound(self):
        lock, _ = self.resolve()
        self.data["app/1.0.0/package.json"] += b" "
        with self.assertRaisesRegex(r.PackError, "lock mismatch"):
            r.check_lock(lock, self.resolve()[0])

    def test_snapshot_defends_persistent_tamper(self):
        lock, snapshot = self.resolve()
        self.data["app/1.0.0/src/main.rs"] = b"modified afterwards"
        self.assertEqual(r.digest(snapshot["app"]["src/main.rs"]),
                         lock["packages"][-1]["files"]["src/main.rs"])

    def test_build_argv_matches_upstream_documented_build_syntax(self):
        lock, _ = self.resolve()
        argv = r.build_argv(lock, "/compiler path/rattle", "/output path/worker", "/stage path")
        self.assertEqual(argv, ["/compiler path/rattle", "build", "--unproved", "--crate-name",
                                "app", "--output", "/output path/worker", "--library-crates", "core",
                                "core=/stage path/core/src/main.rs",
                                "math=/stage path/math/src/main.rs,core",
                                "app=/stage path/app/src/main.rs,core,math"])
        with self.assertRaisesRegex(r.PackError, "comma"):
            r.build_argv(lock, "/compiler", "/output", "/stage,unsafe")

    def test_budget(self):
        with patch.object(r, "MAX_TOTAL", 20):
            with self.assertRaisesRegex(r.PackError, "budget"):
                self.resolve()

    def test_cli_lock_check_plan_build(self):
        common = ["--registry", "/registry", "--compiler", "/tool/rattle",
                  "--name", "app", "--version", "1.0.0"]
        calls = []
        state = {}

        def reader(base, relative, maxsize=r.MAX_FILE):
            if base == Path("/tool"):
                return self.compiler
            if base == Path("/locked"):
                return state["lock"]
            return self.read(relative)

        def builder(lock, snapshot, compiler, output, timeout):
            calls.append((lock, snapshot, compiler, output, timeout))
            self.assertEqual(compiler, self.compiler)
            self.assertEqual(snapshot["math"]["src/main.rs"], self.data["math/1.0.0/src/main.rs"])
            return {"mode":"unproved", "test_adapter":True}

        def run(action, extra=()):
            buf = io.BytesIO()
            rc = r.main([action, *common, *extra], read=reader, build_fn=builder, out=buf)
            return rc, buf.getvalue()

        rc, state["lock"] = run("lock")
        self.assertEqual(rc, 0)
        locked = ["--lock", "/locked/ratpack.lock"]
        self.assertEqual(r.parse(run("check", locked)[1])["status"], "locked")
        self.assertIn("--unproved", r.parse(run("plan", locked)[1])["argv"])
        self.assertEqual(run("build", [*locked, "--unproved", "--output", "/dest"])[0], 0)
        self.assertEqual(len(calls), 1)
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                run("build", [*locked, "--output", "/dest"])
        self.data["app/1.0.0/src/main.rs"] = b"tampered"
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(run("build", [*locked, "--unproved", "--output", "/dest"])[0], 1)
        self.assertEqual(len(calls), 1)


# This test exercises actual filesystem vendor and executable publication.
# Run it explicitly when writable temporary storage is available.
class DiskTests(unittest.TestCase):
    def test_vendor_build_real_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            registry, source, compiler = root / "registry", root / "source", root / "fake"
            (source / "src").mkdir(parents=True)
            (source / "src" / "main.rs").write_text("fn main() {}\n")
            # Trusted compiler double: validates the exact argument form and
            # staged source rather than claiming Rattle was compiled.
            compiler.write_text("""#!/usr/bin/env python3
import os, pathlib, sys
assert sys.argv[1:4] == ['build','--unproved','--crate-name']
assert sys.argv[4:6] == ['app','--output']
source = pathlib.Path(sys.argv[7].split('=',1)[1])
assert source.read_text() == 'fn main() {}\\n'
out = pathlib.Path(sys.argv[6])
out.write_text('#!/bin/sh\\nprintf OK\\n')
out.chmod(0o700)
""")
            from argparse import Namespace
            r.vendor(Namespace(registry=registry, source=source, name="app",
                               version="1.0.0", root="src/main.rs", dep=[]))
            code = compiler.read_bytes()
            lock, snapshot = r.resolve(lambda p:r.disk_read(registry,p), "app","1.0.0",code)
            out = root / "output"
            receipt = r.build(lock, snapshot, code, out, 10)
            import subprocess
            self.assertEqual(subprocess.check_output([str(out)]), b"OK")
            self.assertEqual(receipt["output_sha256"],r.digest(out.read_bytes()))
            with self.assertRaisesRegex(r.PackError, "exists"):
                r.build(lock,snapshot,code,out,10)

    def test_symlink_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "regular").write_bytes(b"hello")
            (root / "link").symlink_to(root / "regular")
            with self.assertRaisesRegex(r.PackError, "symlink"):
                r.disk_read(root,"link")


if __name__ == "__main__":
    unittest.main()
