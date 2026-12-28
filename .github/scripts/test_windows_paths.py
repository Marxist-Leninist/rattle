"""Run the Windows checkout gate on paths staged in an empty Git index."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("windows_paths.py").resolve()


def check_paths(*paths):
    with tempfile.TemporaryDirectory() as repo:
        def git(*args, data=b""):
            return subprocess.run(
                ["git", "-c", "core.ignorecase=false", *args], cwd=repo,
                input=data, capture_output=True, check=True,
            ).stdout

        git("init", "-q")
        blob = git("hash-object", "-w", "--stdin").strip()
        entries = b"".join(b"100644 " + blob + b"\t" + path.encode() + b"\0" for path in paths)
        git("update-index", "-z", "--index-info", data=entries)
        return subprocess.run([sys.executable, SCRIPT], cwd=repo, text=True, capture_output=True)


class FileDirectoryCollisions(unittest.TestCase):
    def test_file_also_needed_as_directory(self):
        result = check_paths("Docs/Intro", "docs/INTRO/examples/demo.rt")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        for path in ("Docs/Intro", "docs/INTRO/examples/demo.rt"):
            self.assertIn(f"::error file={path}::", result.stdout)

    def test_shared_directories_and_partial_prefixes_are_ok(self):
        result = check_paths("Docs/one.rt", "docs/two.rt", "Doc", "DocsExtra/three.rt")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
