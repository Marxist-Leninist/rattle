#!/usr/bin/env python3
import subprocess
import sys
import unittest
import bridge as b


class BridgeTests(unittest.TestCase):
    def test_exact_binary_echo(self):
        raw = bytes(range(256)) * 16
        self.assertEqual(b.invoke(["/bin/cat"],raw),raw)

    def test_empty_echo(self):
        self.assertEqual(b.invoke(["/bin/cat"],b""),b"")

    def test_input_limit(self):
        with self.assertRaisesRegex(b.WorkerError, "input"):
            b.invoke(["/bin/cat"],b"x"*4097)

    def test_stdout_limit(self):
        with self.assertRaisesRegex(b.WorkerError, "output"):
            b.invoke([sys.executable,"-c","print('x'*8192)"],b"")

    def test_stderr_limit(self):
        with self.assertRaisesRegex(b.WorkerError, "output"):
            b.invoke([sys.executable,"-c","import sys;sys.stderr.write('x'*8192)"],b"")

    def test_nonzero_exit(self):
        with self.assertRaisesRegex(b.WorkerError, "status 7"):
            b.invoke([sys.executable,"-c","raise SystemExit(7)"],b"")

    def test_timeout(self):
        with self.assertRaisesRegex(b.WorkerError, "deadline"):
            b.invoke([sys.executable,"-c","import time;time.sleep(2)"],b"",.1)

    def test_relative_path_rejected(self):
        with self.assertRaisesRegex(b.WorkerError,"absolute"):
            b.invoke(["cat"],b"foo")


if __name__ == "__main__":
    unittest.main()
