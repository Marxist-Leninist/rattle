#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run the real summarizer CLI on synthetic TSV fixtures."""
import csv
import pathlib
import subprocess
import sys
import tempfile
import unittest

SCRIPT = pathlib.Path(__file__).with_name("summarize.py")
if len(sys.argv) > 1:
    SCRIPT = pathlib.Path(sys.argv.pop(1)).resolve()

def row(case, wall, code=0, detail="ok", system="antt", rss=2048):
    return [system, case, 1, wall, 0, 0, rss, code, 0, detail]

def report(*rows):
    with tempfile.TemporaryDirectory() as temp:
        tsv = pathlib.Path(temp) / "fixture.tsv"
        with tsv.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, delimiter="\t")
            w.writerow("system case rep wall_s user_s sys_s maxrss_kb exit load1 detail".split())
            w.writerows(rows)
        return subprocess.run([sys.executable, str(SCRIPT), str(tsv)],
                              check=True, capture_output=True, text=True, encoding="utf-8").stdout

class BaselineTests(unittest.TestCase):
    def test_failed_baseline(self):
        out = report(row("base", .5, 1, "failed"), row("big", 2))
        self.assertIn("| big | n/a (baseline failed: failed (exit 1)) [2.00–2.00] n=1 |", out)
        self.assertIn("| big | 2 |", out)  # RSS preserved
    def test_missing_baseline(self):
        self.assertIn("| big | n/a (baseline missing) [2.00–2.00] n=1 |", report(row("big", 2)))
    def test_successful_baseline(self):
        out = report(row("base", .5), row("big", 2), row("big", 3))
        self.assertIn("| base | 0.500 [0.50–0.50] n=1 |", out)
        self.assertIn("| big | 2.000 [2.00–3.00] n=2 |", out)
    def test_mixed_baseline(self):
        out = report(row("base", .5), row("base", 9, 124, "timeout"), row("big", 2))
        self.assertIn("| big | 1.500 [2.00–2.00] n=1 |", out)
        self.assertIn("1× timeout", out)
    def test_missing_family_does_not_use_generic(self):
        out = report(row("base", .5), row("antt_nf_1000", 2))
        self.assertIn("| antt_nf_1000 | n/a (baseline missing)", out)
    def test_family_specific_baseline(self):
        out = report(row("base", .5), row("antt_base", 1), row("antt_nf_1000", 2))
        self.assertIn("| antt_base | 1.000", out)
        self.assertIn("| antt_nf_1000 | 1.000", out)
    def test_failed_family_and_partial_case(self):
        out = report(row("base", .5), row("antt_base", 1, 124, "timeout"),
                     row("antt_conv_1000", 2), row("antt_conv_1000", 3, 137, "rsscap: killed"))
        self.assertIn("| antt_conv_1000 | n/a (baseline failed: timeout) [2.00–2.00] n=1 (1× out of memory) |", out)
    def test_failed_case_not_numeric(self):
        out = report(row("base", .5), row("big", 2, 124, "timeout"))
        self.assertIn("| big | timeout |", out)
    def test_other_system_not_used_as_baseline(self):
        out = report(row("base", .5, system="lean"), row("big", 2))
        self.assertIn("| big | n/a (baseline missing) [2.00–2.00] n=1 | — |", out)
    def test_negative_delta_not_clamped(self):
        out = report(row("base", 2), row("big", 1))
        self.assertIn("| big | -1.000 [1.00–1.00] n=1 |", out)

if __name__ == "__main__":
    unittest.main()
