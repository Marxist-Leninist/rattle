#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run the zlib benchmark reporter with synthetic timings (no codec execution).
Usage: python3 test_report_lead.py [path/to/report.js]
Requires Node 22+ and Linux for codecs.js's /proc/cpuinfo read.
"""
import csv
import math
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

REPORT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).with_name("report.js")).resolve()
STREAMS = ("isa-l:1", "lean-zip:6", "libdeflate:1", "libdeflate:6", "libdeflate:12",
           "rattle-faster:6", "zlib:6", "zlib:9", "zlib-ng:1", "zlib-ng:6")

def expected(groups):
    # Each group is one independent download, regardless of its number of files.
    logs = [math.fsum(map(math.log, group)) / len(group) for group in groups]
    mean = math.fsum(logs) / len(logs)
    if len(logs) == 1:
        return f"{math.exp(mean):.2f}"
    se = math.sqrt(math.fsum((x-mean)**2 for x in logs) /
                   ((len(logs)-1)*len(logs)))
    return f"{math.exp(mean):.2f} ({math.exp(mean-2*se):.2f}–{math.exp(mean+2*se):.2f})"

def run_report(files):
    with tempfile.TemporaryDirectory(prefix="rattle-lead-") as d:
        root = pathlib.Path(d)
        shutil.copyfile(REPORT, root/"report.js")
        for source in ("codecs.js", "plot.js"):
            shutil.copyfile(REPORT.with_name(source), root/source)
        (root/"package.json").write_text('{"type":"module"}')
        results = root/"results"
        results.mkdir()
        (results/"machine.txt").write_text("Model name: Synthetic benchmark only\n")
        with (results/"timings.csv").open("w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(("repeat", "unused", "kind", "format", "action", "codec", "build",
                        "setting", "file", "size", "coded", "times"))
            for repeat in (1, 2):
                for name, ratio in files:
                    for codec, levels in (("rattle-faster", range(1, 11)), ("zlib", range(1, 10))):
                        # Different compressed sizes prevent degenerate plot geometry.
                        for action, settings in (("compress", levels), ("decompress", STREAMS)):
                            for setting in settings:
                                time = 1000000 * repeat * (ratio if codec == "zlib" else 1)
                                w.writerow((repeat, "", "warm", "zlib", action, codec, "",
                                            setting, "files/held-out/"+name, 1048576,
                                            400000 if codec == "rattle-faster" else 420000, str(time)))
        result = subprocess.run(["node", str(root/"report.js")], cwd=root, capture_output=True, text=True, timeout=15)
        if result.returncode:
            raise AssertionError(result.stderr)
        report = (results/"report.md").read_text()
        rows = []
        for table in ("level 1", "level 6", "decoding"):
            header = f"| Lead, {table} | zlib |"
            section = report.split(header,1)[1].splitlines()
            rows.append(section[2].split("|")[2].strip())
        # Real plotting modules were used; all generated SVGs should exist.
        assert (results/"compress-warm-zlib-held-out.svg").stat().st_size
        assert (results/"decompress-warm-zlib-held-out.svg").stat().st_size
        return rows,report

class LeadTests(unittest.TestCase):
    def check(self, files, groups):
        rows, report = run_report(files)
        want = expected(groups)
        self.assertEqual(rows, [want]*3)
        self.assertNotIn("NaN", report)
    def test_single_file(self):
        self.check([("text-one",2)], [[2]])
    def test_chunks_are_one_download(self):
        self.check([("text-one@0",2),("text-one@1",8)], [[2,8]])
    def test_known_siblings_are_one_download(self):
        self.check([("text-altai",2),("text-canopee",8)], [[2,8]])
    def test_two_downloads(self):
        self.check([("text-one",2),("text-two",8)], [[2],[8]])
    def test_different_group_sizes(self):
        self.check([("text-one@0",2),("text-one@1",8),("text-one@2",2),("text-two",4)], [[2,8,2],[4]])
    def test_equal_downloads(self):
        self.check([("text-one",2),("text-two",2)], [[2],[2]])
    def test_slowdown(self):
        self.check([("text-one",0.5)], [[0.5]])
    def test_three_downloads(self):
        self.check([("text-one",1),("text-two",2),("text-three",4)], [[1],[2],[4]])
    def test_explanatory_text(self):
        _, report=run_report([("text-one",2)])
        self.assertIn("only when at least two independent downloads",report)

if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]], verbosity=2)
