# SPDX-License-Identifier: Apache-2.0
"""Set LEDGER and MONITOR to the two executable paths. Run from this directory."""
from pathlib import Path
from hashlib import sha256
from tempfile import TemporaryDirectory
import itertools
import json
import os
import unittest
from ledger import Ledger
from measure import measure, HERE
from window import compare
from stop import decode
from compose import Image

class Accounting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ledger=Ledger(os.environ["LEDGER"])
        cls.monitor=Path(os.environ["MONITOR"])

    def test_small_union(self):
        intervals=list(itertools.combinations_with_replacement(range(4),2))
        for a,b in itertools.product(intervals,repeat=2):
            self.assertEqual(self.ledger.union([a,b,a]),len(set(range(*a))|set(range(*b))))

    def test_admission(self):
        self.assertEqual(sum(self.ledger.selftest().values()),64)

    def test_sticky(self):
        ok=True
        for match in (False,True,True):
            ok=self.ledger.gate("admit",ok,True,True,True,match)
            self.assertFalse(ok)

    def test_reject_noncomparable(self):
        self.assertFalse(self.ledger.gate("shared",False,True,True,True))

    def test_wrong_build(self):
        with self.assertRaises(ValueError):
            compare(self.ledger,{"mode":"on-disk-image","build_id":"A"},
                    {"mode":"captured-runtime-snapshot","build_id":"B"})

    def test_coordinates(self):
        for rows in [[(0,2**64)],[(1,0)],[(-1,0)],[(True,2)]]:
            with self.assertRaises(ValueError):
                self.ledger.union(rows)

    def test_stop_wrong_branch_boundary(self):
        image=Image(self.monitor.read_bytes())
        raw=bytearray(image.function("rt_child_stop",".text")[1])
        raw[0x26]^=1
        with self.assertRaisesRegex(ValueError,"block boundary"):
            decode(image,raw)

    def test_wrong_monitor(self):
        with TemporaryDirectory() as root:
            p=Path(root)/"mutant"
            p.write_bytes(self.monitor.read_bytes()+b"x")
            with self.assertRaisesRegex(ValueError,"wrong monitor"):
                measure(self.ledger,p)

    def test_replay(self):
        with TemporaryDirectory() as root:
            p=Path(root)/"manifest"
            result=measure(self.ledger,self.monitor,p)
            self.assertEqual(result,json.loads((HERE/"counts.json").read_bytes()))
            self.assertEqual(p.read_bytes(),(HERE/"monitor.manifest.json").read_bytes())
            with self.assertRaises(FileExistsError):
                measure(self.ledger,self.monitor,p)

if __name__=="__main__":
    unittest.main()
