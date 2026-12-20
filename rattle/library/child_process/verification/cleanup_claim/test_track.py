# SPDX-License-Identifier: Apache-2.0
"""Hermetic, unprivileged SQLite tracker integration checks on local fixture data."""
import concurrent.futures
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import track
import guard_status

D = "ab"*32
PLAN = "56"*32
BAD = "09"*32


class Tracker(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.db = self.root / "private" / "tracker.db"
        self.item = self.root / "source"
        self.item.write_bytes(b"hello")
        self.now = 100

    def call(self, *args):
        argv = ["--db",str(self.db),*map(str,args)]
        return track.run(track.parse(argv),clock=lambda:self.now)

    def state(self, path=None):
        return self.call("status",path or self.item)["row"]

    def change(self,verb,agent="a",path=None,**kwargs):
        target=path or self.item
        old=self.state(target)
        fields=dict(agent=agent,generation=old["generation"],phase=old["phase"])
        if verb in ("backup","verify","plan","apply"):
            fields.update(digest=D,bytes=5,receipt=verb+"-receipt")
        if verb in ("plan","apply"):
            fields.update(plan=PLAN)
        fields.update(kwargs)
        flattened = [s for k,v in fields.items() for s in ("--"+k,v)]
        return self.call(verb,target,*flattened)["row"]

    def reject(self,*args,**kwargs):
        with self.assertRaises(track.Refusal):
            self.change(*args,**kwargs)

    def setup_to(self,stage):
        for i,verb in enumerate(("claim","backup","verify","plan","apply"),1):
            row=self.change(verb)
            self.assertEqual((row["phase"],row["generation"]),(i,i))
            if i==stage:
                break

    def test_guard_summary(self):
        for i in range(12):
            key = f"{i:032x}"
            item = self.root / (key+".json")
            item.write_text(json.dumps(dict(receipt_id=key,state="applied",unrelated="private")))
            os.utime(item,(i,i))
        (self.root/("a"*32+".json")).write_bytes(b"x"*(guard_status.LIMIT+1))
        (self.root/("b"*32+".json")).symlink_to(self.item)
        (self.root/("c"*32+".json")).write_text("{")
        os.mkfifo(self.root/("d"*32+".json"))
        report=guard_status.sample(self.root)
        states=[r["state"] for r in report["recent"]]
        self.assertEqual(len(states),8)
        self.assertEqual(states.count("applied"),6)
        self.assertIn("skipped_large",states)
        self.assertIn("unreadable_or_changed",states)
        self.assertNotIn("private",json.dumps(report))

    def test_status_no_writes(self):
        self.assertEqual(self.state()["phase"],0)
        self.assertFalse(self.db.exists())
        self.assertIn("guide",self.call())

    def test_legal_flow_and_tombstone(self):
        self.setup_to(5)
        self.item.rename(self.root/"moved")
        self.assertEqual(self.change("complete")["generation"],6)
        self.assertEqual(self.call()["recent"][0]["bytes"],5)
        self.assertEqual(self.call()["recent"][0]["digest"],D)
        self.assertEqual(self.call()["active_count"],0)
        self.item.write_bytes(b"hello")
        self.reject("claim",generation=0)
        self.assertEqual(self.change("claim","b")["generation"],7)
        self.assertEqual(self.item.read_bytes(),b"hello")

    def test_repair_restarts(self):
        self.setup_to(5)
        self.now=1200
        self.reject("claim","b")
        self.reject("release")
        self.reject("complete","b")
        self.assertEqual(self.change("fail")["phase"],6)
        self.reject("claim","b")
        self.reject("repair","b")
        row=self.change("repair")
        self.assertEqual([row[k] for k in track.EMPTY],["","",0,0,"","","",""])
        self.assertEqual(row["phase"],1)
        self.reject("apply")
        self.change("release")
        self.assertEqual(self.state()["generation"],8)

    def test_lease_boundaries(self):
        self.change("claim",ttl=2)
        self.now=101
        self.reject("claim","b")
        self.reject("renew",ttl=1)
        self.change("renew",ttl=3)
        self.now=104
        self.reject("renew")
        self.reject("backup")
        row=self.change("claim","b")
        self.assertEqual(row["agent"],"b")
        self.reject("backup",agent="a")
        self.reject("backup",agent="b",generation=2)

    def test_stale_phase_or_generation(self):
        self.change("claim")
        self.reject("release",phase=0)
        self.reject("release",generation=0)
        self.reject("release",generation=2)
        self.reject("complete")
        self.assertEqual(self.state()["generation"],1)

    def test_ancestor_descendant_and_path_boundaries(self):
        folder=self.root/"a"
        folder.mkdir()
        sibling=self.root/"aa"
        sibling.mkdir()
        child=folder/"child"
        child.mkdir()
        self.change("claim",path=folder)
        self.reject("claim","b",child)
        self.change("claim","b",sibling)
        self.assertEqual(self.state(child)["overlap"]["path"],str(folder))
        self.change("release",path=folder)
        self.change("claim","b",child)
        self.reject("claim","a",folder)

    def test_alias_pinning(self):
        link=self.root/"alias"
        link.symlink_to(self.item)
        hard=self.root/"hard"
        os.link(self.item,hard)
        self.reject("claim",path=link)
        self.change("claim")
        self.reject("claim","b",hard)
        self.item.rename(self.root/"prior")
        self.item.write_bytes(b"hello")
        self.reject("backup")
        self.assertFalse(self.state()["pin_matches"])
        self.change("release")

    def test_canonical_paths(self):
        for bad in ("/","relative","//tmp",str(self.root)+"/./source",
                    str(self.root)+"/x/../source",str(self.root)+"//source"):
            self.reject("claim",path=bad)

    def test_evidence_mismatch_does_not_commit(self):
        self.setup_to(2)
        self.reject("verify",digest=BAD)
        self.reject("verify",bytes=4)
        self.reject("verify",receipt="backup-receipt")
        self.change("verify")
        self.reject("plan",bytes=6)
        self.reject("plan",digest=BAD)
        self.change("plan")
        self.reject("apply",plan=BAD)
        self.reject("apply",digest=BAD)
        self.reject("apply",bytes=6)
        self.assertEqual(len(self.call()["recent"]),4)
        self.assertEqual(self.change("apply")["generation"],5)
        self.reject("apply",generation=4,phase=4)

    def test_malformed_arguments(self):
        for value in ("","a b","x"*81):
            self.reject("claim",value)
        self.reject("claim",ttl=0)
        self.reject("claim",ttl=86401)
        self.change("claim")
        self.reject("backup",receipt="")
        self.reject("backup",receipt="x"*193)
        self.reject("backup",digest=D.upper())
        self.reject("backup",bytes=0)

    def test_uint64(self):
        self.change("claim")
        maximum = 2**64-1
        for op in ("backup","verify","plan","apply"):
            self.assertEqual(self.change(op,bytes=maximum)["size"],maximum)
        self.assertEqual(self.call()["recent"][0]["bytes"],maximum)
        self.assertRaises(Exception,track.number,str(maximum+1))

    def test_two_processes_one_acquire(self):
        def attempt(agent):
            cmd=[sys.executable,"-B",str(Path(track.__file__).resolve()),"--db",str(self.db),
                 "claim",str(self.item),"--agent",agent,"--generation","0","--phase","0"]
            p=subprocess.run(cmd,capture_output=True,text=True,timeout=15)
            return p.returncode,json.loads(p.stdout)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            results=list(pool.map(attempt,("x","y")))
        self.assertEqual(sorted(x[0] for x in results),[0,1])
        self.assertEqual(self.state()["generation"],1)
        self.assertIn("stale",next(x[1]["error"] for x in results if x[0]))

    def test_bounded_history_and_sqlite_integrity(self):
        for i in range(track.KEEP+2):
            verb="claim" if i%2==0 else "release"
            args=track.argparse.Namespace(verb=verb,path=str(self.item),phase=i%2,
                    generation=i,agent="a",ttl=5,receipt="",db=str(self.db))
            track.run(args,clock=lambda:self.now)
        with sqlite3.connect(self.db) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM events").fetchone()[0],track.KEEP)
            self.assertEqual(db.execute("PRAGMA integrity_check").fetchone()[0],"ok")
        self.assertEqual(self.state()["generation"],track.KEEP+2)
        self.assertEqual(len(self.call()["recent"]),20)


if __name__=="__main__":
    unittest.main()
