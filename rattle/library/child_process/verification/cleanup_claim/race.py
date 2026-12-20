#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Start 32 local claim processes in eight slots against the same free snapshot."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent


def main():
    with TemporaryDirectory() as scratch:
        target = Path(scratch)/"fixture"
        original = b"scratch contents"
        target.write_bytes(original)
        database = Path(scratch)/"test.db"

        def cli(*args):
            p = subprocess.run([sys.executable, "-B", HERE/"track.py", "--db", database, *args],
                               capture_output=True, text=True, timeout=15)
            result = json.loads(p.stdout)
            if p.returncode != (0 if result["ok"] else 1):
                raise RuntimeError("CLI status is inconsistent")
            return result

        def claim(i):
            return cli("claim", target, "--agent", f"worker-{i}", "--generation", "0", "--phase", "0")

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(claim, range(32)))
        passed = sum(r["ok"] for r in results)
        stale = sum("stale" in r.get("error","") for r in results)
        generation = cli("status", target)["row"]["generation"]
        events = len(cli("status")["recent"])
        intact = target.read_bytes() == original
        if (passed,stale,generation,events,intact) != (1,31,1,1,True):
            raise RuntimeError("Unexpected race result")
        files = ("track.py","guard_status.py","policy.py","race.py")
        print(json.dumps(dict(contenders=32, parallelism=8, committed=passed, rejected_stale=stale,
                              generation=generation, events=events, target_bytes_unchanged=intact,
                              max_child_rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
                              ledger_bytes=database.stat().st_size,
                              hashes={f:hashlib.sha256((HERE/f).read_bytes()).hexdigest() for f in files}),indent=2))


if __name__=="__main__":
    main()
