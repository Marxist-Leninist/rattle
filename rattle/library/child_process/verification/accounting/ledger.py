# SPDX-License-Identifier: Apache-2.0
"""Run the Rattle counters with independent checks at the Python boundary."""
from hashlib import sha256
from pathlib import Path
import subprocess

def require(value, why):
    if not value:
        raise ValueError(why)

def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()

class Ledger:
    def __init__(self, exe):
        self.path = Path(exe).resolve(strict=True)
        self.hash = digest(self.path)

    def query(self, mode, *args):
        require(digest(self.path) == self.hash, "ledger changed")
        raw = subprocess.check_output([self.path, mode, *map(str, args)], timeout=5)
        require(raw == (str(int(raw)) + "\n").encode() and 0 <= int(raw) < 2**64,
                "invalid ledger response")
        return int(raw)

    def gate(self, mode, *flags):
        require(len(flags) == {"shared":4, "admit":5}[mode] and
                all(type(f) is bool for f in flags), "bad admission input")
        value = self.query(mode, sum(int(f) << i for i,f in enumerate(flags)))
        require(value == int(all(flags)), "decision mismatch")
        return bool(value)

    def union(self, spans):
        rows = sorted(spans)
        require(all(type(lo) is int and type(hi) is int and 0 <= lo <= hi < 2**64
                    for lo, hi in rows), "bad interval")
        total = self.query("union", *(n for row in rows for n in row))
        events = sorted([(lo, 1) for lo, _ in rows] + [(hi, -1) for _, hi in rows])
        previous = active = check = 0
        for pos, step in events:
            if active:
                check += pos - previous
            active += step
            previous = pos
        require(total == check, "union mismatch")
        return total

    def selftest(self):
        for name,bits in (("admit",5),("shared",4)):
            for mask in range(1<<bits):
                self.gate(name, *(bool(mask & 1<<i) for i in range(bits)))
        end = 2**64-1
        for values in [(0,0,0,0),(end,0,end,0),(end,1,end,0),(1,end,end,1),
                       (0,0,0,1),(7,1,8,1),(7,0,8,1)]:
            x,y,z,r = values
            require(self.query("fits",*values) == int(x+y+r<=z), "fits")
        self.union([])
        self.union([(0,end),(1,2),(1,2),(end,end)])
        self.union([(8,12),(11,13),(13,20),(33,42),(18,23)])
        for args in [("union",2,1),("union",1,2,0,1),("union",1),("admit",32),
                     ("shared",16),("fits",2**64,1,2,3)]:
            result = subprocess.run([self.path,*map(str,args)], capture_output=True, timeout=5)
            require(result.returncode == 2 and not result.stdout, "malformed input accepted")
        return {"decisions":48, "resource_edges":7, "unions":3, "malformed_rejected":6}
