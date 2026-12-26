# SPDX-License-Identifier: Apache-2.0
"""Run in an isolated process against a trusted build directory."""
from concurrent.futures import ThreadPoolExecutor
import ctypes as C
from hashlib import sha256
import itertools
import json
from pathlib import Path
import sys
from threading import Barrier

def probe(folder):
    folder = Path(folder).resolve()
    receipt = json.loads((folder/"receipt.json").read_text())
    for name in ("sg_gate.so", "sg_gate.so.axioms"):
        if sha256((folder/name).read_bytes()).hexdigest() != receipt["sha256"][name]:
            raise RuntimeError("Digest mismatch for " + name)
    gate = C.CDLL(str(folder/"sg_gate.so")).sg_can_compact
    gate.argtypes = [C.c_uint32] * 4
    gate.restype = C.c_uint32

    def check(values):
        result = gate(*values)
        if result != int(values == (1, 1, 1, 0)):
            raise RuntimeError(f"Unexpected return {result} on {values}")

    values = (0, 1, 2, 3, 255, 65535, 2**31 - 1, 2**31, 2**32 - 1)
    for args in itertools.product(values, repeat=4):
        check(args)
    barrier = Barrier(8, timeout=10)
    def worker(index):
        barrier.wait()
        for i in range(8192):
            flags = i ^ index
            check((flags & 1, (flags >> 1) & 1, (flags >> 2) & 1, (flags >> 3) & 1))
        return i + 1

    with ThreadPoolExecutor(8) as pool:
        cases = sum(pool.map(worker, range(8)))
    print(json.dumps({"sha256": receipt["sha256"]["sg_gate.so"],
                      "boundary_cases": len(values)**4, "threads": 8,
                      "concurrent_cases": cases, "mismatches": 0}))

if __name__ == "__main__":
    probe(sys.argv[1])
