#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare every input, in order, to a pinned finite-moments-gram oracle."""
import hashlib
import json
from pathlib import Path
import sys

import live

PIN = '0d3f9b9e78a269751d4b9fa9c1f3743464ea10b3e200eba7cebf8b46028a6f46'


def compare(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("Expected oracle.py at 493211f966bd158d3ebaade347a7d8746682cc2a")
    # Execute only the pinned oracle, stopping its run() just after corpus generation.
    prefix, sep, _ = raw.decode().partition('    for a,b in cases:\n')
    if not sep:
        raise ValueError("Missing corpus loop")
    env = {}
    exec(compile(prefix + '    return cases\n', str(path), 'exec'), env)
    cases = env['run']()
    if cases != live.corpus():
        raise ValueError('Input pairs or ordering differ')
    serial = json.dumps(cases, separators=(',', ':')).encode('ascii')
    print(json.dumps(dict(oracle_sha256=PIN, identical_pairs=len(cases),
                          corpus_sha256=hashlib.sha256(serial).hexdigest()), indent=2))


if __name__ == '__main__':
    compare(Path(sys.argv[1]))
