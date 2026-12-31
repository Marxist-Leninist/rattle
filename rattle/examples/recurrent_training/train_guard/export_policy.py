#!/usr/bin/env python3
# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Generate data for older CPUs from a checked Rattle build. No model or network inputs."""
import hashlib,itertools,json,subprocess as sp,sys
from pathlib import Path
p=Path(__file__).resolve().parent
binary=p/'target/prove/bin/train_guard'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def export(receipt):
    doc=json.loads(receipt.read_bytes())
    assert __debug__ and doc['source_sha256']==sha(p/'src/main.rt')
    assert doc['proof_sha256']==sha(p/'proofs/Lib.antt') and doc['binary_sha256']==sha(binary)
    assert len(doc['negative'])==10 and doc['contracts']==10 and doc['console_cases']==74
    rows=[]
    for ok,pending,enough,aged,first,second in itertools.product([0,1],repeat=6):
        args=[str(i)for i in (ok,pending,3 if enough else 2,45 if aged else 44,first,second)]
        out=int(sp.check_output([binary,'wifi',*args],timeout=3))
        assert out==(0 if ok or pending or not enough or not aged else 1 if first else 2 if second else 0)
        rows.append(out)
    return dict(source=doc['source_sha256'],binary=doc['binary_sha256'],rows=rows)
if __name__=='__main__':
    print(json.dumps(export(Path(sys.argv[1])),separators=(',',':')))
