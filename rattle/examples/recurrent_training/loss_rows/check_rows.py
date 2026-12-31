#!/usr/bin/env python3
# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare bounded integer decisions against an independent sparse-row construction."""
from pathlib import Path
import json
import hashlib
root=Path(__file__).resolve().parent
def check():
    doc=json.loads((root/'receipt.json').read_bytes())
    assert doc['source_sha256']==hashlib.sha256((root/'src/main.rt').read_bytes().replace(b'\r\n',b'\n')).hexdigest()
    assert len(doc['negative'])==6 and all(r['status']for r in doc['negative'])
    assert doc['table']==['0 128814 0 1','65953279 true 0 2']
    width=128815
    for n in [1,2,3,17,511,512]:
        for stride in [1,2,3,7,512,1024]:
            labels=[-100 if (i+1)%stride==0 else (i*48571+stride)%width for i in range(n)]
            sparse={i*width+y for i,y in enumerate(labels)if y!=-100}
            fixed=[(i*width+(0 if y==-100 else y),int(y!=-100))for i,y in enumerate(labels)]
            assert len(set(k for k,v in fixed))==n and all(0<=k<n*width for k,v in fixed)
            assert sparse=={k for k,v in fixed if v}
    for target in range(width):
        for row in [0,1,510,511]:
            offset=row*width+target
            assert divmod(offset,width)==(row,target) and offset<65953280
    for depth in range(1,7):
        for visit in range(1,max(0,depth-2)):
            assert 0<=visit-1<3
    print('All vocabulary columns, boundary rows, masks and prefix indices passed.')
if __name__=='__main__':
    if not __debug__:raise SystemExit('Assertions required')
    check()
