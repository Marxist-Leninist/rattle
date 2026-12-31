# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Read the approved Rattle program outputs and exchange aligned rows without re-sampling."""
import json,hashlib
from pathlib import Path
BASE=Path(__file__).resolve().parent
def require(condition,message):
    if not condition:raise ValueError(message)
def read(name):
    p=BASE/'verified'/name
    return json.loads(p.read_bytes())
MEASURE=read('mix-receipt.json')
GUARD=read('receipt.json')
def digest(path):return hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
def verify():
    for pkg,meta,n in [('train_guard',GUARD,10),('mix_rows',MEASURE,5)]:
        require(digest(BASE/pkg/'src'/'main.rt')==meta['source_sha256'],'Rattle source changed')
        require(digest(BASE/pkg/'proofs'/'Lib.antt')==meta['proof_sha256'],'rules changed')
        require(meta['contracts']==n and len(meta['negative'])==n and all(r['status']!=0 for r in meta['negative']),'no proof receipt')
    require(list(map(tuple,MEASURE['table']))==[(7,13),(3,12),(7,9),(3,8)],'unexpected routing')
    require(GUARD['stdout'][:3]==['odd 1 1 2 4','even 1 2 2 6','first_grad 0 0 2 4'],'unexpected depths')
verify()
DEPTHS=tuple(tuple(map(int,x.split()[1:]))for x in GUARD['stdout'][:2])
def plan(step):
    require(type(step)is int and step>0,'positive one-based optimizer step required')
    aa,bb=MEASURE['table'][((step-1)//2)%4]
    return tuple(bb if i==aa else aa if i==bb else i for i in range(16))
def route(step,ids,weights):
    require(tuple(ids.shape)==tuple(weights.shape)==(4,4,513),'expected four groups of four 513-ID sequences')
    # One index for both arrays. The first two rows used by the relay stay fixed.
    idx=list(plan(step))
    def order(t):return t.reshape(16,513)[idx].reshape(4,4,513)
    return order(ids),order(weights)
def exposure(mixed):
    exits={1:0,2:0,4:0,6:0}
    hinge=raw=0
    for step in range(1,9):
        order=plan(step) if mixed else tuple(range(16))
        require(sorted(order)==list(range(16)) and [order[j]for j in order]==list(range(16)),'row loss')
        require(order[:2]==(0,1),'bridge input changed')
        k=DEPTHS[(step-1)%2]
        for slot in (3,7):
            i=order.index(slot);depth=k[i//4]
            exits[depth]+=1
            hinge+=int(depth>1 and i%4<2)
            raw+=int(depth>=4 and i%4==0)
    return dict(exit_rows=exits,reference_rows=hinge,raw_rows=raw)
if __name__=='__main__':
    assert exposure(False)=={'exit_rows':{1:12,2:4,4:0,6:0},'reference_rows':0,'raw_rows':0}
    assert exposure(True)=={'exit_rows':{1:6,2:6,4:2,6:2},'reference_rows':8,'raw_rows':2}
    verify()
    for step in range(1,25001):
        perm=plan(step)
        assert perm[:2]==(0,1)and sorted(perm)==list(range(16))and perm==plan(step+8)
    print(json.dumps(dict(original=exposure(False),rotated=exposure(True),steps_checked=25000)))
