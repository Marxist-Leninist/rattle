#!/usr/bin/env python3
# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Join a proved rank cycle to the actual slot and depth tables. Exhaustively replay the composition."""
from pathlib import Path
import json,sys,collections
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from cycle import source_ids,route,require,GROUPS
import schedule

def depth(step,j,exchange=True):
    original=(3,7)[j]
    where=schedule.plan(step).index(original) if exchange else original
    return schedule.DEPTHS[(step-1)%2][where//4]


def check(size=6000):
    require(type(size)is int and size>=16 and size%16==0, "size")
    rounds=size//2
    depths=[[]for _ in range(size)]
    def fresh():return [set() for _ in range(size)]
    plain,swapped,cycled=fresh(),fresh(),fresh()
    counts=[]
    for epoch in range(8):
        seen=set()
        for block in range(0,rounds,8):
            members=[]
            for off in range(8):
                step=epoch*rounds+block+off+1
                ids=source_ids(step,size)
                members.extend(ids)
                for j,x in enumerate(ids):
                    y=2*(block+off)+j
                    plain[y].add(depth(step,j,False))
                    swapped[y].add(depth(step,j))
                    cycled[x].add(depth(step,j))
                    depths[x].append(depth(step,j))
            require(sorted(members)==list(range(block*2,block*2+16)), "wrong IDs in a training window")
            seen.update(members)
        require(len(seen)==size, "incomplete epoch")
        counts.append(len(seen))
    expected={1:3,2:3,4:1,6:1}
    for sequence in depths:
        require(collections.Counter(sequence)==expected,"imbalanced depths")
        for start in range(8):
            interval=(sequence+sequence)[start:start+4]
            require(sum(k in (4,6)for k in interval)==1, "wrong four-visit coverage")
    def covered(data):
        return dict(at_least_one_deep=sum(bool(x&{4,6})for x in data),both=sum({4,6}<=x for x in data))
    require(covered(plain)=={'at_least_one_deep':0,'both':0},'fixed control')
    require(covered(swapped)=={'at_least_one_deep':size//4,'both':0},'exchange-only control')
    require(covered(cycled)=={'at_least_one_deep':size,'both':size},'cycle coverage')
    for i in range(1,rounds*8+1):
        require(source_ids(i,size)==source_ids(i+rounds*8,size),"nonperiodic")
    controls=[(a,size) for a in (0,False,True,-1,2.5,2**32)]
    controls.extend((1,s)for s in (0,True,1,15,17,-16,6000.,'6000'))
    for step,n in controls:
        try:source_ids(step,n)
        except ValueError:pass
        else:raise AssertionError('invalid range accepted')
    return dict(size=size,steps=rounds*8,epoch_size=rounds,unique_by_epoch=counts,
                fixed=covered(plain),exchange_only=covered(swapped),cycle=covered(cycled),
                per_example=expected,rolling_checks=8*size,invalid=len(controls))


def horizon(begin=12001,end=25000,size=6000):
    require((begin-1)%(size//2)==0 and end>=begin, "start with a fresh epoch")
    rows=collections.defaultdict(list)
    for step in range(begin,end+1):
        for i,j in enumerate(source_ids(step,size)):
            rows[j].append(depth(step,i))
    out=dict(begin=begin,end=end,all_rows=len(rows),placements=sum(len(x)for x in rows.values()),
             at_least_one_deep=sum(bool(set(x)&{4,6})for x in rows.values()),
             both=sum({4,6}<=set(x)for x in rows.values()))
    return out


def tensors():
    import torch
    torch.set_num_threads(1)
    size=32
    x=-torch.arange(16*513).reshape(4,4,513)-1
    w=torch.ones_like(x,dtype=torch.float32)
    extra=torch.arange(size*513).reshape(size,513)
    mask=(extra%11<5).to(torch.uint8)
    keep=x.clone(),w.clone(),extra.clone(),mask.clone()
    for step in range(1,8*(size//2)+1):
        out,weight=route(step,x,w,extra,mask,schedule=schedule)
        expected=x.clone();scale=w.clone()
        for j,i in enumerate(source_ids(step,size)):
            expected[j,3]=extra[i]
            scale[j,3]=torch.where(mask[i].bool(),1.35,1.)
        restore,again=schedule.route(step,out,weight)
        require(torch.equal(restore,expected)and torch.equal(again,scale),"row or mask was lost")
        require(torch.equal(x[0,:2],out[0,:2])and torch.equal(w[0,:2],weight[0,:2]),"changed bridge rows")
    require(all(torch.equal(a,b)for a,b in zip(keep,(x,w,extra,mask))),"modified caller buffers")
    for bad in (mask[:12],mask.short(),mask+1,mask[:,:512]):
        try:route(1,x,w,extra,bad,schedule=schedule)
        except ValueError:pass
        else:raise AssertionError('invalid mask admitted')
    return {'steps':128,'bad_masks':4,'original_untouched':True}


if __name__=='__main__':
    result=check()
    result['example_window']=horizon()
    if '--torch' in sys.argv:result['tensor_alignment']=tensors()
    print(json.dumps(result,sort_keys=True))
