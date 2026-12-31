#!/usr/bin/env python3
# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Check one common package offline. Optional PyTorch exercises the same adapter on synthetic sequences."""
from pathlib import Path
import argparse,json,itertools,hashlib,sys
import schedule
ROOT=Path(__file__).resolve().parent
def verify(peer=None):
    with (ROOT/'manifest.json').open(encoding='utf8')as f:files=json.load(f)
    for name,want in files.items():
        if (ROOT/name).resolve().is_relative_to(ROOT) and (p:=ROOT/name).is_file() and schedule.digest(p)==want:continue
        raise ValueError('digest mismatch for '+name)
    if peer is not None:
        loc=peer/'rattle/examples/recurrent_training'
        for n in [*files,'manifest.json']:
            if schedule.digest(ROOT/n)!=schedule.digest(loc/n):raise ValueError('peer drift in '+n)
    for step in range(1,25001):
        perm=schedule.plan(step)
        if sorted(perm)!=list(range(16)) or [perm[i] for i in perm]!=list(range(16)):
            raise RuntimeError('sample duplication at step '+str(step))
        if perm[:2]!=(0,1) or perm!=schedule.plan(step+8):raise RuntimeError('anchor or cadence')
        if sum(perm[j] in (3,7)for j in (8,9,12,13))!=1:raise RuntimeError('missing reference example')
    cases=json.loads((ROOT/'verified/decision.json').read_bytes())
    if cases['binary']!=schedule.GUARD['binary_sha256']or cases['source']!=schedule.GUARD['source_sha256']:
        raise RuntimeError('wrong policy build')
    expected=[0 if a or b or not c or not d else 1 if e else 2 if f else 0 for a,b,c,d,e,f in itertools.product([0,1],repeat=6)]
    if cases['rows']!=expected:raise RuntimeError('retry truth table')
    for step in (-1,0,True,'1',.5):
        try:schedule.plan(step)
        except ValueError:pass
        else:raise AssertionError('invalid step accepted')
    print(json.dumps(dict(steps=25000,period=8,files=len(files),before=schedule.exposure(False),after=schedule.exposure(True),wifi=64)))
def tensors():
    import torch
    torch.set_num_threads(1)
    ids=torch.arange(16*513).reshape(4,4,513)
    scale=ids.float()*.25
    for i in range(1,9):
        x,y=schedule.route(i,ids,scale)
        assert torch.equal(x.float()*.25,y)
        assert torch.equal(ids[0,:2],x[0,:2])
        a,b=schedule.route(i,x,y)
        assert torch.equal(ids,a)and torch.equal(scale,b)
    for a,b in [(ids[:3],scale),(ids,scale[1:]),(ids[...,:512],scale)]:
        try:schedule.route(2,a,b)
        except ValueError:pass
        else:raise AssertionError('bad tensor extent')
    print('8 PyTorch round trips and 3 bad dimensions passed')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions needed')
    ap=argparse.ArgumentParser()
    ap.add_argument('--peer',type=Path);ap.add_argument('--torch',action='store_true')
    args=ap.parse_args();verify(args.peer)
    if args.torch:tensors()
