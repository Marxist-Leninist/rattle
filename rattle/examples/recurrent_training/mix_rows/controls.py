#!/usr/bin/env python3
# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Check the proved routing program and test each contract against a changed implementation."""
from pathlib import Path
import hashlib,json,subprocess as sp,tempfile,os,sys,shutil
ROOT=Path(__file__).resolve().parent
CASES=[
 ('source','if phase == 0 { return 7; }','if phase == 0 { return 6; }'),
 ('target','if phase == 0 { return 13; }','if phase == 0 { return 15; }'),
 ('exchange','if i == a { return b; }','if i == a { return a; }'),
 ('restore','    exchange(j, a, b)','    exchange(j, a, a)'),
 ('collision','exchange(i,a,b) == exchange(j,a,b)','exchange(i,a,b) == exchange(j,a,a)')]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(d,*args):
    q=sp.run(args,cwd=d,stdout=sp.PIPE,stderr=sp.STDOUT,text=True,timeout=410)
    return q.returncode,q.stdout
def main():
    assert __debug__
    out=Path(sys.argv[1]).resolve()
    out.mkdir(exist_ok=True,parents=True)
    rc,s=run(ROOT,'cargo-rattle','prove','--no-cache')
    (out/'proof.log').write_text(s)
    assert not rc and 'Proved '+chr(96)+'mix_rows'+chr(96) in s,s[-600:]
    program=ROOT/'target/prove/bin/mix_rows'
    data=sp.check_output([program],text=True).splitlines()
    assert data==['7 13','3 12','7 9','3 8','3 false'],data
    table=[list(map(int,x.split())) for x in data[:4]]
    src=ROOT/'src/main.rt'
    rec=dict(compiler=run(ROOT,'cargo-rattle','--version')[1].strip(),
        source_sha256=sha(src),proof_sha256=sha(ROOT/'proofs/Lib.antt'),binary_sha256=sha(program),table=table,negative=[])
    original=src.read_text()
    for name,old,new in CASES:
        assert original.count(old)==1
        with tempfile.TemporaryDirectory(dir=out)as d:
            path=Path(d)
            for part in ['proofs','src']:shutil.copytree(ROOT/part,path/part)
            shutil.copyfile(ROOT/'Rattle.json',path/'Rattle.json')
            (path/'src/main.rt').write_text(original.replace(old,new))
            rc,s=run(path,'cargo-rattle','check')
            assert rc==0,s[-650:]
            rc,s=run(path,'cargo-rattle','prove')
            (out/(name+'.log')).write_text(s)
            assert rc!=0 and 'goal' in s and name in s and 'ResourceLimit'not in s and 'Parse:'not in s,s[-600:]
            rec['negative'].append(dict(function=name,status=rc))
            print(name,'rejected',flush=True)
    rc,s=run(ROOT,'cargo-rattle','status')
    (out/'status.log').write_text(s)
    assert rc==0 and '5 proved, 0 proved up to assumptions, 0 unproved' in s
    assert sha(src)==rec['source_sha256'] and sha(program)==rec['binary_sha256']
    rec.update(contracts=5,unconfined=['main (output only)'])
    (out/'receipt.json').write_text(json.dumps(rec,indent=2))
    print('proved five contracts, rejected five mutations')
if __name__=='__main__':main()
