#!/usr/bin/env python3
# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Rebuild the rank permutation, confirm its outputs and reject a type-correct mutant per function."""
import hashlib,json,os,shutil,subprocess,sys,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
MUTATIONS=[
    ('rotate','next - 8','next - 7'),
    ('original','place + 8 - offset','place + 7 - offset'),
    ('restore','original(p,offset)','original(p,0)'),
    ('delay','return 4 - rank;','return 5 - rank;'),
    ('reach','rotate(rank,ticks)','rotate(rank,0)'),
    ('alternate','rotate(rank,4)','rotate(rank,3)'),
]
def check(flag,msg):
    if not flag:raise ValueError(msg)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(where,*args):
    p=subprocess.run(['cargo-rattle',*args],cwd=where,capture_output=True,text=True,timeout=220)
    return p.returncode,p.stdout+p.stderr
def main(where):
    out=Path(where).resolve()
    out.mkdir(mode=0o700,exist_ok=True,parents=True)
    src=ROOT/'src/main.rt'
    binary=ROOT/'target/prove/bin/row_cycle'
    rc,log=run(ROOT,'prove','--no-cache')
    (out/'proof.log').write_text(log)
    check(rc==0 and 'Proved '+chr(96)+'row_cycle'+chr(96)in log,log[-700:])
    original=src.read_text('utf8')
    table=[list(map(int,line.split()))for line in subprocess.check_output([binary],text=True).splitlines()]
    check(table[-1]==[7,3,0,0] and table[:-1]==[[(i-j)%8 for i in range(8)] for j in range(8)],'execution mismatch')
    rec=dict(compiler=run(ROOT,'--version')[1].strip(),contracts=6,source_sha256=digest(src),proof_sha256=digest(ROOT/'proofs/Lib.antt'),
             binary_sha256=digest(binary),table=table[:-1],negative=[],unconfined=['main (output only)'])
    for name,old,new in MUTATIONS:
        check(original.count(old)==1,'bad test fixture')
        with tempfile.TemporaryDirectory(dir=out)as d:
            test=Path(d)
            for child in ('proofs','src'):shutil.copytree(ROOT/child,test/child)
            shutil.copyfile(ROOT/'Rattle.json',test/'Rattle.json')
            (test/'src/main.rt').write_text(original.replace(old,new,1))
            status,log=run(test,'check')
            check(status==0,log[-500:])
            status,log=run(test,'prove','--no-cache')
            (out/(name+'.log')).write_text(log)
            check(status!=0 and 'goal'in log and name in log and not any(k in log for k in ['ResourceLimit','Parse:','out of memory']),log[-660:])
            rec['negative'].append(dict(function=name,status=status))
            print(name,'rejected',flush=True)
    rc,log=run(ROOT,'status')
    (out/'status.log').write_text(log)
    check(rc==0 and '6 proved, 0 proved up to assumptions, 0 unproved'in log,log[-550:])
    check(digest(src)==rec['source_sha256']and digest(binary)==rec['binary_sha256'],'source changed during tests')
    (out/'receipt.json').write_text(json.dumps(rec,indent=2)+'\n')
    print('Proved six contracts and rejected six altered programs.')
if __name__=='__main__':main(sys.argv[1])
