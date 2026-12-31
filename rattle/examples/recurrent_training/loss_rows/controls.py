#!/usr/bin/env python3
# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Rebuild the loss row contracts, confirm its outputs and reject a type-correct mutant per function."""
import hashlib,json,os,shutil,subprocess,sys,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
MUTATIONS=[
    ('column','if valid { target } else { 0 }','if valid { target } else { 1 }'),
    ('amount','if valid { 1 } else { 0 }','if valid { 0 } else { 0 }'),
    ('subtract','if at == col','if at != col'),
    ('index','row * 128815 + col\n}', 'row * 128814 + col\n}'),
    ('separate','index(first,a) < index(second,b)','index(first,a) < index(first,b)'),
    ('gate_slot','pass - 1','pass - 0'),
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
    binary=ROOT/'target/prove/bin/loss_rows'
    rc,log=run(ROOT,'prove','--no-cache')
    (out/'proof.log').write_text(log)
    check(rc==0 and 'Proved '+chr(96)+'loss_rows'+chr(96)in log,log[-700:])
    original=src.read_text('utf8')
    table=subprocess.check_output([binary],text=True).splitlines()
    check(table==['0 128814 0 1','65953279 true 0 2'],'execution mismatch')
    rec=dict(compiler=run(ROOT,'--version')[1].strip(),contracts=6,source_sha256=digest(src),proof_sha256=digest(ROOT/'proofs/Lib.antt'),
             binary_sha256=digest(binary),table=table,negative=[],unconfined=['main (output only)'])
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
