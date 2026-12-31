#!/usr/bin/env python3
# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Build the Rattle executable, compare its output and verify semantic rejection of mutations in isolated copies."""
import argparse,hashlib,json,os,shutil,subprocess as sp,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
EXPECTED=['odd 1 1 2 4','even 1 2 2 6','first_grad 0 0 2 4','positions 8191 8192',
          'penalty 0 0 1','gate 60000 650000','age true false false false',
          'warming false false true false','wifi true false false false','profiles 0 2 1 1']
CASES=[
 ('depth','if even { return 6; }','if even { return 5; }'),
 ('first_grad','else { k - 2 }','else { k - 1 }'),
 ('token_at','* 512 + column','* 511 + column'),
 ('progress','as u64 * 8192','as u64 * 8191'),
 ('penalty','as u64 + 30000','as u64 + 30001'),
 ('gate','return 650000;','return 650001;'),
 ('fresh','step - bridge > 64','step - bridge > 65'),
 ('warming','if ready { false }','if ready { true }'),
 ('retry','if activating { return false; }','if activating { return true; }'),
 ('select','if !allowed { return 0; }','if !allowed { return 2; }')]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(path,*args):
    r=sp.run(args,cwd=path,stdout=sp.PIPE,stderr=sp.STDOUT,encoding='utf8',errors='replace',timeout=360)
    return r.returncode,r.stdout
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--cargo-rattle',default='cargo-rattle')
    args=ap.parse_args()
    if not __debug__:raise ValueError('run with assertions enabled')
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    def tool(p,*argv):return run(p,args.cargo_rattle,*argv)
    rc,t=tool(ROOT,'prove','--no-cache')
    (out/'proof.log').write_text(t,encoding='utf8')
    assert rc==0 and ('Proved '+chr(96)+'train_guard'+chr(96))in t,t[-1000:]
    binary=ROOT/'target/prove/bin/train_guard'
    rc,t=run(ROOT,str(binary));assert rc==0 and t.splitlines()==EXPECTED,t
    # Test the console separately. Its parser is outside the arithmetic proof.
    import itertools
    checks=0
    for a,b,fail,elapsed,w,alt in itertools.product((0,1),(0,1),(2,3),(44,45),(0,1),(0,1)):
        rc,z=run(ROOT,str(binary),'wifi',*map(str,(a,b,fail,elapsed,w,alt)))
        ready=not (a or b) and fail>=3 and elapsed>=45
        expected=1 if ready and w else 2 if ready and alt else 0
        assert rc==0 and z.strip()==str(expected)
        checks+=1
    for b,j,step in [(0,0,1),(9,10,74),(9,10,75),(5,190,191),(6,165,166),(0,120,119),(4294967294,4294967295,4294967295)]:
        rc,z=run(ROOT,str(binary),'fresh',*map(str,(b,j,step)))
        assert rc==0 and z.strip()==str(b<j<=step and step-j<=64 and step-b<=160).lower()
        checks+=1
    for words in [('fresh','-1','2','3'),('wifi','0','2','3','45','1','1'),('wifi','0','1','2')]:
        rc,z=run(ROOT,str(binary),*words)
        assert not z.strip()
        checks+=1
    path=ROOT/'src/main.rt'
    base=path.read_text(encoding='utf8')
    rec={'source_sha256':sha(path),'proof_sha256':sha(ROOT/'proofs/Lib.antt'),'binary_sha256':sha(binary),
         'stdout':t.splitlines(),'negative':[],'compiler':tool(ROOT,'--version')[1].strip()}
    for goal,a,b in CASES:
        assert base.count(a)==1
        with tempfile.TemporaryDirectory(prefix='guard-control-',dir=out)as d:
            target=Path(d)
            for subdir in ('src','proofs'):shutil.copytree(ROOT/subdir,target/subdir)
            shutil.copyfile(ROOT/'Rattle.json',target/'Rattle.json')
            (target/'src/main.rt').write_text(base.replace(a,b),encoding='utf8')
            code,ok=tool(target,'check');assert code==0,ok[-1200:]
            code,log=tool(target,'prove')
            (out/(goal+'.log')).write_text(log,encoding='utf8')
            assert code!=0 and goal in log and 'goal' in log and ('proof' in log or 'prove' in log),log[-1200:]
            assert 'Parse:' not in log and 'ResourceLimit' not in log and 'timed out' not in log
            rec['negative'].append({'function':goal,'status':code})
            print(goal,'rejected',flush=True)
    rc,msg=tool(ROOT,'status')
    (out/'status.log').write_text(msg,encoding='utf8')
    assert rc==0 and '10 proved, 0 proved up to assumptions, 0 unproved' in msg
    assert sha(path)==rec['source_sha256'] and sha(binary)==rec['binary_sha256']
    rec.update(contracts=10,console_cases=checks,unconfined=['main (console and parsing)'])
    (out/'receipt.json').write_text(json.dumps(rec,indent=2),encoding='utf8')
    print('verified',json.dumps(rec),flush=True)
if __name__=='__main__':main()
