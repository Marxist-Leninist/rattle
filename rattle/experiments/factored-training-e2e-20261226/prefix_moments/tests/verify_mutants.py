#!/usr/bin/env python3
"""Reject erroneous executable bodies against the unchanged exported contract."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--collect-existing',action='store_true',help='Validate and summarize retained checker logs without rerunning proofs')
    args=ap.parse_args()
    original=(ROOT/'src/lib.rt').read_text()
    pinned={str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'src/lib.rt',ROOT/'specs/Prefix.antt',
        ROOT/'proofs/Lib.antt',ROOT/'proofs/Invariants.antt',ROOT/'build/prefix_moments.contracts']}
    mutants={
        'wrong_sum':('sum += x;','sum += x + 1;'),
        'wrong_square':('squares += x * x;','squares += x;'),
        'accept_513':('if x > 512 { return 0; }','if x > 513 { return 0; }'),
        'clobber_rejected_output':('if n > 64 { return 0; }','if n > 64 { out[0] = 0; return 0; }'),
    }
    rows=[]
    for name,(old,new) in mutants.items():
        assert original.count(old)==1,name
        folder=ROOT/'build/mutants'/name
        if not args.collect_existing:folder.mkdir(parents=True,exist_ok=False)
        source=folder/'mutant.rt'
        expected_source=original.replace(old,new,1)
        if args.collect_existing:assert source.read_text()==expected_source
        else:source.write_text(expected_source)
        command=[sys.executable,str(ROOT/'build_checked.py'),'--theorem-only','--source',str(source),
                 '--build-dir',str(folder/'check')]
        if args.collect_existing:
            prior=json.loads((folder/'check/build_receipt.json').read_text())
            assert prior['source_sha256']==sha(source)
            assert prior['spec_sha256']==pinned['specs/Prefix.antt']
            assert prior['proof_sha256']=={p.name:sha(p) for p in (ROOT/'proofs').glob('*.antt')}
            assert len(prior['steps'])==1 and prior['steps'][0]['stage']=='theorem'
            rc=prior['steps'][0]['returncode']
        else:
            proc=subprocess.run(command,capture_output=True,text=True,timeout=600)
            (folder/'stdout.log').write_text(proc.stdout)
            (folder/'stderr.log').write_text(proc.stderr)
            rc=proc.returncode
        diagnostic=(folder/'check/theorem.stderr').read_text()+(folder/'check/theorem.stdout').read_text()
        goals=re.findall(r'^\s*goal ([^\s,:]+)',diagnostic,re.MULTILINE)
        wanted='clause-rejects' if name=='clobber_rejected_output' else 'loop-i-preserved'
        rejected=rc==1 and any(wanted in g for g in goals)
        assert "has goals that its tactic doesn't prove" in diagnostic,(name,diagnostic[-2000:])
        assert rejected,(name,rc,goals,diagnostic[-2000:])
        assert not (folder/'check/prefix.theorem').exists()
        for rel,h in pinned.items():assert sha(ROOT/rel)==h
        row={'mutant':name,'rejected':rejected,'returncode':rc,'source_sha256':sha(source),
             'unproved_goals':goals,'diagnostic_sha256':hashlib.sha256(diagnostic.encode()).hexdigest()}
        rows.append(row)
        print(json.dumps(row),flush=True)
    receipt={'all_rejected':True,'source_specs_proofs_exported_contracts_unchanged':True,
             'summarized_retained_checker_runs':args.collect_existing,
             'pinned_original_files':pinned,'mutants':rows}
    (ROOT/'build/mutant_verification.json').write_text(json.dumps(receipt,indent=2)+'\n')

if __name__=='__main__':main()
