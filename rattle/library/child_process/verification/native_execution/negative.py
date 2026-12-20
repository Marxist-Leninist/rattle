#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Reproduce or audit the deliberately wrong CET-premise proof refusal.

This verifies checker rejection of the unchanged proof term, not the negation of
its proposition. The recorded diagnostic includes a normalization-step limit.
"""
import argparse, hashlib, json, subprocess, sys
from pathlib import Path
SOURCE_SHA='4808b4c05c0427f4c69b47205869b4ceba54705e46cda2eaa1fe7bce5217f989'
MUTANT_SHA='3ffcf9fe33a6560748074554efbc79ff1a52ebcb229a4351fd9d1c5ffcaf8d94'
RUNNER_SHA='a281e6b319e21710bfea987bd42550ec9c880eb3de0573e607ae53c6b9792ea9'
PRIOR_SHA='f0f99720a18e5d9ddfe011057951f98878e8ed425f28b4b7cc2ea7fbe7cc0001'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(b,m):
    if not b:raise RuntimeError(m)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True,help='Fresh checker run directory, or recorded run with --audit-existing')
    p.add_argument('--audit-existing',action='store_true')
    p.add_argument('--receipt',type=Path,required=True,help='New negative-control summary path')
    p.add_argument('--model-receipt',type=Path,required=True)
    a=p.parse_args()
    PRIOR=a.model_receipt
    require(not a.receipt.exists(),'Summary already exists')
    require(sha(a.source)==SOURCE_SHA,'Reviewed positive proposition differs')
    runner=Path(__file__).with_name('check.py')
    require(sha(runner)==RUNNER_SHA,'Reviewed runner differs')
    old='pub movsxd_execution : (e : Env) (r : Regs) (dst src : Gpr)\n    → Regs-awaitsEndbranch e.start ≡ false'
    new=old.replace('≡ false','≡ true')
    text=a.source.read_text();require(text.count(old)==1,'Mutation site differs')
    mutant=text.replace(old,new)
    require(hashlib.sha256(mutant.encode()).hexdigest()==MUTANT_SHA,'Mutation differs')
    if not a.audit_existing:
        inputs=a.output.with_name(a.output.name+'-input')
        inputs.mkdir(mode=0o700,parents=True,exist_ok=False)
        (inputs/'Lib.antt').write_text(mutant)
        rc=subprocess.call([sys.executable,str(runner),'--model-receipt',str(PRIOR),
            '--model-receipt-sha256',PRIOR_SHA,'--lemma-dir',str(inputs),'--output',str(a.output)])
        require(rc==1,'Expected the checker runner to refuse the mutated proof')
    raw=a.output/'receipt.json';log=a.output/'check.log';snap=a.output/'lemma/Lib.antt'
    d=json.loads(raw.read_text())
    require(d['status']=='failed' and d['returncode']==1 and d['input_observations_unchanged'],
            'Expected an ordinary checker refusal with unchanged inputs')
    require(d['runner_sha256']==RUNNER_SHA and d['model_receipt_sha256']==PRIOR_SHA,'Different run inputs')
    require(d['lemma_files']=={'Lib.antt':MUTANT_SHA} and sha(snap)==MUTANT_SHA,'Mutant source differs')
    require(sha(log)==d['check_log_sha256'],'Diagnostic differs')
    diagnostic=log.read_text()
    require(all(s in diagnostic for s in ['error: in `WaitExecution`','when true','Instruction.dispatch',
                                          'Regs-cetControl','found 1 error']),'Unexpected failure location')
    require(sha(a.source)==SOURCE_SHA and sha(runner)==RUNNER_SHA,'Control input changed')
    result={'status':'expected_checker_refusal_observed','mutation':'pending CET ENDBR premise false -> true',
        'positive_source_sha256':SOURCE_SHA,'mutant_source_sha256':MUTANT_SHA,
        'raw_receipt_sha256':sha(raw),'diagnostic_sha256':sha(log),'checker_returncode':1,
        'input_observations_unchanged':True,'negated_proposition_proved':False,
        'counterexample_checked':False,'diagnostic_has_normalization_limit':'200000 steps' in diagnostic,
        'interpretation':'The genuine checker refused the mutated proof term at CET admission; this is not a proof of the negated lemma.'}
    a.receipt.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
