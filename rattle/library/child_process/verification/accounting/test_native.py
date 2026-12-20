#!/usr/bin/env python3
"""Execute the actual ledger CLI against an independent finite-set oracle."""
import argparse
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import subprocess
import time

LIMIT = 2**64


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ordered(rows):
    return all(0 <= lo <= hi < LIMIT for lo,hi in rows) and all(a[0] <= b[0] for a,b in zip(rows,rows[1:]))


def finite_oracle(rows):
    if not ordered(rows):
        return None
    points=set()
    for lo,hi in rows:
        if hi-lo>100:
            raise ValueError('Finite-set oracle must not enumerate a large interval')
        points.update(range(lo,hi))
    return len(points)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('ledger','proof-receipt','native-receipt','consumer','out'):
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    for n in vars(a):
        if n!='out':setattr(a,n,getattr(a,n).resolve(strict=True))
    a.out.mkdir(parents=True,exist_ok=False)
    proof=json.loads(a.proof_receipt.read_text())
    native=json.loads(a.native_receipt.read_text())
    if proof['status']!='passed' or native['status']!='passed':
        raise RuntimeError('Accepted source proof and native build receipts required')
    binary_hash=sha(a.ledger)
    if binary_hash!=native['executable_sha256'] or sha(a.proof_receipt)!=native['proof_receipt_sha256']:
        raise RuntimeError('Proof/native binary bindings differ')
    required={'discard_accumulator','ignore_descending'}
    rejected={s['name'] for s in proof['steps'] if s['accepted'] and s['expected_rejection'] and s['returncode']==1}
    if not required<=rejected:raise RuntimeError('Required loop proof negatives did not reject')
    files=[Path(__file__).resolve(),a.ledger,a.proof_receipt,a.native_receipt,a.consumer]
    before={str(f):sha(f) for f in files}
    cases=[]

    def query(rows,expected,category):
        if sha(a.ledger)!=binary_hash:raise RuntimeError('Ledger binary changed')
        args=[str(a.ledger),'union',*[str(n) for pair in rows for n in pair]]
        r=subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=5)
        if sha(a.ledger)!=binary_hash:raise RuntimeError('Ledger binary changed')
        if expected is None:
            ok=r.returncode==2 and not r.stdout
        else:
            ok=r.returncode==0 and r.stdout==(str(expected)+'\n').encode() and not r.stderr
        cases.append({'category':category,'rows':[list(x) for x in rows],'expected':expected,
                      'returncode':r.returncode,'stdout':r.stdout.decode(),'passed':ok})
        if not ok:raise RuntimeError('Native CLI differs from oracle: '+str(cases[-1]))

    started=time.monotonic()
    receipt={'status':'running','scope':'native_cli_tests_against_independent_set_oracle_not_native_proof',
             'native_verdict':False,'inputs':before,'proof_negatives_rejected':sorted(required)}
    try:
        intervals=list(itertools.combinations_with_replacement(range(4),2))
        for n in range(4):
            for rows in itertools.product(intervals,repeat=n):
                query(rows,finite_oracle(rows),'finite_set_exhaustive')
        for lo in range(4):
            for hi in range(lo):query(((lo,hi),),None,'reversed_interval')
        end=LIMIT-1
        for rows in [(),((end,end),),((end-4,end),(end-3,end-1)),
                     ((end-4,end-2),(end-2,end)),((end-1,end),(end-1,end)),
                     ((end,end),(end-1,end-1)),((end,0),),((2,2),(1,1))]:
            query(rows,finite_oracle(rows),'boundary_and_descending_equal_count')
        for rows,expected in [(((0,end),),end),(((0,end),(1,2),(end,end)),end),
                              (((1,end),(2,end-1)),end-1)]:
            query(rows,expected,'closed_form_maximum_boundary')
        # The Python consumer is the existing ledger adapter. Its real call
        # checks are retained, including malformed input and old scalar gates.
        spec=importlib.util.spec_from_file_location('existing_ledger_consumer',a.consumer)
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        old_controls=mod.Ledger(a.ledger).selftest()
        # Oracle sensitivity is distinct from the real compiler-rejected
        # source mutations above; neither is represented as a native theorem.
        overlap=((0,3),(1,2))
        if sum(hi-lo for lo,hi in overlap)==finite_oracle(overlap):
            raise RuntimeError('Finite-set oracle failed double-count sensitivity')
        descending=((2,2),(1,1))
        if finite_oracle(descending) is not None or finite_oracle(tuple(sorted(descending)))!=0:
            raise RuntimeError('Ordering rejection control is ineffective')
        after={str(f):sha(f) for f in files}
        if before!=after:raise RuntimeError('Bound test input changed')
        receipt.update(status='passed',seconds=time.monotonic()-started,
                       native_union_cases=len(cases),finite_set_cases=sum(c['category']=='finite_set_exhaustive' for c in cases),
                       native_accepted=sum(c['expected'] is not None for c in cases),
                       native_rejected=sum(c['expected'] is None for c in cases),
                       old_consumer_controls=old_controls,oracle_sensitivity_controls=2,
                       inputs_unchanged_before_after=True)
    except BaseException as exc:
        receipt.update(status='failed',error=type(exc).__name__+': '+str(exc))
        raise
    finally:
        raw=(json.dumps(cases,indent=2)+'\n').encode();(a.out/'cases.json').write_bytes(raw)
        receipt['case_log_sha256']=hashlib.sha256(raw).hexdigest()
        (a.out/'receipt.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
        print(json.dumps({k:receipt[k] for k in ('status','native_union_cases','native_accepted','native_rejected') if k in receipt}))


if __name__=='__main__':
    main()
