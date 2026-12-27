#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Review preserved negative-build evidence without rebuilding or editing it."""
from pathlib import Path
import argparse, hashlib, json

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mutants',type=Path,required=True)
    ap.add_argument('--builds',type=Path,required=True)
    ap.add_argument('--receipt',type=Path,required=True)
    args=ap.parse_args()
    manifest=json.loads((args.mutants/'manifest.json').read_text())
    result={'schema':'rattle.softmax.launch.negative-review.v1','controls':[]}
    for m in manifest['mutants']:
        out=args.builds/m['name']
        raw=(out/'build_receipt.json').read_bytes(); receipt=json.loads(raw)
        steps={s['stage']:s for s in receipt['steps']}; theorem=steps.get('theorem',{})
        log=(out/'theorem.stderr').read_text()
        source_hash=hashlib.sha256((args.mutants/m['file']).read_bytes()).hexdigest()
        semantic_error=f"error: `{m['function']}` has goals that its tactic doesn't prove"
        checks={
            'source_matches':source_hash==m['sha256']==receipt['source_sha256'],
            'compiled_valid_source':all(steps.get(s,{}).get('returncode')==0 for s in ('bodies','object','imports','shared-image')),
            'theorem_failed':receipt.get('failed_stage')=='theorem' and theorem.get('returncode')==1,
            'not_timeout':not theorem.get('timed_out',False),
            'exact_contract_error':semantic_error in log and 'returns-clause-' in log,
            'no_theorem_emitted':not (out/'launch.theorem').exists(),
        }
        result['controls'].append({'name':m['name'],'checks':checks,'rejected':all(checks.values()),
            'witness':{k:m[k] for k in ('function','inputs','expected','mutated_value')},
            'source_sha256':source_hash,'build_receipt_sha256':hashlib.sha256(raw).hexdigest(),
            'theorem_stderr_sha256':hashlib.sha256((out/'theorem.stderr').read_bytes()).hexdigest(),
            'diagnostic':semantic_error})
    result['total']=len(result['controls']);result['rejected']=sum(c['rejected'] for c in result['controls'])
    result['status']='passed' if result['rejected']==result['total'] else 'failed'
    with args.receipt.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps({k:result[k] for k in ('status','total','rejected')}))
    return result['status']!='passed'

if __name__=='__main__':raise SystemExit(main())
