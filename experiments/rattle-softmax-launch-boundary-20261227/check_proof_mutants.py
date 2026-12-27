#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run negative proof controls; compiler/timeout failures never count as proof rejection."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mutants', type=Path, required=True)
    ap.add_argument('--output-dir', type=Path, required=True)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((args.mutants / 'manifest.json').read_text())
    result = {'schema':'rattle.softmax.launch.proof-mutants.v1','controls':[], 'status':'running'}
    for m in manifest['mutants']:
        out = args.output_dir / m['name']
        cmd = [sys.executable, str(Path(__file__).with_name('build_launch_guard.py')),
               '--source', str(args.mutants / m['file']), '--output-dir', str(out), '--stage-timeout', '240']
        run = subprocess.run(cmd, capture_output=True, text=True)
        receipt = json.loads((out / 'build_receipt.json').read_text())
        steps = {s['stage']:s for s in receipt['steps']}
        theorem = steps.get('theorem', {})
        error = theorem.get('stderr_tail','')
        # A real counterexample/failed proof is distinguished from syntax, timeout,
        # signal/resource failure or a missing input. Preserve full compiler logs.
        rejection = (all(steps.get(k,{}).get('returncode') == 0 for k in ['bodies','object','imports','shared-image'])
                     and receipt.get('failed_stage') == 'theorem'
                     and theorem.get('returncode') == 1 and not theorem.get('timed_out')
                     and ('could not prove' in error.lower() or 'failed to prove' in error.lower()
                          or 'proof failed' in error.lower() or 'cannot prove' in error.lower()
                          or 'unsolved' in error.lower() or "has goals that its tactic doesn't prove" in error.lower())
                     and not (out/'launch.theorem').exists())
        result['controls'].append({'name':m['name'],'source_sha256':m['sha256'],
                                   'witness':{'function':m['function'],'inputs':m['inputs'],'expected':m['expected'],'mutated_value':m['mutated_value']},
                                   'build_exit':run.returncode,'semantic_proof_rejection':rejection,
                                   'failed_stage':receipt.get('failed_stage'),'theorem_returncode':theorem.get('returncode'),
                                   'stderr_tail':error,'build_receipt_sha256':hashlib.sha256((out/'build_receipt.json').read_bytes()).hexdigest()})
        (args.output_dir/'proof_mutants_receipt.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps({'name':m['name'],'semantic_proof_rejection':rejection,'failed_stage':receipt.get('failed_stage')}),flush=True)
    result['rejected'] = sum(c['semantic_proof_rejection'] for c in result['controls'])
    result['total'] = len(result['controls'])
    result['status'] = 'passed' if result['rejected'] == result['total'] else 'failed'
    (args.output_dir/'proof_mutants_receipt.json').write_text(json.dumps(result,indent=2)+'\n')
    return 0 if result['status']=='passed' else 1


if __name__=='__main__':
    raise SystemExit(main())
