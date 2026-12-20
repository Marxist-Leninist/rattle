#!/usr/bin/env python3
"""Reproduce, or assess, the false no-panic contract control for both pointers."""
import argparse
import difflib
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

import stage_source

ROOT = Path(__file__).resolve().parent
TARGETS = ['ptr-addresses-impl-const-T-2-align_offset', 'ptr-addresses-impl-mut-T-align_offset']


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def assess(receipt_path):
    receipt_path = receipt_path.resolve(strict=True)
    raw_bytes = receipt_path.read_bytes()
    receipt = json.loads(raw_bytes)
    rows = receipt.get('steps', [])
    if receipt.get('status') != 'failed' or [s['name'] for s in rows] != ['core_interface', 'core_contracts', 'alignment_theorem']:
        raise RuntimeError('Expected fresh preparation followed by a rejected theorem')
    for row in rows[:2]:
        if (row.get('accepted') is not True or row.get('status') != 'passed'
                or row.get('returncode') != 0 or row.get('timed_out') is not False
                or row['measurements']['compiler_returncode'] != 0
                or row['measurements']['supervision']['status'] != 'completed'):
            raise RuntimeError('Fresh preparation did not pass')
    row = rows[-1]
    if (row.get('accepted') is not False or row.get('status') != 'failed'
            or row.get('returncode') != 1 or row.get('timed_out') is not False
            or row['measurements']['compiler_returncode'] != 1
            or row['measurements']['supervision']['status'] != 'completed'):
        raise RuntimeError('The theorem did not fail normally')
    if receipt.get('selected_functions') != TARGETS or receipt.get('preparation_reuse') is not None:
        raise RuntimeError('Wrong functions or reused negative contracts')
    clean = receipt.get('fresh_preparation_clean_prefix', {})
    if clean.get('generated_contracts_cache_reused') is not False:
        raise RuntimeError('Missing fresh cache-free artifact-prefix record')
    logs = {}
    for step in rows:
        log_path = receipt_path.parent / step['log']
        logs[step['name']] = log_path.read_bytes()
        if hashlib.sha256(logs[step['name']]).hexdigest() != step['log_sha256']:
            raise RuntimeError('Captured log changed')
        if json.loads((receipt_path.parent / (step['name'] + '.command.json')).read_text()) != step['command']:
            raise RuntimeError('Captured command changed')
        if json.loads((receipt_path.parent / (step['name'] + '.metrics.json')).read_text()) != step['measurements']:
            raise RuntimeError('Captured final measurements changed')
    diagnostic = logs['alignment_theorem'].decode()
    if (re.findall(r'^error: `([^`]+)`', diagnostic, re.M) != TARGETS
            or diagnostic.count('goal abort-allowed,') != 2
            or diagnostic.count('(⟦⊤⟧) → (⟦⊥⟧)') != 2
            or not diagnostic.rstrip().endswith('found 2 errors')):
        raise RuntimeError('Failure was not exactly the two intended false abort allowances')
    if receipt_path.read_bytes() != raw_bytes:
        raise RuntimeError('Raw receipt changed during assessment')
    return {'status': 'semantic_negative_passed_by_expected_rejection',
            'raw_receipt_sha256': hashlib.sha256(raw_bytes).hexdigest(),
            'theorem_log_sha256': row['log_sha256'], 'selected_functions': TARGETS,
            'fresh_interface_and_contracts_passed': True, 'resource_stop': False,
            'exact_rejected_goal_count': 2, 'rejected_goal': 'abort-allowed: top implies bottom',
            'scope': 'One false no-panic contract variant, rejected for both actual pointer methods',
            'assessment_trust': 'trusted recorded execution receipts and before/after observations',
            'assessment_script_sha256': sha(Path(__file__)), 'full_core_proved': False}


def run(args):
    work = args.work_dir.resolve()
    if work.exists():
        raise RuntimeError('Use a new work directory')
    work.mkdir(parents=True)
    package = work / 'package'
    package.mkdir()
    for name in ('verify.py', 'proof-map.json', 'changed-files.json', 'core-gcd.patch',
                 'core-alignment.patch', 'candidate.json', 'stage-receipt.json'):
        shutil.copy2(ROOT / name, package / name)
    shutil.copytree(ROOT / 'entries', package / 'entries')
    source = work / 'source'
    stage_source.stage(args.input_bundle.resolve(strict=True) / 'source', source)
    relative = 'rattle/library/core/src/ptr/addresses.rt'
    path = source / relative
    positive = path.read_text()
    condition = 'panics_only_if { ¬ specs.unsigned.IsPowerOfTwo align }'
    if positive.count(condition) != 1:
        raise RuntimeError('Expected exact positive macro contract')
    path.write_text(positive.replace(condition, 'panics_only_if { ⊥ }'))
    original = (args.input_bundle.resolve(strict=True) / 'source' / relative).read_text()
    (package / 'core-alignment.patch').write_text(''.join(difflib.unified_diff(
        original.splitlines(True), path.read_text().splitlines(True), fromfile='a/' + relative, tofile='b/' + relative)))
    changes = json.loads((package / 'changed-files.json').read_text())
    matched = [entry for entry in changes if entry['logical_path'] == relative]
    if len(matched) != 1:
        raise RuntimeError('Wrong source manifest')
    matched[0]['after_sha256'] = sha(path)
    (package / 'changed-files.json').write_text(json.dumps(changes, indent=2) + '\n')
    candidate = {'status': 'semantic_negative_staged_not_run',
                 'change': 'Only the panic condition becomes false; executable body and requirements unchanged',
                 'negative_source_sha256': sha(path), 'expected_result': 'two abort-allowed proof failures'}
    (package / 'candidate.json').write_text(json.dumps(candidate, indent=2) + '\n')
    (package / 'stage-receipt.json').write_text(json.dumps({
        **candidate, 'factory_script_sha256': sha(Path(__file__)),
        'proof_map_sha256': sha(package / 'proof-map.json'),
        'changes_sha256': sha(package / 'changed-files.json'),
        'patch_sha256': sha(package / 'core-alignment.patch')}, indent=2) + '\n')
    command = [sys.executable, '-B', str(package / 'verify.py'),
               '--input-bundle', str(args.input_bundle.resolve(strict=True)),
               '--source-root', str(source), '--resource-helper', str(args.resource_helper.resolve(strict=True)),
               '--logic-receipt', str(args.logic_receipt.resolve(strict=True)),
               '--work-dir', str(work / 'run'), '--step-timeout', str(args.step_timeout)]
    (work / 'driver.command.json').write_text(json.dumps(command, indent=2) + '\n')
    with (work / 'driver.log').open('w') as log:
        completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    if completed.returncode != 1:
        raise RuntimeError('Expected normal verifier failure, observed ' + str(completed.returncode))
    return assess(work / 'run/receipt.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assess-only', type=Path)
    parser.add_argument('--input-bundle', type=Path)
    parser.add_argument('--resource-helper', type=Path)
    parser.add_argument('--logic-receipt', type=Path)
    parser.add_argument('--work-dir', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--step-timeout', type=int, default=480)
    args = parser.parse_args()
    if args.output.exists():
        raise RuntimeError('A new assessment output is required')
    if args.assess_only:
        result = assess(args.assess_only)
        result['execution_mode'] = 'assessment_of_existing_run; no proof launched'
    else:
        if any(getattr(args, key) is None for key in ('input_bundle', 'resource_helper', 'logic_receipt', 'work_dir')):
            parser.error('run mode requires input bundle, resource helper, logic receipt and work directory')
        result = run(args)
        result['execution_mode'] = 'fresh_negative_reproduction'
    args.output.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
