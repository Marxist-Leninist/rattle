#!/usr/bin/env python3
"""Stage the exact count-times-four control, run fresh verification, assess refusal."""
import argparse
import difflib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import assess_control

ROOT = Path(__file__).resolve().parent
OLD = 'count: blocks * new_per_block,'
NEW = 'count: blocks * new_per_block * 4,'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('positive-receipt', 'positive-source', 'input-bundle',
                 'resource-helper', 'logic-receipt', 'work-dir', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--step-timeout', type=int, default=480)
    args = parser.parse_args()
    require, sha = assess_control.require, assess_control.sha
    require(args.step_timeout > 0, 'Positive timeout required')
    require(not args.output.exists(), 'Use a new assessment output')
    positive_path = args.positive_receipt.resolve(strict=True)
    positive_source = args.positive_source.resolve(strict=True)
    positive, _ = assess_control.load_run(positive_path)
    require(positive['status'] == 'passed' and positive.get('proof_inputs_unchanged') is True,
            'A successful positive result is required')
    require(positive['selected_functions'] == [assess_control.TARGET]
            and [s['name'] for s in positive['steps'][-2:]] == ['aligned_run_theorem', 'aligned_run_typing']
            and all(assess_control.completed(s, 0) for s in positive['steps']),
            'The selected proof and typing did not complete')
    assess_control.source_binding(positive_source, positive)
    require(sha(ROOT / 'proof-map.json') == positive['proof_map_sha256'], 'Proof map differs')
    require(sha(ROOT / 'verify.py') in positive['input_fingerprints']['files'].values(),
            'Positive receipt does not bind this verifier')
    work = args.work_dir.resolve()
    require(not work.exists() and not work.is_relative_to(positive_source),
            'Use a new work directory outside the positive source')
    work.mkdir(parents=True)
    package, source = work / 'package', work / 'source'
    package.mkdir()
    for name in ('verify.py', 'proof-map.json', 'changed-files.json', 'core-gcd.patch',
                 'core-alignment.patch', 'aligned-run.patch', 'source-change.patch',
                 'candidate.json', 'stage-receipt.json'):
        shutil.copy2(ROOT / name, package / name)
    shutil.copytree(ROOT / 'entries', package / 'entries')
    shutil.copytree(positive_source, source, symlinks=False)
    assess_control.source_binding(source, positive)
    old_source = (source / assess_control.ACTIVE).read_text()
    require(old_source.count(OLD) == 1, 'Expected one original count calculation')
    negative = old_source.replace(OLD, NEW)
    for relative in (assess_control.ACTIVE, assess_control.CANONICAL):
        require((source / relative).read_text() == old_source, 'Source copies differ')
        (source / relative).write_text(negative)
    changed_hash = sha(source / assess_control.ACTIVE)
    changes = json.loads((package / 'changed-files.json').read_text())
    matched = [entry for entry in changes if entry['logical_path'] == assess_control.ACTIVE]
    require(len(matched) == 1, 'Unexpected source manifest')
    matched[0]['after_sha256'] = changed_hash
    (package / 'changed-files.json').write_text(json.dumps(changes, indent=2) + '\n')
    metadata = json.loads((package / 'stage-receipt.json').read_text())
    for alias in metadata['aliases']:
        require(alias['logical_path'] == assess_control.ACTIVE
                and alias['canonical_path'] == assess_control.CANONICAL, 'Unexpected source alias')
        alias['sha256'] = changed_hash
    for entry in metadata['changes']:
        if entry['logical_path'] == assess_control.ACTIVE:
            entry['after_sha256'] = changed_hash
    metadata['status'] = 'semantic_negative_staged_not_run'
    (package / 'stage-receipt.json').write_text(json.dumps(metadata, indent=2) + '\n')
    path = assess_control.CANONICAL
    patch = ('diff --git a/' + path + ' b/' + path + '\n' + ''.join(difflib.unified_diff(
        old_source.splitlines(True), negative.splitlines(True), fromfile='a/' + path, tofile='b/' + path)))
    (package / 'source-change.patch').write_text(patch)
    staged = {'status': 'semantic_negative_staged_not_run',
              'positive_receipt_sha256': sha(positive_path),
              'positive_source_sha256': sha(positive_source / assess_control.ACTIVE),
              'negative_source_sha256': changed_hash, 'exact_old': OLD, 'exact_new': NEW,
              'new_requires': [], 'guards_changed': False, 'helper_changed': False,
              'factory_script_sha256': sha(Path(__file__)),
              'proof_map_sha256': sha(package / 'proof-map.json'),
              'expected': 'Only actual aligned_run overflow_mul-result-3 is refused'}
    (package / 'candidate.json').write_text(json.dumps(staged, indent=2) + '\n')
    (work / 'mutation.json').write_text(json.dumps(staged, indent=2) + '\n')
    command = [sys.executable, '-B', str(package / 'verify.py'),
               '--input-bundle', str(args.input_bundle.resolve(strict=True)),
               '--source-root', str(source), '--resource-helper', str(args.resource_helper.resolve(strict=True)),
               '--logic-receipt', str(args.logic_receipt.resolve(strict=True)),
               '--work-dir', str(work / 'run'), '--step-timeout', str(args.step_timeout)]
    (work / 'driver.command.json').write_text(json.dumps(command, indent=2) + '\n')
    with (work / 'driver.log').open('w') as log:
        completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    require(completed.returncode == 1, 'Expected a normal verifier refusal, found ' + str(completed.returncode))
    result = assess_control.assess(positive_path, work / 'run/receipt.json', positive_source, source)
    result['execution_mode'] = 'fresh_negative_reproduction'
    result['factory_script_sha256'] = sha(Path(__file__))
    args.output.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
