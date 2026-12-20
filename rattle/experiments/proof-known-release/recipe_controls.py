#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Small recipe controls and a streaming producer audit; no compiler/proof runs."""
import argparse
import ast
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile
sys.dont_write_bytecode = True
import reuse

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    a = parser.parse_args()
    package = Path(__file__).resolve().parent
    reuse.require(not a.output.exists(), 'Fresh control evidence directory required')
    a.output.mkdir(parents=True)
    receipt = {'status': 'running', 'scope': 'Recipe controls and streaming byte audit only; no compiler, proof or supervisor rerun',
               'scripts': {x.name: reuse.sha(x) for x in package.iterdir() if x.is_file()}, 'controls': []}
    def save():
        (a.output / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    save()
    try:
        for name in ('reuse.py', 'build_receipt.py', 'measure_workloads.py', 'measure.py', 'recipe_controls.py'):
            ast.parse((package / name).read_text())
        subprocess.run(['bash', '-n', str(package / 'build-candidate.sh')], check=True)
        receipt['controls'].append({'name': 'syntax', 'passed': True})
        audited = reuse.audit_archive(a.archive)
        reuse.dump_new(a.output / 'producer-audit.json', audited)
        receipt['controls'].append({'name': 'actual_producer_archive_and_twelve_payloads', 'passed': True,
                                    'receipt_sha256': reuse.sha(a.output / 'producer-audit.json')})
        reference = a.output / 'reference-evidence'
        reference.mkdir()
        wanted = {'producer-build-receipt.json', 'reference-workload-receipt.json',
                  'reference-source-manifest.json', 'reference-source-stamp.rt'}
        with zipfile.ZipFile(a.archive) as archive:
            for member, name in reuse.MEMBERS.items():
                if name in wanted:
                    with (reference / name).open('xb') as stream:
                        stream.write(archive.read(member))
        historical = reuse.historical_reference(reference)
        reuse.dump_new(a.output / 'historical-reference.json', historical)
        receipt['controls'].append({'name': 'actual_historical_failed_reference_bound', 'passed': True})
        changed = reference / 'reference-workload-receipt.json'
        with changed.open('ab') as stream:
            stream.write(b'\n')
        try:
            reuse.historical_reference(reference)
        except RuntimeError as error:
            reuse.require(str(error) == 'Historical reference evidence changed', 'Reference mutation rejected at unexpected gate')
        else:
            raise RuntimeError('Changed historical receipt accepted')
        receipt['controls'].append({'name': 'reject_changed_historical_receipt', 'passed': True})
        # The actual optimized-Python environment must fail before any CLI input or reuse.
        env = dict(os.environ, PYTHONOPTIMIZE='1')
        for name in ('reuse.py', 'build_receipt.py', 'measure_workloads.py'):
            result = subprocess.run([sys.executable, '-B', str(package / name), '--help'], env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            (a.output / (name + '.optimized.log')).write_text(result.stdout)
            reuse.require(result.returncode != 0 and 'Optimized Python is not permitted' in result.stdout,
                          'Optimized Python was not rejected: ' + name)
            receipt['controls'].append({'name': 'reject_optimized_' + name, 'passed': True,
                                        'returncode': result.returncode})
        fake = a.output / 'wrong-producer.zip'
        fake.write_bytes(b'not the retained artifact\n')
        try:
            reuse.audit_archive(fake)
        except RuntimeError as error:
            reuse.require(str(error) == 'Wrong producer archive', 'Wrong archive rejected at unexpected gate')
        else:
            raise RuntimeError('Wrong archive accepted')
        receipt['controls'].append({'name': 'reject_wrong_archive', 'passed': True})
        mutation = a.output / 'mutated-package'
        mutation.mkdir()
        for name in ('source-manifest.json', 'phase-markers.patch', 'release-kept.patch', 'known-release.patch'):
            shutil.copyfile(package / name, mutation / name)
        reuse.manifest(mutation)
        with (mutation / 'known-release.patch').open('ab') as stream:
            stream.write(b'\n# unexpected patch edit\n')
        try:
            reuse.manifest(mutation)
        except RuntimeError as error:
            reuse.require(str(error) == 'Known patch changed', 'Patch mutation rejected at unexpected gate')
        else:
            raise RuntimeError('Mutated known patch accepted')
        receipt['controls'].append({'name': 'reject_changed_known_patch', 'passed': True})
        receipt['status'] = 'passed'
    except Exception as error:
        receipt.update(status='failed', error=str(error))
        save()
        raise
    save()
    print(json.dumps(receipt, indent=2))
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
