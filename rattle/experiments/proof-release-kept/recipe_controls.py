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
        subprocess.run(['bash', '-n', str(package / 'build-matched.sh')], check=True)
        receipt['controls'].append({'name': 'syntax', 'passed': True})
        audited = reuse.audit_archive(a.archive)
        reuse.dump_new(a.output / 'producer-audit.json', audited)
        receipt['controls'].append({'name': 'actual_producer_archive_and_eight_payloads', 'passed': True,
                                    'receipt_sha256': reuse.sha(a.output / 'producer-audit.json')})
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
        for name in ('source-manifest.json', 'phase-markers.patch', 'release-kept.patch'):
            shutil.copyfile(package / name, mutation / name)
        reuse.manifest(mutation)
        with (mutation / 'release-kept.patch').open('ab') as stream:
            stream.write(b'\n# unexpected patch edit\n')
        try:
            reuse.manifest(mutation)
        except RuntimeError as error:
            reuse.require(str(error) == 'Release patch changed', 'Patch mutation rejected at unexpected gate')
        else:
            raise RuntimeError('Mutated release patch accepted')
        receipt['controls'].append({'name': 'reject_changed_release_patch', 'passed': True})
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
