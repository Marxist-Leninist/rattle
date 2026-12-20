#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Record the focused libc binding tests and their exact local source inputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def fingerprint(path):
    raw = path.read_bytes()
    return {'sha256': hashlib.sha256(raw).hexdigest(), 'size_bytes': len(raw)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    root = Path(__file__).resolve().parent
    args.out.mkdir(parents=True, exist_ok=False)
    files = {name: root/name for name in ('record_regression.py', 'test_check.py', 'check.py',
                                        'elf.py', 'machine.py', 'capture.py')}
    files.update({'input/'+name: args.inputs/name for name in ('monitor.elf', 'libc.elf',
                                                              'loader.elf', 'capture.json')})
    before = {name: fingerprint(path) for name, path in files.items()}
    command = [sys.executable, '-B', '-m', 'unittest', '-v', 'test_check']
    environment = {**os.environ, 'LIBC_PROOF_INPUTS': str(args.inputs.resolve()),
                   'PYTHONDONTWRITEBYTECODE': '1'}
    started = time.monotonic()
    result = subprocess.run(command, cwd=root, env=environment, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)
    elapsed = time.monotonic()-started
    (args.out/'tests.log').write_text(result.stdout)
    after = {name: fingerprint(path) for name, path in files.items()}
    passed = result.returncode == 0 and before == after and '\nRan 10 tests in ' in result.stdout and '\nOK\n' in result.stdout
    receipt = {'schema': 'rattle-libc-binding-regression-v1',
               'status': 'passed' if passed else 'failed', 'methods': 10,
               'command': ['python3', '-B', '-m', 'unittest', '-v', 'test_check'],
               'exit_code': result.returncode, 'elapsed_seconds': elapsed,
               'inputs': before, 'before_after_equal': before == after,
               'log': fingerprint(args.out/'tests.log'),
               'scope': 'Synthetic binding regressions; real semantic SMT controls are separate.'}
    (args.out/'receipt.json').write_text(json.dumps(receipt, indent=2, sort_keys=True)+'\n')
    print(json.dumps({'status': receipt['status'], 'methods': 10, 'elapsed_seconds': elapsed}))
    if not passed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
