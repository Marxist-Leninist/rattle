#!/usr/bin/env python3
"""Apply the candidate to an independent hydrated proof-source copy."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-source', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    args = parser.parse_args()
    base = args.base_source.resolve(strict=True)
    destination = args.destination.resolve()
    package = Path(__file__).resolve().parent
    patch = package / 'core-gcd.patch'
    if sha(patch) != '00de4fa0d3e82c22579ea1ad3e46d228dc20d22abde18ab0e2fddef5c6cda341':
        raise RuntimeError('Unexpected reviewed patch')
    changes = json.loads((package / 'changed-files.json').read_text())
    for item in changes:
        path = base / item['logical_path']
        if (sha(path) if path.exists() else None) != item['before_sha256']:
            raise RuntimeError('Source base differs: ' + item['logical_path'])
    if destination.exists() or destination.is_relative_to(base):
        raise RuntimeError('Destination must be new and outside the input source')
    shutil.copytree(base, destination, symlinks=False, ignore=shutil.ignore_patterns('.git', '__pycache__'))
    # A hydrated copy resolves tracked links into regular files. Only the patch
    # pathname changes; every resulting source/proof byte is checked below.
    canonical = 'rattle/library/third_party/rust/core/src/slice/disjoint/unproved.rt'
    logical = 'rattle/library/core/src/slice/disjoint/unproved.rt'
    data = patch.read_bytes().replace(canonical.encode(), logical.encode())
    subprocess.run(['git', 'apply', '--check', '-'], input=data, cwd=destination, check=True)
    subprocess.run(['git', 'apply', '-'], input=data, cwd=destination, check=True)
    for item in changes:
        if sha(destination / item['logical_path']) != item['after_sha256']:
            raise RuntimeError('Patched file differs: ' + item['logical_path'])
        path = base / item['logical_path']
        if (sha(path) if path.exists() else None) != item['before_sha256']:
            raise RuntimeError('Input source changed during staging')
    print(json.dumps({'status': 'prepared', 'patch_sha256': sha(patch), 'files': len(changes)}))


if __name__ == '__main__':
    main()
