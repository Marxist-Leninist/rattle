#!/usr/bin/env python3
"""Copy the original hydrated source and install exact reviewed candidate bytes."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil

ROOT = Path(__file__).resolve().parent


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def stage(original, output):
    original = Path(original).resolve(strict=True)
    output = Path(output).resolve()
    if output.exists() or output.is_relative_to(original):
        raise RuntimeError('Use a new destination outside the original source tree')
    manifest_path = ROOT / 'changed-files.json'
    manifest_bytes = manifest_path.read_bytes()
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    changes = json.loads(manifest_bytes)
    metadata_path = ROOT / 'stage-receipt.json'
    metadata_bytes = metadata_path.read_bytes()
    aliases = json.loads(metadata_bytes)['aliases']
    payloads, seen = {}, set()
    for entry in changes:
        relative = PurePosixPath(entry['logical_path'])
        if relative.is_absolute() or '..' in relative.parts or relative.as_posix() in seen:
            raise RuntimeError('Invalid or duplicate source path')
        seen.add(relative.as_posix())
        before = original / relative
        actual_before = sha(before) if before.is_file() else None
        if actual_before != entry['before_sha256']:
            raise RuntimeError('Original source differs: ' + str(relative))
        data = (ROOT / 'changed_sources' / relative).read_bytes()
        if hashlib.sha256(data).hexdigest() != entry['after_sha256']:
            raise RuntimeError('Candidate payload differs: ' + str(relative))
        payloads[relative.as_posix()] = data
    shutil.copytree(original, output, symlinks=False)
    for entry in changes:
        relative = entry['logical_path']
        target = output / relative
        copied_before = sha(target) if target.is_file() else None
        if copied_before != entry['before_sha256']:
            raise RuntimeError('Copied source changed: ' + relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payloads[relative])
        if sha(target) != entry['after_sha256']:
            raise RuntimeError('Staged candidate differs: ' + relative)
        before = original / relative
        if (sha(before) if before.is_file() else None) != entry['before_sha256']:
            raise RuntimeError('Original source changed during staging: ' + relative)
        if sha(ROOT / 'changed_sources' / relative) != entry['after_sha256']:
            raise RuntimeError('Candidate payload changed during staging: ' + relative)
    for entry in aliases:
        for name in ('logical_path', 'canonical_path'):
            relative = PurePosixPath(entry[name])
            if relative.is_absolute() or '..' in relative.parts:
                raise RuntimeError('Invalid source alias')
        logical = output / entry['logical_path']
        canonical = output / entry['canonical_path']
        if sha(logical) != entry['sha256']:
            raise RuntimeError('Unexpected logical source')
        canonical.write_bytes(logical.read_bytes())
        if sha(canonical) != entry['sha256']:
            raise RuntimeError('Canonical source differs')
    if metadata_path.read_bytes() != metadata_bytes:
        raise RuntimeError('Alias metadata changed during staging')
    if sha(manifest_path) != manifest_hash:
        raise RuntimeError('Source manifest changed during staging')
    return {'status': 'staged_not_proved', 'original_source': str(original),
            'candidate_source': str(output), 'manifest_sha256': manifest_hash,
            'changed_files': changes, 'original_changed_paths_unchanged': True,
            'whole_source_and_dependency_validation': 'performed by verify.py before a proof run'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original-source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    args = parser.parse_args()
    if args.receipt.exists():
        raise RuntimeError('A new staging receipt path is required')
    result = stage(args.original_source, args.output)
    args.receipt.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
