#!/usr/bin/env python3
"""Bind a diagnostic build to the exact previously checked native boundary."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ARCHIVE_SHA = '1ab5eda263621df7ef032b698673b042bec7b9aabe335b82038ffd076162d1d3'
ARCHIVE_BYTES = 125562872
RECEIPT_SHA = '62e9d128a0822f92ad762ec72144ae1df3b764564f548f9efcba664d92d0c9b6'
IMAGE_SHA = '9980da911864f150123f594c692a61f4950289f77c9c538c1fda1681ffd30e01'
MEMBERS = {
    'native-image': 'native-image',
    'build-receipt.json': 'original-build-receipt.json',
    'generated/baseline/compiler/backend/abi/tables/listings/src/lib.rt': 'abi-listings.rt',
    'generated/baseline/compiler/proving/logic-hashes/src/lib.rt': 'logic-hashes.rt',
}
EXTRACTED_SHA = {
    'native-image': IMAGE_SHA,
    'original-build-receipt.json': RECEIPT_SHA,
    'abi-listings.rt': '2a5acb1debb093a7256479eb12e43102df1d85501e24e9b339b794a7b73a36c5',
    'logic-hashes.rt': '180242328fc02ecc609820d0ad91d9f233a0bc90dbd76f1bfc8dd5a33c72cf61',
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='mode', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('archive', type=Path)
    prep.add_argument('destination', type=Path)
    check = sub.add_parser('check')
    check.add_argument('source', type=Path)
    check.add_argument('destination', type=Path)
    check.add_argument('output', type=Path)
    a = p.parse_args()
    if a.mode == 'prepare':
        if a.destination.exists():
            raise RuntimeError('Fresh reuse destination required')
        assert a.archive.stat().st_size == ARCHIVE_BYTES and sha(a.archive) == ARCHIVE_SHA
        a.destination.mkdir(parents=True)
        with zipfile.ZipFile(a.archive) as z:
            assert len(z.namelist()) == len(set(z.namelist()))
            for member, name in MEMBERS.items():
                with z.open(member) as src, (a.destination / name).open('xb') as dst:
                    for block in iter(lambda: src.read(1048576), b''):
                        dst.write(block)
        assert all(sha(a.destination / name) == digest for name, digest in EXTRACTED_SHA.items())
        record = {'archive_sha256': ARCHIVE_SHA, 'archive_bytes': ARCHIVE_BYTES,
                  'extracted': {name: sha(a.destination / name) for name in MEMBERS.values()}}
        with (a.destination / 'extraction.json').open('x') as f:
            json.dump(record, f, indent=2)
            f.write('\n')
        return 0
    if a.output.exists():
        raise RuntimeError('Refusing to replace boundary evidence')
    assert sha(a.destination / 'original-build-receipt.json') == RECEIPT_SHA
    original = json.loads((a.destination / 'original-build-receipt.json').read_text())
    extraction = json.loads((a.destination / 'extraction.json').read_text())
    assert extraction['archive_sha256'] == ARCHIVE_SHA
    assert extraction['archive_bytes'] == ARCHIVE_BYTES
    assert extraction['extracted'] == EXTRACTED_SHA
    assert all(sha(a.destination / name) == digest for name, digest in extraction['extracted'].items())
    assert sha(a.destination / 'native-image') == IMAGE_SHA == original['native_image_sha256']
    build = a.source / 'rattle/build'
    actual = {
        'antt_shims_sha256': sha(build / 'diagnostic/antt.shims'),
        'rattle_imports_sha256': sha(build / 'diagnostic/rattle.imports'),
        'abi_listings_sha256': sha(build / 'compiler/backend/abi/tables/listings/src/lib.rt'),
        'logic_hashes_source_sha256': sha(build / 'compiler/proving/logic-hashes/src/lib.rt'),
    }
    assert actual['antt_shims_sha256'] == original['antt_shims_sha256']
    assert actual['rattle_imports_sha256'] == original['rattle_imports_sha256']
    assert actual['abi_listings_sha256'] == extraction['extracted']['abi-listings.rt']
    assert actual['logic_hashes_source_sha256'] == extraction['extracted']['logic-hashes.rt']
    record = {'status': 'exact_regenerated_native_boundary_matched',
              'original_archive_sha256': ARCHIVE_SHA, 'original_build_receipt_sha256': RECEIPT_SHA,
              'native_image_sha256': IMAGE_SHA, 'regenerated': actual,
              'scope': 'Byte identity gates for image reuse; no compiler or native correctness theorem'}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('x') as f:
        json.dump(record, f, indent=2)
        f.write('\n')
    print(json.dumps(record))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
