#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fail-closed byte bindings for matched generator/native-image reuse."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile

sys.dont_write_bytecode = True
if sys.flags.optimize:
    raise RuntimeError('Optimized Python is not permitted for provenance gates')
PARENT = '4dc633f9d4988f1ef8232f0f9603259134395325'
ARCHIVE_SHA = 'b3e972b2edc67761c42503ce47a2196f8a15491657e2d3985d60812447857597'
ARCHIVE_BYTES = 105025406
RECEIPT_SHA = '3e9467d6b335ef0e131fb776e2e88808c3546ff3d6792e01c946430077be7538'
OLD_RECEIPT_SHA = '62e9d128a0822f92ad762ec72144ae1df3b764564f548f9efcba664d92d0c9b6'
BOUNDARY_RECEIPT_SHA = '688dc9db88633ca06837c68b6b43bf543802425e2429db034c12824573e4ce2a'
GENERATOR_SHA = '8a3fe5801f0f1fe789be372f0234772fa890cf5e77ebdde23ccecd685c38c465'
IMAGE_SHA = '9980da911864f150123f594c692a61f4950289f77c9c538c1fda1681ffd30e01'
SEED_SHA = '31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a'
MANIFEST_SHA = 'b81c254706cb4714bfb8f5c2e26e11cb92183529b8824abc3c5d6ecdd9e3e99a'
PHASE_PATCH_SHA = '56e42df5371fb9b6a3b3ad673a4704bb69e3bf7840358d37d77e7b58a9c70bfb'
RELEASE_PATCH_SHA = 'fbb1449261d8aa94a1c0f5077aea056cd6b54ab08616bc9b75c3c241faf1582f'
GENERATED = ('compiler/backend/abi/tables/listings', 'compiler/proving/logic-hashes', 'compiler/cli/source-hash')
MEMBERS = {
    'native-image': 'native-image', 'generator-antt': 'generator-antt',
    'build-receipt.json': 'producer-build-receipt.json',
    'original-build-receipt.json': 'original-build-receipt.json',
    'reuse-before-link.json': 'producer-reuse-before.json',
    'reuse-after-link.json': 'producer-reuse-after.json',
    'generated/compiler/backend/abi/tables/listings/src/lib.rt': 'abi-listings.rt',
    'generated/compiler/proving/logic-hashes/src/lib.rt': 'logic-hashes.rt',
}
EXTRACTED_SHA = {
    'native-image': IMAGE_SHA, 'generator-antt': GENERATOR_SHA,
    'producer-build-receipt.json': RECEIPT_SHA, 'original-build-receipt.json': OLD_RECEIPT_SHA,
    'producer-reuse-before.json': BOUNDARY_RECEIPT_SHA, 'producer-reuse-after.json': BOUNDARY_RECEIPT_SHA,
    'abi-listings.rt': '2a5acb1debb093a7256479eb12e43102df1d85501e24e9b339b794a7b73a36c5',
    'logic-hashes.rt': '180242328fc02ecc609820d0ad91d9f233a0bc90dbd76f1bfc8dd5a33c72cf61',
}
BOUNDARY = {
    'antt_shims_sha256': '76df0453892dd62eb9e6a73e65508c536a7666a4ed3854fa63ef16d51850629b',
    'rattle_imports_sha256': '9f56fc0637834d9d2ba09a0b3cd57d51e64cb1173148c7c52696c553425ba25a',
    'abi_listings_sha256': EXTRACTED_SHA['abi-listings.rt'],
    'logic_hashes_source_sha256': EXTRACTED_SHA['logic-hashes.rt'],
}

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()

def dump_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')

def manifest(package):
    require(sha(package / 'source-manifest.json') == MANIFEST_SHA, 'Source manifest changed')
    require(sha(package / 'phase-markers.patch') == PHASE_PATCH_SHA, 'Phase patch changed')
    require(sha(package / 'release-kept.patch') == RELEASE_PATCH_SHA, 'Release patch changed')
    record = json.loads((package / 'source-manifest.json').read_text())
    require(record['source_parent'] == PARENT, 'Wrong manifest source parent')
    return record

def git(source, *args):
    return subprocess.check_output(['git', '-C', str(source), *args], text=True)

def check_source(source, variant, package):
    record = manifest(package)
    require(variant in ('pristine', 'baseline', 'candidate'), 'Unknown source variant')
    require(git(source, 'rev-parse', 'HEAD').strip() == PARENT, 'Wrong checked-out source revision')
    expected = '' if variant == 'pristine' else ''.join(' M ' + path + '\n' for path in sorted(record['files']))
    require(git(source, 'status', '--porcelain', '--untracked-files=all') == expected, 'Unexpected source-tree edits')
    field = 'before_sha256' if variant == 'pristine' else variant + '_sha256'
    hashes = {path: sha(source / path) for path in record['files']}
    require(hashes == {path: row[field] for path, row in record['files'].items()}, 'Source bytes differ from the explicit arm')
    return {'source_parent': PARENT, 'source_tree': git(source, 'rev-parse', 'HEAD^{tree}').strip(),
            'variant': variant, 'changed_source_sha256': hashes,
            'unchanged_input_scope': 'Git working tree has only the four exact listed Rattle changes; all remaining tracked inputs match the pinned parent.'}

def check_reuse(destination):
    require(all(sha(destination / name) == digest for name, digest in EXTRACTED_SHA.items()), 'Retained tools or producer evidence changed')
    extraction = json.loads((destination / 'extraction.json').read_text())
    require(extraction == {'archive_sha256': ARCHIVE_SHA, 'archive_bytes': ARCHIVE_BYTES, 'extracted': EXTRACTED_SHA}, 'Wrong extraction receipt')
    original = json.loads((destination / 'original-build-receipt.json').read_text())
    producer = json.loads((destination / 'producer-build-receipt.json').read_text())
    boundary = json.loads((destination / 'producer-reuse-before.json').read_text())
    require(producer['source_parent'] == original['source_parent'] == PARENT, 'Producer parent mismatch')
    require(producer['generator_antt_sha256'] == GENERATOR_SHA, 'Producer generator mismatch')
    require(producer['native_image_sha256'] == original['native_image_sha256'] == IMAGE_SHA, 'Producer image mismatch')
    require(producer['reuse_before_sha256'] == producer['reuse_after_sha256'] == BOUNDARY_RECEIPT_SHA, 'Producer boundary receipt mismatch')
    require(boundary['regenerated'] == BOUNDARY, 'Producer native boundary mismatch')
    require(original['antt_shims_sha256'] == BOUNDARY['antt_shims_sha256'] and original['rattle_imports_sha256'] == BOUNDARY['rattle_imports_sha256'], 'Original native boundary mismatch')

def check_boundary(source, variant, destination, package):
    source_record = check_source(source, variant, package)
    check_reuse(destination)
    build = source / 'rattle/build'
    require(sha(build / 'cargo/release/antt') == GENERATOR_SHA, 'Actual generator PATH slot changed')
    actual = {
        'antt_shims_sha256': sha(build / variant / 'antt.shims'),
        'rattle_imports_sha256': sha(build / variant / 'rattle.imports'),
        'abi_listings_sha256': sha(build / GENERATED[0] / 'src/lib.rt'),
        'logic_hashes_source_sha256': sha(build / GENERATED[1] / 'src/lib.rt'),
    }
    require(actual == BOUNDARY, 'Regenerated boundary differs; image reuse prohibited')
    return {'status': 'exact_generator_and_regenerated_native_boundary_matched',
            'producer_archive_sha256': ARCHIVE_SHA, 'producer_build_receipt_sha256': RECEIPT_SHA,
            'native_image_sha256': IMAGE_SHA, 'generator_antt_sha256': GENERATOR_SHA,
            'source': source_record, 'regenerated': actual,
            'compiler_source_stamp_sha256': sha(build / GENERATED[2] / 'src/lib.rt'),
            'scope': 'Exact source/byte gates for reuse, not a compiler or native correctness theorem'}

def audit_archive(archive):
    require(archive.stat().st_size == ARCHIVE_BYTES and sha(archive) == ARCHIVE_SHA, 'Wrong producer archive')
    actual = {}
    with zipfile.ZipFile(archive) as z:
        require(len(z.namelist()) == len(set(z.namelist())), 'Duplicate ZIP members')
        for member, name in MEMBERS.items():
            h = hashlib.sha256()
            with z.open(member) as stream:
                for block in iter(lambda: stream.read(1048576), b''):
                    h.update(block)
            actual[name] = h.hexdigest()
    require(actual == EXTRACTED_SHA, 'Producer payload hashes differ')
    return {'archive_sha256': ARCHIVE_SHA, 'archive_bytes': ARCHIVE_BYTES, 'extracted': actual}

def validate_build(sources, artifacts, package):
    m = manifest(package)
    require(set(sources) == {'baseline', 'candidate'} and len(set(sources.values())) == 2, 'Two distinct source arms required')
    b = json.loads((artifacts / 'build-receipt.json').read_text())
    require(b.get('status') == 'built_not_yet_proof_validated' and b.get('source_parent') == PARENT, 'Wrong matched build receipt')
    for key, value in {'seed_sha256': SEED_SHA, 'producer_archive_sha256': ARCHIVE_SHA,
                       'producer_build_receipt_sha256': RECEIPT_SHA, 'generator_antt_sha256': GENERATOR_SHA,
                       'native_image_sha256': IMAGE_SHA, 'source_manifest_sha256': MANIFEST_SHA,
                       'phase_patch_sha256': PHASE_PATCH_SHA, 'release_patch_sha256': RELEASE_PATCH_SHA,
                       'native_boundary_bytes_equal': True, 'logic_checker_source_changed': False,
                       'source_changes': m['files']}.items():
        require(b.get(key) == value, 'Wrong matched build field: ' + key)
    require(sha(artifacts / 'generator-antt') == GENERATOR_SHA and sha(artifacts / 'native-image') == IMAGE_SHA, 'Archived native tools changed')
    require(sha(artifacts / 'producer-build-receipt.json') == RECEIPT_SHA, 'Producer receipt changed')
    require({x.name: sha(x) for x in package.iterdir() if x.is_file()} == b['script_hashes'], 'Recipe differs from the matched build')
    for variant, source in sources.items():
        require(check_source(source, variant, package) == b['sources'][variant], 'Build/source association changed')
        require(sha(artifacts / ('compiler-' + variant)) == b[variant + '_sha256'], 'Compiler differs from build receipt')
        before = artifacts / (variant + '-reuse-before-link.json')
        after = artifacts / (variant + '-reuse-after-link.json')
        require(before.read_bytes() == after.read_bytes(), 'Boundary changed during linking')
        require(sha(before) == b['boundary_receipts'][variant], 'Boundary receipt changed')
        boundary = json.loads(before.read_text())
        require(boundary['source'] == b['sources'][variant] and boundary['regenerated'] == BOUNDARY, 'Boundary receipt belongs to another arm')
        require(boundary['generator_antt_sha256'] == GENERATOR_SHA and boundary['native_image_sha256'] == IMAGE_SHA, 'Boundary names another generator/image')
        for path in GENERATED:
            archived = artifacts / 'generated' / variant / path / 'src/lib.rt'
            current = source / 'rattle/build' / path / 'src/lib.rt'
            require(sha(archived) == sha(current) == b['generated'][variant][path], 'Generated input changed: ' + path)
    require(b['generated']['baseline'][GENERATED[2]] != b['generated']['candidate'][GENERATED[2]], 'Separate arm source stamps unexpectedly match')
    return b

def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='mode', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('archive', type=Path)
    prep.add_argument('destination', type=Path)
    audit = sub.add_parser('audit')
    audit.add_argument('archive', type=Path)
    source = sub.add_parser('source')
    source.add_argument('source', type=Path)
    source.add_argument('variant', choices=('pristine', 'baseline', 'candidate'))
    check = sub.add_parser('check')
    check.add_argument('source', type=Path)
    check.add_argument('variant', choices=('baseline', 'candidate'))
    check.add_argument('destination', type=Path)
    check.add_argument('output', type=Path)
    a = p.parse_args()
    package = Path(__file__).resolve().parent
    if a.mode == 'audit':
        print(json.dumps(audit_archive(a.archive)))
        return 0
    if a.mode == 'source':
        print(json.dumps(check_source(a.source, a.variant, package)))
        return 0
    if a.mode == 'prepare':
        require(not a.destination.exists(), 'Fresh reuse destination required')
        audit_archive(a.archive)
        a.destination.mkdir(parents=True)
        with zipfile.ZipFile(a.archive) as z:
            require(len(z.namelist()) == len(set(z.namelist())), 'Duplicate ZIP members')
            for member, name in MEMBERS.items():
                with z.open(member) as src, (a.destination / name).open('xb') as dst:
                    for block in iter(lambda: src.read(1048576), b''):
                        dst.write(block)
        require(all(sha(a.destination / name) == digest for name, digest in EXTRACTED_SHA.items()), 'Producer payload hashes differ')
        (a.destination / 'generator-antt').chmod(0o755)
        dump_new(a.destination / 'extraction.json', {'archive_sha256': ARCHIVE_SHA, 'archive_bytes': ARCHIVE_BYTES, 'extracted': EXTRACTED_SHA})
        check_reuse(a.destination)
        return 0
    require(not a.output.exists(), 'Refusing to replace boundary evidence')
    record = check_boundary(a.source, a.variant, a.destination, package)
    dump_new(a.output, record)
    print(json.dumps(record))
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
