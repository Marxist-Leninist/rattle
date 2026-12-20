#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Bind one fresh known-release compiler and its historical failed reference."""
import json
import os
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import reuse

def main():
    package = Path(os.environ['PACKAGE'])
    out = Path(os.environ['KEPT_OUTPUT'])
    sources = {x: Path(os.environ['SOURCE_' + x.upper()]) for x in ('candidate',)}
    seed = Path(os.environ['SEED'])
    archive = Path(os.environ['PRODUCER_ARCHIVE'])
    retained = Path(os.environ['REUSE'])
    mode = sys.argv[1]
    reuse.require(mode in ('start', 'finish'), 'Unknown build-receipt operation')
    m = reuse.manifest(package)
    reference = reuse.check_reuse(retained)
    fixed = {'scripts': {x.name: reuse.sha(x) for x in package.iterdir() if x.is_file()},
             'seed_sha256': reuse.sha(seed), 'producer_archive_sha256': reuse.sha(archive),
             'build_limits_sha256': reuse.sha(out / 'limits.json'),
             'profile_sha256': {arm: reuse.sha(source / 'rattle/compiler/cli/rattle/profile.txt') for arm, source in sources.items()}}
    reuse.require(fixed['seed_sha256'] == reuse.SEED_SHA, 'Wrong bootstrap seed')
    reuse.require(fixed['producer_archive_sha256'] == reuse.ARCHIVE_SHA, 'Wrong producer archive')
    producer = json.loads((retained / 'producer-build-receipt.json').read_text())
    reuse.require(fixed['profile_sha256']['candidate'] == producer['profile_sha256'], 'Profile differs from historical reference')
    if mode == 'start':
        for source in sources.values():
            reuse.check_source(source, 'pristine', package)
        reuse.dump_new(out / 'build-inputs-before.json', fixed)
        return 0
    reuse.require(json.loads((out / 'build-inputs-before.json').read_text()) == fixed, 'Build inputs changed')
    source_records, generated, boundaries, compilers = {}, {}, {}, {}
    for arm, source in sources.items():
        source_records[arm] = reuse.check_source(source, arm, package)
        expected_boundary = reuse.check_boundary(source, arm, retained, package)
        before = out / (arm + '-reuse-before-link.json')
        after = out / (arm + '-reuse-after-link.json')
        reuse.require(before.read_bytes() == after.read_bytes(), 'Native boundary changed during linking')
        reuse.require(json.loads(before.read_text()) == expected_boundary, 'Boundary changed after linking')
        boundaries[arm] = reuse.sha(before)
        generated[arm] = {}
        for name in reuse.GENERATED:
            archived = out / 'generated' / arm / name / 'src/lib.rt'
            actual = source / 'rattle/build' / name / 'src/lib.rt'
            reuse.require(reuse.sha(archived) == reuse.sha(actual), 'Generated archive copy differs')
            generated[arm][name] = reuse.sha(actual)
        compiled = source / 'rattle/build' / arm / 'rattle'
        compilers[arm] = reuse.sha(out / ('compiler-' + arm))
        reuse.require(compilers[arm] == reuse.sha(compiled), 'Compiler archive copy differs')
    reuse.require(generated['candidate'][reuse.GENERATED[2]] != reuse.REFERENCE_STAMP_SHA,
                  'Candidate source identity was not independently regenerated')
    reuse.require(reuse.sha(out / 'native-image') == reuse.IMAGE_SHA and reuse.sha(out / 'generator-antt') == reuse.GENERATOR_SHA, 'Archived native tool changed')
    reuse.require(reuse.sha(out / 'producer-build-receipt.json') == reuse.RECEIPT_SHA, 'Archived producer receipt changed')
    record = {'status': 'built_not_yet_proof_validated', 'source_parent': reuse.PARENT,
              'compiler_build': 'One fresh candidate retains the previous failed compiler source plus the known-owner drop. Exact seed/generator/image are reused, all generated modules and mounts are fresh; the old candidate is historical reference only.',
              'compiler_native_correctness_proved': False, 'logic_checker_source_changed': False,
              'native_boundary_bytes_equal': True, 'seed_sha256': reuse.SEED_SHA,
              'producer_archive_sha256': reuse.ARCHIVE_SHA, 'producer_build_receipt_sha256': reuse.RECEIPT_SHA,
              'generator_antt_sha256': reuse.GENERATOR_SHA, 'native_image_sha256': reuse.IMAGE_SHA,
              'source_manifest_sha256': reuse.MANIFEST_SHA, 'phase_patch_sha256': reuse.PHASE_PATCH_SHA,
              'release_patch_sha256': reuse.RELEASE_PATCH_SHA, 'known_patch_sha256': reuse.KNOWN_PATCH_SHA,
              'reference_compiler_sha256': reuse.REFERENCE_COMPILER_SHA, 'historical_reference': reference,
              'source_changes': m['files'],
              'sources': source_records, 'generated': generated, 'boundary_receipts': boundaries,
              'script_hashes': fixed['scripts'], 'profile_sha256': fixed['profile_sha256']['candidate'],
              'build_inputs_before_sha256': reuse.sha(out / 'build-inputs-before.json'),
              **{arm + '_sha256': digest for arm, digest in compilers.items()}}
    reuse.dump_new(out / 'build-receipt.json', record)
    reuse.validate_build(sources, out, package)
    print(json.dumps(record, indent=2))
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
