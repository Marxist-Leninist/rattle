#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""One marker-only baseline diagnostic; complete core remains bounded and unsliced."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True
FORBIDDEN = {'--only', '--sliced', '--trial', '--unproved', '--unproved-module', '--axiom', '--no-callees'}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''):
            h.update(b)
    return h.hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'artifacts', 'work'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--full-core-seconds', type=int, default=600)
    a = p.parse_args()
    if not 1 <= a.full_core_seconds <= 1800:
        raise ValueError('The full core bound must be between 1 and 1800 seconds')
    source, artifacts, work = a.source.resolve(), a.artifacts.resolve(), a.work.resolve()
    package = Path(__file__).resolve().parent
    for previous in ('workload-receipt.json', 'proof-limits.json', 'proofs', 'proof-inputs'):
        if (artifacts / previous).exists():
            raise RuntimeError('Refusing to replace earlier diagnostic results: ' + previous)
    if sha(package / 'phase-sources.json') != '5b7c41beb0965e81dc5f8aaf4a23d70dec2e39a506f9ba813bd04cf7065352a0':
        raise RuntimeError('Wrong marker source manifest')
    phase_manifest = json.loads((package / 'phase-sources.json').read_text())
    build_record = json.loads((artifacts / 'build-receipt.json').read_text())
    parent = '4dc633f9d4988f1ef8232f0f9603259134395325'
    if (build_record.get('status') != 'built_not_yet_proof_validated'
            or build_record.get('source_parent') != parent
            or build_record.get('seed_sha256') != '31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a'
            or build_record.get('patch_sha256') != 'ac157b8daf03f3a6e417f6ad140b9132d730d1e30aa9b3182efbff1f591ed93e'
            or build_record.get('native_boundary_bytes_equal') is not True
            or build_record.get('logic_checker_source_changed') is not False
            or build_record.get('previous_archive_sha256') != '1ab5eda263621df7ef032b698673b042bec7b9aabe335b82038ffd076162d1d3'
            or build_record.get('native_image_sha256') != '9980da911864f150123f594c692a61f4950289f77c9c538c1fda1681ffd30e01'
            or build_record.get('source_changes') != phase_manifest['files']):
        raise RuntimeError('Unexpected paired-build receipt')
    if subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip() != parent:
        raise RuntimeError('Wrong source parent')
    expected_status = ''.join(' M ' + path + '\n' for path in sorted(phase_manifest['files']))
    if subprocess.check_output(['git', '-C', str(source), 'status', '--porcelain', '--untracked-files=all'], text=True) != expected_status:
        raise RuntimeError('Unexpected source-tree changes')
    for path, item in phase_manifest['files'].items():
        if sha(source / path) != item['after_sha256']:
            raise RuntimeError('Wrong compiler marker patch: ' + path)
    if sha(artifacts / 'reuse-before-link.json') != build_record.get('reuse_before_sha256') or sha(artifacts / 'reuse-after-link.json') != build_record.get('reuse_after_sha256'):
        raise RuntimeError('Reused native boundary receipt changed')
    if (artifacts / 'reuse-before-link.json').read_bytes() != (artifacts / 'reuse-after-link.json').read_bytes():
        raise RuntimeError('Reused native boundary changed during link')
    expected_compilers = {name: build_record[name + '_sha256'] for name in ('diagnostic',)}
    if {name: sha(artifacts / ('compiler-' + name)) for name in expected_compilers} != expected_compilers:
        raise RuntimeError('Compiler bytes do not match the paired-build receipt')
    if sha(artifacts / 'native-image') != build_record.get('native_image_sha256'):
        raise RuntimeError('Native image differs from paired-build receipt')
    if work.exists():
        raise RuntimeError('Fresh work directory required')
    work.mkdir(parents=True)
    core = source / 'rattle/library/core'
    child = source / 'rattle/library/child_process'
    helper_path = child / 'verification/rattle_lifecycle/verify.py'
    spec = importlib.util.spec_from_file_location('pinned_lifecycle_inputs', helper_path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    original = (child / 'src/lifecycle.rt').read_bytes()
    proof_path = child / 'verification/rattle_lifecycle/Lib.antt'
    proof_files = sorted((core / 'proofs').rglob('*.antt'))
    if len(proof_files) != 641 or not (core / 'proofs/Lib.antt').is_file():
        raise RuntimeError('Unexpected full core proof inventory')
    shared = work / 'shared'
    shared.mkdir()
    build_limits = json.loads((artifacts / 'limits.json').read_text())
    proof_limits = dict(build_limits)
    proof_limits.update(rss_group_limit_bytes=min(build_limits['rss_group_limit_bytes'], 4 * 1024**3),
                        per_process_address_space_limit_bytes=min(build_limits['per_process_address_space_limit_bytes'], 8 * 1024**3),
                        free_memory_floor_bytes=1024**3, free_disk_floor_bytes=1024**3)
    dump(artifacts / 'proof-limits.json', proof_limits)
    logic_options = helper.make_logic(source, shared)
    full_proofs = []
    for path in proof_files:
        full_proofs += ['--antt', path.relative_to(core / 'proofs').as_posix() + '=' + str(path)]
    receipt = {'status': 'running', 'scope': 'single marker-only baseline diagnostic, no memory improvement claim',
               'compiler_native_correctness_proved': False, 'ffi_or_linux_proved': False,
               'core_theorem_profile': {'max_type_depth': 2, 'search_depth': 128, 'proof_files': 641,
                                       'excluded_modules': [], 'only': None, 'sliced': False, 'trial': False,
                                       'axioms_added': [], 'typing_depth': 128},
               'order': ['diagnostic'], 'variants': {},
               'resource_policies': {'build': build_limits, 'proof': proof_limits},
               'generated_input_hashes': {}}
    generated = {}
    def stage(path, intended):
        if path.exists() or path in generated:
            raise RuntimeError('Generated input already exists')
        path.write_bytes(intended)
        digest = hashlib.sha256(intended).hexdigest()
        generated[path] = intended
        relative = path.relative_to(work)
        archived = artifacts / 'proof-inputs' / relative
        archived.parent.mkdir(parents=True, exist_ok=True)
        archived.write_bytes(intended)
        generated[archived] = intended
        receipt['generated_input_hashes'][relative.as_posix()] = digest
    def generated_unchanged():
        return all(path.is_file() and path.read_bytes() == intended for path, intended in generated.items())
    def fixed():
        return {'scripts': {x.name: sha(x) for x in package.iterdir() if x.is_file()},
                'build_receipt': sha(artifacts / 'build-receipt.json'),
                'marker_sources': {path: sha(source / path) for path in phase_manifest['files']},
                'reuse_receipts': {name: sha(artifacts / name) for name in ('reuse-before-link.json', 'reuse-after-link.json')},
                'build_limits': sha(artifacts / 'limits.json'), 'proof_limits': sha(artifacts / 'proof-limits.json'),
                'compilers': {name: sha(artifacts / ('compiler-' + name)) for name in ('diagnostic',)},
                'helper': sha(helper_path), 'lifecycle': sha(child / 'src/lifecycle.rt'),
                'helper_proof': sha(proof_path), 'logic_hashes': sha(shared / 'logic.hashes'),
                'logic_sources': helper.logic_inputs(logic_options, shared / 'logic.hashes'),
                'core': {name: ({'missing': True} if not (core / name).exists() and not (core / name).is_symlink()
                                else helper.tree_fingerprint(core / name))
                         for name in ('src', 'specs', 'lemmas', 'proofs')}}
    before = fixed()
    if before['compilers'] != expected_compilers:
        raise RuntimeError('Compiler changed while binding the build receipt')
    if hashlib.sha256(original).hexdigest() != before['lifecycle']:
        raise RuntimeError('Lifecycle source changed while taking the initial snapshot')
    receipt['input_fingerprints'] = before
    positive_markers = ['cli:enter', 'cli:source', 'cli:bodies', 'cli:proof-files', 'cli:contracts', 'cli:prover', 'theorem:inputs', 'theorem:authored', 'theorem:solve', 'theorem:state', 'theorem:linked-types', 'theorem:prepare', 'theorem:plan', 'theorem:select', 'theorem:inferred', 'theorem:project-base', 'theorem:goals', 'theorem:generate', 'theorem:after-generate', 'theorem:project-finish', 'theorem:layers', 'theorem:pre-check', 'antt:check', 'antt:accepted', 'theorem:assembly', 'theorem:assembled', 'theorem:checked-return', 'cli:proved-return']
    assert set(positive_markers) == {item['label'] for item in phase_manifest['markers']}
    negative_markers = [label for label in positive_markers if label not in ('antt:accepted', 'theorem:assembly', 'theorem:assembled')]
    receipt['phase_observation_scope'] = 'Fixed source markers and passive log-tail labels on sampled RSS rows; labels can lag or straddle samples, and do not attribute allocated objects or assert proof acceptance.'
    dump(artifacts / 'workload-receipt.json', receipt)
    controls_ok = True
    for variant in ('diagnostic',):
        own = work / variant
        own.mkdir()
        public = artifacts / 'proofs' / variant
        public.mkdir(parents=True)
        compiler = artifacts / ('compiler-' + variant)
        row = {'status': 'running', 'controls_passed': False, 'full_core_proved': False, 'steps': []}
        receipt['variants'][variant] = row
        protected = {}
        def save():
            dump(artifacts / 'workload-receipt.json', receipt)
        def check():
            if fixed() != before:
                raise RuntimeError('Proof source, compiler or script changed')
            if not generated_unchanged():
                raise RuntimeError('Generated compiler input changed')
            for path, digest in protected.items():
                if sha(path) != digest:
                    raise RuntimeError('Earlier proof dependency changed: ' + str(path))
        def run(name, words, outputs=(), rejection=None, timeout=600, required=True):
            words = list(map(str, words))
            if any(x.split('=', 1)[0] in FORBIDDEN for x in words):
                raise RuntimeError('Unexpected weakening option')
            check()
            prefix = public / name
            command = [str(compiler), *words]
            invocation = [sys.executable, str(package / 'measure.py'), 'run', '--limits',
                          str(artifacts / 'proof-limits.json'), '--prefix', str(prefix), '--timeout', str(timeout), '--', *command]
            subprocess.run(invocation, check=False)
            metrics = json.loads(Path(str(prefix) + '.metrics.json').read_text())
            log = Path(str(prefix) + '.log').read_text(errors='replace')
            markers = [line[len('[rattle-phase] '):] for line in log.splitlines() if line.startswith('[rattle-phase] ')]
            if any(label not in positive_markers for label in markers):
                raise RuntimeError('Unexpected diagnostic phase marker')
            if markers and metrics.get('post_cleanup_log_phase') != markers[-1]:
                raise RuntimeError('Supervisor phase tail differs from raw log')
            completed = metrics['status'] == 'completed'
            passed = (completed and metrics['returncode'] == 0 and all(x.is_file() and x.stat().st_size for x in outputs))
            if rejection is not None:
                passed = (completed and metrics['returncode'] == 1 and rejection in log
                          and "has goals that its tactic doesn't prove" in log
                          and all(not x.exists() for x in outputs))
            if passed and name in ('helper_theorem', 'complete_core_theorem') and markers != positive_markers:
                raise RuntimeError('Accepted theorem did not traverse the complete marker sequence')
            if passed and rejection is not None and markers != negative_markers:
                raise RuntimeError('Semantic rejection did not traverse the expected checker path')
            step = {'name': name, 'accepted_as_expected': bool(passed), 'expected_rejection': rejection,
                    'phase_markers': markers, 'last_observed_phase': metrics.get('last_observed_phase'),
                    'post_cleanup_log_phase': metrics.get('post_cleanup_log_phase'),
                    'stop_observation': metrics.get('stop_observation'),
                    'measurements': metrics, 'log_sha256': sha(str(prefix) + '.log'),
                    'output_sha256': {x.name: sha(x) for x in outputs if x.is_file()}}
            row['steps'].append(step)
            if passed and rejection is None:
                protected.update({x: sha(x) for x in outputs})
                if name in ('helper_theorem', 'helper_typing', 'complete_core_theorem', 'complete_core_typing'):
                    archived = public / 'accepted' / name
                    archived.mkdir(parents=True)
                    for path in outputs:
                        target = archived / path.name
                        shutil.copyfile(path, target)
                        if sha(target) != protected[path]:
                            raise RuntimeError('Accepted output archive copy differs')
                    step['archived_outputs'] = {str((archived / x.name).relative_to(artifacts)): sha(archived / x.name) for x in outputs}
            check()
            save()
            if required and not passed:
                raise RuntimeError('Unexpected proof result: ' + variant + '/' + name)
            return bool(passed)
        try:
            checked = own / 'checked-logic'
            run('logic', ['logic', '--crate-name', 'child_lifecycle', '--threads', '1',
                          '--output', checked, *logic_options])
            checked_before = helper.tree_fingerprint(checked)
            if not checked_before['file_count']:
                raise RuntimeError('Empty checked logic')
            logic = [*logic_options, '--checked-logic', str(checked)]
            deps = own / 'core'
            deps.mkdir()
            common_core = ['--crate-name', 'core', '--library-crates', 'core', '--threads', '1', '--search-depth', '128']
            run('core_interface', ['interface', *common_core, '--max-type-depth', '128', '--output', deps / 'core.rti',
                                  '--codegen-output', deps / 'core.rtc', core / 'src/lib.rt'],
                [deps / 'core.rti', deps / 'core.rtc'])
            contract_outputs = [deps / x for x in ('core.contracts', 'core.contracts.below', 'core.contracts.layouts', 'core.contracts.records')]
            run('core_contracts', ['contracts', *common_core, '--max-type-depth', '2', '--output', deps / 'core.contracts',
                                  *logic, *helper.core_specs(core), core / 'src/lib.rt'], contract_outputs)
            probe = own / 'production'
            probe.mkdir()
            root_text = '#![targets("x86_64-linux")]\npub mod lifecycle;\n'
            stage(probe / 'lib.rt', root_text.encode())
            stage(probe / 'lifecycle.rt', original)
            common = ['--crate-name', 'child_lifecycle', '--library-crates', 'core', '--threads', '1', '--search-depth', '128',
                      '--interface', deps / 'core.rti', '--codegen-interface', deps / 'core.rtc',
                      '--contracts', deps / 'core.contracts', *logic]
            proof = ['--antt', 'Lib.antt=' + str(proof_path)]
            theorem, typing = own / 'helpers.theorem', own / 'helpers.typing'
            run('helper_theorem', ['theorem', *common, '--max-type-depth', '2', '--output', theorem, *proof, probe / 'lib.rt'], [theorem])
            run('helper_typing', ['typing', *common, '--max-type-depth', '128', '--output', typing, theorem], [typing])
            mutations = [
                ('gate', 'if lost { 2 }', 'if lost { 0 }', 'lifecycle-observation_gate'),
                ('clear', '*fd = -1;', '*fd = value;', 'lifecycle-take_fd'),
                ('wait', 'if raw <= 320', 'if raw <= 319', 'lifecycle-decode_wait'),
                ('exit', '(raw - 1) as u8', '0u8', 'lifecycle-decode_wait'),
                ('pid', 'if raw == 0 { return 5; }', 'if raw == 0 { return 0; }', 'lifecycle-spawn_errno'),
                ('stop', 'if raw > 4095', 'if raw > 4096', 'lifecycle-stop_errno'),
                ('lost', '*lost = true;', '*lost = false;', 'lifecycle-lose_ownership')]
            for name, old, new, goal in mutations:
                if original.decode().count(old) != 1:
                    raise RuntimeError('Mutation no longer matches: ' + name)
                folder = own / ('negative-' + name)
                folder.mkdir()
                stage(folder / 'lib.rt', root_text.encode())
                stage(folder / 'lifecycle.rt', original.decode().replace(old, new).encode())
                target = folder / 'rejected.theorem'
                run('negative_' + name, ['theorem', *common, '--max-type-depth', '2', '--output', target,
                                        *proof, folder / 'lib.rt'], [target], rejection=goal)
            row['controls_passed'] = True
            full_theorem, full_typing = own / 'core.theorem', own / 'core.typing'
            if run('complete_core_theorem', ['theorem', *common_core, '--max-type-depth', '2', *logic,
                                            '--contracts', deps / 'core.contracts', '--output', full_theorem,
                                            *full_proofs, core / 'src/lib.rt'], [full_theorem],
                   timeout=a.full_core_seconds, required=False):
                row['full_core_proved'] = run('complete_core_typing', ['typing', *common_core, '--max-type-depth', '128',
                                                                    *logic, '--output', full_typing, full_theorem],
                                             [full_typing], timeout=a.full_core_seconds, required=False)
            if helper.tree_fingerprint(checked) != checked_before:
                raise RuntimeError('Checked logic cache changed during proof checks')
            row['status'] = 'complete' if row['full_core_proved'] else 'controls_passed_full_core_incomplete'
            check()
        except Exception as error:
            row.update(status='failed', error=str(error), full_core_proved=False, controls_passed=False)
            controls_ok = False
        save()
    receipt['inputs_unchanged'] = fixed() == before and generated_unchanged()
    receipt['status'] = 'completed' if controls_ok and receipt['inputs_unchanged'] else 'failed'
    if receipt['status'] != 'completed':
        for row in receipt['variants'].values():
            row['full_core_proved'] = False
    receipt['full_core_established'] = (receipt['status'] == 'completed'
                                               and all(x['full_core_proved'] for x in receipt['variants'].values()))
    receipt['interpretation'] = 'A successful diagnostic experiment requires its positive and negative controls, including expected marker paths. Full core is established only if both the complete theorem and typing are accepted. A resource stop is an observation, never a proof verdict. No compiler, FFI or kernel theorem is asserted.'
    dump(artifacts / 'workload-receipt.json', receipt)
    return 0 if receipt['status'] == 'completed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
