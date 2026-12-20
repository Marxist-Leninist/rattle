#!/usr/bin/env python3
"""Read-only audit of the matched cache-release artifact; never executes a compiler."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import zipfile

sys.dont_write_bytecode = True
if sys.flags.optimize:
    raise RuntimeError('Optimized Python is not permitted')
PACKAGE = Path(__file__).resolve().parent.parent / 'compiler-release-kept-ab-0540'
FORBIDDEN = {'--only', '--sliced', '--trial', '--unproved', '--unproved-module', '--axiom', '--no-callees'}
NEGATIVES = {'negative_gate': 'lifecycle-observation_gate', 'negative_clear': 'lifecycle-take_fd',
             'negative_wait': 'lifecycle-decode_wait', 'negative_exit': 'lifecycle-decode_wait',
             'negative_pid': 'lifecycle-spawn_errno', 'negative_stop': 'lifecycle-stop_errno',
             'negative_lost': 'lifecycle-lose_ownership'}
REQUIRED = ['logic', 'core_interface', 'core_contracts', 'helper_theorem', 'helper_typing', *NEGATIVES]
OBJECTS = {'helper_theorem': 'helpers.theorem', 'helper_typing': 'helpers.typing',
           'complete_core_theorem': 'core.theorem', 'complete_core_typing': 'core.typing'}
PRODUCER = PACKAGE.parent / 'core-continuation-0338/Rattle-Compiler-Phase-Diagnostic-50584282704.zip'

def require(value, message):
    if not value:
        raise RuntimeError(message)

def digest(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(1048576), b''):
        h.update(block)
    return h.hexdigest()

def file_sha(path):
    with path.open('rb') as stream:
        return digest(stream)

def remap(value, old_temp, new_temp, arm):
    if isinstance(value, str):
        for old, new in [('proof-phase-artifacts/compiler-diagnostic', 'proof-kept-artifacts/compiler-' + arm),
                         ('proof-phase-workloads/diagnostic', 'proof-kept-workloads/' + arm),
                         ('proof-phase-workloads/shared', 'proof-kept-workloads/shared'),
                         ('proof-phase-source', 'proof-kept-baseline')]:
            value = value.replace(str(old_temp / old), str(new_temp / new))
        return value
    if isinstance(value, dict):
        return {remap(k, old_temp, new_temp, arm): remap(v, old_temp, new_temp, arm) for k, v in value.items()}
    if isinstance(value, list):
        return [remap(v, old_temp, new_temp, arm) for v in value]
    return value

def exact_steps(row):
    names = [x['name'] for x in row['steps']]
    expected = [*REQUIRED, 'complete_core_theorem']
    require(names[:len(expected)] == expected and len(names) in (len(expected), len(expected) + 1), 'Missing, duplicate or reordered steps')
    full = row['steps'][len(expected) - 1]
    accepted = full['accepted_as_expected'] is True
    require(names == expected + (['complete_core_typing'] if accepted else []), 'Typing must follow exactly an accepted complete theorem')
    require(all(x['accepted_as_expected'] is True for x in row['steps'][:len(REQUIRED)]), 'A required control was not accepted as expected')

def output_gate(z, arm, step, command, sha):
    name = step['name']
    output = command[command.index('--output') + 1]
    require(command.count('--output') == 1, 'Ambiguous output option')
    if name in NEGATIVES:
        require(step['output_sha256'] == {} and not step.get('archived_outputs'), 'Rejected theorem has accepted outputs')
    elif name in OBJECTS and step['accepted_as_expected'] is True:
        filename = OBJECTS[name]
        member = 'proofs/' + arm + '/accepted/' + name + '/' + filename
        require(Path(output).name == filename, 'Accepted output path has wrong filename')
        require(set(step['output_sha256']) == {filename} and set(step.get('archived_outputs', {})) == {member}, 'Accepted theorem/typing object missing or ambiguous')
        require(z.getinfo(member).file_size > 0, 'Empty accepted object')
        require(sha(member) == step['output_sha256'][filename] == step['archived_outputs'][member], 'Accepted object digest mismatch')
    elif name in ('core_interface', 'core_contracts'):
        expected = {'core.rti', 'core.rtc'} if name == 'core_interface' else {'core.contracts', 'core.contracts.below', 'core.contracts.layouts', 'core.contracts.records'}
        require(set(step['output_sha256']) == expected, 'Preparation output receipt missing')
        require(all(isinstance(x, str) and len(x) == 64 and all(c in '0123456789abcdef' for c in x) for x in step['output_sha256'].values()), 'Invalid preparation digest')

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive', type=Path)
    p.add_argument('--sha256', required=True)
    p.add_argument('--bytes', required=True, type=int)
    p.add_argument('--run', required=True, type=int)
    p.add_argument('--commit', required=True)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    require(not a.output.exists(), 'Refusing to replace a previous analysis')
    local_before = {name: file_sha(PACKAGE / name) for name in ('FINAL-HASHES.json', 'source-manifest.json', 'reuse.py')}
    self_before = file_sha(Path(__file__))
    require(a.archive.stat().st_size == a.bytes, 'Archive size mismatch')
    with a.archive.open('rb') as stream:
        require(digest(stream) == a.sha256, 'Archive digest mismatch')
    final = json.loads((PACKAGE / 'FINAL-HASHES.json').read_text())
    manifest = json.loads((PACKAGE / 'source-manifest.json').read_text())
    require(local_before['reuse.py'] == final['reuse.py'] and local_before['source-manifest.json'] == final['source-manifest.json'], 'Local reviewed input mismatch')
    spec = importlib.util.spec_from_file_location('reviewed_reuse', PACKAGE / 'reuse.py')
    reuse = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reuse)
    require(reuse.MANIFEST_SHA == local_before['source-manifest.json'], 'Unpinned source manifest')
    reuse.audit_archive(PRODUCER)
    with zipfile.ZipFile(PRODUCER) as old:
        prior_workload = json.loads(old.read('workload-receipt.json'))
        prior_build = json.loads(old.read('build-receipt.json'))
        templates = {name: json.loads(old.read('proofs/diagnostic/' + name + '.command.json')) for name in [*REQUIRED, 'complete_core_theorem']}
    old_temp = Path(templates['logic'][0]).parent.parent
    require(templates['logic'][:8] == [str(old_temp / 'proof-phase-artifacts/compiler-diagnostic'), 'logic', '--crate-name', 'child_lifecycle', '--threads', '1', '--output', str(old_temp / 'proof-phase-workloads/diagnostic/checked-logic')], 'Unexpected pinned producer command shape')
    with zipfile.ZipFile(a.archive) as z:
        require(len(z.namelist()) == len(set(z.namelist())), 'Duplicate artifact member')
        def data(name):
            return json.loads(z.read(name))
        def sha(name):
            with z.open(name) as stream:
                return digest(stream)
        b, w = data('build-receipt.json'), data('workload-receipt.json')
        limits = data('proof-limits.json')
        require(w['status'] == 'completed' and w['inputs_unchanged'], 'Workload provenance did not complete')
        require(b['source_parent'] == manifest['source_parent'], 'Wrong source parent')
        require(b['source_changes'] == manifest['files'], 'Wrong source delta')
        for key, value in {'seed_sha256': reuse.SEED_SHA, 'producer_archive_sha256': reuse.ARCHIVE_SHA,
                           'producer_build_receipt_sha256': reuse.RECEIPT_SHA, 'generator_antt_sha256': reuse.GENERATOR_SHA,
                           'native_image_sha256': reuse.IMAGE_SHA, 'source_manifest_sha256': reuse.MANIFEST_SHA,
                           'phase_patch_sha256': reuse.PHASE_PATCH_SHA, 'release_patch_sha256': reuse.RELEASE_PATCH_SHA}.items():
            require(b.get(key) == value, 'Wrong pinned build metadata: ' + key)
        require(sha('producer-build-receipt.json') == reuse.RECEIPT_SHA and sha('original-build-receipt.json') == reuse.OLD_RECEIPT_SHA, 'Producer receipt digest mismatch')
        require(data('extraction.json') == {'archive_sha256': reuse.ARCHIVE_SHA, 'archive_bytes': reuse.ARCHIVE_BYTES, 'extracted': reuse.EXTRACTED_SHA}, 'Wrong producer extraction record')
        expected_scripts = {name: value for name, value in final.items() if name != 'native-i5.yml'}
        expected_scripts['FINAL-HASHES.json'] = hashlib.sha256((PACKAGE / 'FINAL-HASHES.json').read_bytes()).hexdigest()
        require(b['script_hashes'] == expected_scripts == w['input_fingerprints']['scripts'], 'Recipe identity mismatch')
        require(b['profile_sha256'] == prior_build['profile_sha256'], 'Compiler build profile differs')
        require(sha('build-inputs-before.json') == b['build_inputs_before_sha256'], 'Initial build snapshot differs')
        initial_build = data('build-inputs-before.json')
        require(initial_build['scripts'] == expected_scripts and initial_build['seed_sha256'] == reuse.SEED_SHA and initial_build['producer_archive_sha256'] == reuse.ARCHIVE_SHA, 'Initial build binding mismatch')
        require(initial_build['profile_sha256'] == {arm: prior_build['profile_sha256'] for arm in ('baseline', 'candidate')} and initial_build['build_limits_sha256'] == sha('limits.json'), 'Initial profile or resource policy differs')
        require(w['input_fingerprints']['build_receipt'] == sha('build-receipt.json'), 'Build receipt binding mismatch')
        require(w['input_fingerprints']['proof_limits'] == sha('proof-limits.json'), 'Proof-limit binding mismatch')
        require(w['input_fingerprints']['build_limits'] == sha('limits.json'), 'Build-limit binding mismatch')
        require(limits['rss_group_limit_bytes'] <= 4 * 1024**3 and limits['per_process_address_space_limit_bytes'] <= 8 * 1024**3, 'Proof caps increased')
        require(limits['free_memory_floor_bytes'] == limits['free_disk_floor_bytes'] == 1024**3, 'Resource floors changed')
        require(w['resource_policies']['proof'] == limits, 'Wrong workload resource policy')
        require(not b['compiler_native_correctness_proved'] and not b['logic_checker_source_changed'], 'Incorrect compiler scope')
        require(not w['compiler_native_correctness_proved'] and not w['ffi_or_linux_proved'], 'Incorrect whole-native scope')
        require(w['core_theorem_profile'] == {'max_type_depth': 2, 'search_depth': 128, 'proof_files': 641,
                    'excluded_modules': [], 'only': None, 'sliced': False, 'trial': False, 'axioms_added': [], 'typing_depth': 128}, 'Wrong full-core scope')
        require(b['native_boundary_bytes_equal'], 'Native boundary equality absent')
        tools = {}
        for name, field in [('native-image', 'native_image_sha256'), ('generator-antt', 'generator_antt_sha256')]:
            tools[name] = sha(name)
            require(tools[name] == reuse.EXTRACTED_SHA[name] == b[field] == w['input_fingerprints']['native_tools'][name], 'Native tool binding mismatch')
        current_logic_command = data('proofs/baseline/logic.command.json')
        new_temp = Path(current_logic_command[0]).parent.parent
        require(new_temp.is_absolute(), 'Relative runtime root is not accepted')
        for key in ('helper', 'lifecycle', 'helper_proof', 'logic_hashes', 'logic_sources', 'core'):
            require(w['input_fingerprints'][key] == remap(prior_workload['input_fingerprints'][key], old_temp, new_temp, 'baseline'), 'Library/logic inputs differ from pinned producer: ' + key)
        intended = {key.replace('diagnostic/', arm + '/', 1): value
                    for arm in ('baseline', 'candidate') for key, value in prior_workload['generated_input_hashes'].items()}
        require(w['generated_input_hashes'] == intended, 'Wrong production/mutation input inventory')
        for key, value in intended.items():
            require(sha('proof-inputs/' + key) == value, 'Production/mutation bytes differ')
        result = {'scope': 'Read-only evidence audit of one matched engineering experiment',
                  'ci_run': a.run, 'ci_commit': a.commit, 'archive_sha256': a.sha256, 'archive_bytes': a.bytes,
                  'proof_limits': limits, 'source_parent': b['source_parent'], 'native_tools': tools,
                  'receipt_hashes': {n: sha(n) for n in ('build-receipt.json', 'workload-receipt.json', 'proof-limits.json')},
                  'auditor_sha256': self_before, 'producer_template_archive_sha256': reuse.ARCHIVE_SHA,
                  'variants': {}, 'compiler_native_correctness_proved': False, 'ffi_or_linux_proved': False,
                  'limitations': ['One baseline-first trial per arm, without repetitions.',
                                 'Budget-stopped runs do not measure completed peak memory or throughput.',
                                 'Marker/RSS observations can straddle boundaries and do not attribute allocations.',
                                 'Before/after receipts do not prove immutable execution or compiler equivalence.']}
        for arm in ('baseline', 'candidate'):
            row = w['variants'][arm]
            exact_steps(row)
            require(row['controls_passed'] and row['status'] in ('complete', 'controls_passed_full_core_incomplete'), 'Arm controls did not pass')
            compiler = sha('compiler-' + arm)
            require(compiler == b[arm + '_sha256'] == w['input_fingerprints']['compilers'][arm], 'Compiler byte binding mismatch')
            before, after = arm + '-reuse-before-link.json', arm + '-reuse-after-link.json'
            require(z.read(before) == z.read(after) and sha(before) == b['boundary_receipts'][arm], 'Image reuse receipt mismatch')
            require(w['input_fingerprints']['reuse_receipts'][before] == w['input_fingerprints']['reuse_receipts'][after] == sha(before), 'Workload boundary fingerprint mismatch')
            require(data(before)['source'] == b['sources'][arm] == w['input_fingerprints']['arm_sources'][arm], 'Arm source binding mismatch')
            boundary = data(before)
            require(boundary['regenerated'] == reuse.BOUNDARY, 'Wrong pinned native boundary')
            require(boundary['native_image_sha256'] == reuse.IMAGE_SHA and boundary['generator_antt_sha256'] == reuse.GENERATOR_SHA, 'Wrong tool in boundary receipt')
            require(boundary['producer_archive_sha256'] == reuse.ARCHIVE_SHA and boundary['producer_build_receipt_sha256'] == reuse.RECEIPT_SHA, 'Wrong boundary producer')
            require(boundary['source']['variant'] == arm and boundary['source']['source_parent'] == reuse.PARENT, 'Wrong boundary source arm')
            require(boundary['source']['changed_source_sha256'] == {path: value[arm + '_sha256'] for path, value in manifest['files'].items()}, 'Wrong source bytes in boundary')
            require(b['generated'][arm] == w['input_fingerprints']['generated_build_inputs'][arm], 'Generated source fingerprints differ')
            for path in reuse.GENERATED:
                require(sha('generated/' + arm + '/' + path + '/src/lib.rt') == b['generated'][arm][path], 'Generated module bytes differ')
            require(b['generated'][arm][reuse.GENERATED[0]] == reuse.BOUNDARY['abi_listings_sha256'] and b['generated'][arm][reuse.GENERATED[1]] == reuse.BOUNDARY['logic_hashes_source_sha256'], 'Generated ABI/logic differs from retained image')
            require(b['generated'][arm][reuse.GENERATED[2]] == boundary['compiler_source_stamp_sha256'], 'Generated source stamp receipt differs')
            own = new_temp / 'proof-kept-workloads' / arm
            logic = remap(templates['logic'][8:], old_temp, new_temp, arm) + ['--checked-logic', str(own / 'checked-logic')]
            steps = []
            for step in row['steps']:
                prefix = 'proofs/' + arm + '/' + step['name']
                m, command = data(prefix + '.metrics.json'), data(prefix + '.command.json')
                log = z.read(prefix + '.log').decode(errors='replace')
                markers = [line[len('[rattle-phase] '):] for line in log.splitlines() if line.startswith('[rattle-phase] ')]
                if step['name'] == 'complete_core_typing':
                    expected_command = [str(new_temp / 'proof-kept-artifacts' / ('compiler-' + arm)), 'typing', '--crate-name', 'core', '--library-crates', 'core', '--threads', '1', '--search-depth', '128', '--max-type-depth', '128', *logic, '--output', str(own / 'core.typing'), str(own / 'core.theorem')]
                else:
                    expected_command = remap(templates[step['name']], old_temp, new_temp, arm)
                require(command == expected_command, 'Command differs from the exact reviewed source/dependency template: ' + arm + '/' + step['name'])
                require(m == step['measurements'] and m['command'] == command, 'Raw metric/command differs')
                require(m['supervisor_sha256'] == final['measure.py'] and m['limits'] == limits, 'Supervisor/policy mismatch')
                require(not any(word.split('=', 1)[0] in FORBIDDEN for word in command), 'Weakening option')
                require(command[command.index('--threads') + 1] == '1', 'Nonserial proof command')
                require(sha(prefix + '.log') == step['log_sha256'] and markers == step['phase_markers'], 'Raw log binding mismatch')
                if step['name'].startswith('negative_'):
                    require(m['status'] == 'completed' and m['returncode'] == 1 and m['stop_reason'] is None, 'Negative was not normal rejection')
                    require(step['expected_rejection'] == NEGATIVES[step['name']], 'Wrong expected semantic goal')
                    require(step['expected_rejection'] in log and "has goals that its tactic doesn't prove" in log, 'Wrong semantic rejection')
                    require(markers == manifest['negative_theorem_markers'] and not step['output_sha256'], 'Wrong negative path/output')
                elif step['accepted_as_expected']:
                    require(m['status'] == 'completed' and m['returncode'] == 0, 'Accepted step did not complete')
                    if step['name'] in ('helper_theorem', 'complete_core_theorem'):
                        require(markers == manifest['positive_theorem_markers'], 'Wrong accepted theorem path')
                if step['name'] == 'complete_core_theorem':
                    require(command.count('--antt') == 641, 'Missing complete-core proof mappings')
                    mappings = [command[i + 1] for i, word in enumerate(command) if word == '--antt']
                    require(len(set(x.split('=', 1)[0] for x in mappings)) == 641, 'Duplicate module mappings')
                    require(command[command.index('--max-type-depth') + 1] == '2' and command[command.index('--search-depth') + 1] == '128', 'Wrong theorem depth')
                if step['name'] in ('helper_typing', 'complete_core_typing'):
                    require(command[command.index('--max-type-depth') + 1] == '128', 'Wrong typing depth')
                output_gate(z, arm, step, command, sha)
                for name, value in step.get('archived_outputs', {}).items():
                    require(sha(name) == value == step['output_sha256'][Path(name).name], 'Accepted object digest mismatch')
                steps.append({'name': step['name'], 'accepted_as_expected': step['accepted_as_expected'],
                              'status': m['status'], 'returncode': m['returncode'], 'seconds': m['seconds'],
                              'stop_reason': m['stop_reason'], 'stop_observation': m.get('stop_observation'),
                              'phase_markers': markers, 'sampled_peak_group_rss_bytes': m['sampled_peak_group_rss_bytes'],
                              'sampled_peak_group_as_bytes': m['sampled_peak_group_as_bytes'],
                              'archived_outputs': step.get('archived_outputs', {})})
            require(sum(x['name'].startswith('negative_') for x in steps) == 7, 'Missing semantic controls')
            complete = {x['name']: x['accepted_as_expected'] for x in steps if x['name'].startswith('complete_core_')}
            established = complete.get('complete_core_theorem') is True and complete.get('complete_core_typing') is True
            require(row['full_core_proved'] == established, 'Incorrect full-core verdict')
            result['variants'][arm] = {'compiler_sha256': compiler, 'controls_passed': True, 'full_core_proved': established, 'steps': steps}
        require(b['generated']['baseline'][reuse.GENERATED[2]] != b['generated']['candidate'][reuse.GENERATED[2]], 'Source stamps were not independently regenerated')
        result['full_core_established_for_both'] = all(x['full_core_proved'] for x in result['variants'].values())
        require(w['full_core_established_for_both'] == result['full_core_established_for_both'], 'Incorrect aggregate verdict')
        result['completion_ranking'] = [{'score': value, 'arms': [arm for arm, row in result['variants'].items() if int(row['full_core_proved']) == value]} for value in (1, 0) if any(int(x['full_core_proved']) == value for x in result['variants'].values())]
    require(a.archive.stat().st_size == a.bytes and file_sha(a.archive) == a.sha256, 'Analyzed archive changed before result publication')
    require(PRODUCER.stat().st_size == reuse.ARCHIVE_BYTES and file_sha(PRODUCER) == reuse.ARCHIVE_SHA, 'Pinned command-template archive changed')
    require({name: file_sha(PACKAGE / name) for name in local_before} == local_before and file_sha(Path(__file__)) == self_before, 'Auditor or local manifest changed')
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps({k: result[k] for k in ('ci_run', 'full_core_established_for_both', 'completion_ranking')}, indent=2))
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
