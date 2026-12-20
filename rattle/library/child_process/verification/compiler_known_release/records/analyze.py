#!/usr/bin/env python3
"""Audit one known-release candidate artifact without executing any compiler.

Recipe, retained producer, terminal run and artifact metadata are explicit inputs.
The audit checks their byte associations; it does not authenticate CI execution.
"""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys
from types import SimpleNamespace
import zipfile

sys.dont_write_bytecode = True
if sys.flags.optimize:
    raise RuntimeError('Optimized Python is not permitted')

FREEZE_SHA = '4c5f6dcee358a0324c33ec0880789654b81471b7b0c7b9a6e306ffa4d0188a93'
WORKFLOW = '.github/workflows/native-i5.yml'
GIB = 1024**3
SMALL_LIMIT = 32 * 1024**2
FORBIDDEN = {'--only', '--sliced', '--trial', '--unproved', '--unproved-module', '--axiom', '--no-callees'}
NEGATIVES = {'negative_gate': 'lifecycle-observation_gate', 'negative_clear': 'lifecycle-take_fd',
             'negative_wait': 'lifecycle-decode_wait', 'negative_exit': 'lifecycle-decode_wait',
             'negative_pid': 'lifecycle-spawn_errno', 'negative_stop': 'lifecycle-stop_errno',
             'negative_lost': 'lifecycle-lose_ownership'}
REQUIRED = ['logic', 'core_interface', 'core_contracts', 'helper_theorem', 'helper_typing', *NEGATIVES]
OBJECTS = {'helper_theorem': 'helpers.theorem', 'helper_typing': 'helpers.typing',
           'complete_core_theorem': 'core.theorem', 'complete_core_typing': 'core.typing'}
PROFILE = {'max_type_depth': 2, 'search_depth': 128, 'proof_files': 641,
           'excluded_modules': [], 'only': None, 'sliced': False, 'trial': False,
           'axioms_added': [], 'typing_depth': 128}


def require(value, message):
    if not value:
        raise RuntimeError(message)


def digest(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(1048576), b''):
        h.update(block)
    return h.hexdigest()


def file_sha(path):
    with Path(path).open('rb') as stream:
        return digest(stream)


def sha_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def hex_digest(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def read_small(path):
    path = Path(path)
    require(path.is_file() and path.stat().st_size <= SMALL_LIMIT, 'Missing or oversized small input')
    raw = path.read_bytes()
    require(len(raw) <= SMALL_LIMIT, 'Small input grew during read')
    return raw


def zip_names(z):
    names = z.namelist()
    require(len(names) == len(set(names)), 'Duplicate artifact member')
    for name in names:
        p = PurePosixPath(name)
        require(name and '\\' not in name and not p.is_absolute() and '..' not in p.parts,
                'Noncanonical artifact member')
    return set(names)


def small_member(z, name):
    require(z.getinfo(name).file_size <= SMALL_LIMIT, 'Oversized record: ' + name)
    raw = z.read(name)
    require(len(raw) <= SMALL_LIMIT, 'Record exceeds small-input bound: ' + name)
    return raw


def member_sha(z, name):
    with z.open(name) as stream:
        return digest(stream)


def data(z, name):
    return json.loads(small_member(z, name))


def load_recipe(recipe, workflow=None):
    """Parse pinned data only. No recipe Python is imported or executed."""
    recipe = Path(recipe).resolve(strict=True)
    raw = read_small(recipe / 'FINAL-HASHES.json')
    require(sha_bytes(raw) == FREEZE_SHA, 'Wrong reviewed recipe freeze')
    final = json.loads(raw)
    paths = {'FINAL-HASHES.json': recipe / 'FINAL-HASHES.json'}
    before = {'FINAL-HASHES.json': FREEZE_SHA}
    for name, expected in final.items():
        require(Path(name).name == name and hex_digest(expected), 'Malformed recipe freeze')
        path = Path(workflow).resolve(strict=True) if name == 'native-i5.yml' and workflow else recipe / name
        require(file_sha(path) == expected, 'Reviewed recipe changed: ' + name)
        paths[name], before[name] = path, expected
    constants = {}
    tree = ast.parse(read_small(recipe / 'reuse.py'))
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name.isupper():
                constants[name] = ast.literal_eval(node.value)
    needed = {'PARENT', 'ARCHIVE_SHA', 'ARCHIVE_BYTES', 'RECEIPT_SHA', 'OLD_RECEIPT_SHA',
              'GENERATOR_SHA', 'IMAGE_SHA', 'SEED_SHA', 'MANIFEST_SHA', 'PHASE_PATCH_SHA',
              'RELEASE_PATCH_SHA', 'KNOWN_PATCH_SHA', 'REFERENCE_COMPILER_SHA',
              'REFERENCE_WORKLOAD_SHA', 'REFERENCE_MANIFEST_SHA', 'REFERENCE_STAMP_SHA',
              'GENERATED', 'MEMBERS', 'EXTRACTED_SHA', 'BOUNDARY'}
    require(needed <= constants.keys(), 'Missing reviewed recipe constants')
    pins = SimpleNamespace(**constants)
    manifest_raw = read_small(recipe / 'source-manifest.json')
    require(sha_bytes(manifest_raw) == pins.MANIFEST_SHA, 'Unpinned source manifest')
    return final, json.loads(manifest_raw), pins, paths, before


def remap(value, old_temp, new_temp):
    pairs = [('proof-kept-artifacts/compiler-candidate', 'proof-known-artifacts/compiler-candidate'),
             ('proof-kept-workloads/candidate', 'proof-known-workloads/candidate'),
             ('proof-kept-workloads/shared', 'proof-known-workloads/shared'),
             ('proof-kept-baseline', 'proof-known-source')]
    if isinstance(value, str):
        for old, new in pairs:
            value = value.replace(str(old_temp / old), str(new_temp / new))
        return value
    if isinstance(value, dict):
        return {remap(k, old_temp, new_temp): remap(v, old_temp, new_temp) for k, v in value.items()}
    if isinstance(value, list):
        return [remap(v, old_temp, new_temp) for v in value]
    return value


def exact_steps(row):
    require(isinstance(row.get('steps'), list), 'Missing step list')
    names = [x['name'] for x in row['steps']]
    expected = [*REQUIRED, 'complete_core_theorem']
    require(names[:len(expected)] == expected and len(names) in (len(expected), len(expected) + 1),
            'Missing, duplicate or reordered steps')
    require(all(type(x.get('accepted_as_expected')) is bool for x in row['steps']), 'Nonboolean acceptance flag')
    accepted = row['steps'][len(expected) - 1]['accepted_as_expected']
    require(names == expected + (['complete_core_typing'] if accepted else []),
            'Typing must follow exactly an accepted complete theorem')
    require(all(x['accepted_as_expected'] is True for x in row['steps'][:len(REQUIRED)]),
            'A required control was not accepted as expected')


def output_gate(z, step, command):
    name = step['name']
    require(command.count('--output') == 1, 'Ambiguous output option')
    output = command[command.index('--output') + 1]
    if name in NEGATIVES:
        require(step['output_sha256'] == {} and not step.get('archived_outputs'),
                'Rejected theorem has accepted outputs')
    elif name in OBJECTS and step['accepted_as_expected'] is True:
        filename = OBJECTS[name]
        member = 'proofs/candidate/accepted/' + name + '/' + filename
        require(Path(output).name == filename, 'Accepted output path has wrong filename')
        require(set(step['output_sha256']) == {filename} and set(step.get('archived_outputs', {})) == {member},
                'Accepted theorem/typing object missing or ambiguous')
        require(z.getinfo(member).file_size > 0, 'Empty accepted object')
        require(member_sha(z, member) == step['output_sha256'][filename] == step['archived_outputs'][member],
                'Accepted object digest mismatch')
    elif name in ('core_interface', 'core_contracts'):
        expected = {'core.rti', 'core.rtc'} if name == 'core_interface' else {
            'core.contracts', 'core.contracts.below', 'core.contracts.layouts', 'core.contracts.records'}
        require(set(step['output_sha256']) == expected, 'Preparation output receipt missing')
        require(all(hex_digest(x) for x in step['output_sha256'].values()), 'Invalid preparation digest')


def identity_gate(run, artifact, run_id, commit, archive_sha, archive_bytes):
    require(type(run_id) is int and run_id > 0 and re.fullmatch(r'[0-9a-f]{40}', commit),
            'Malformed requested run identity')
    require(run.get('id') == run_id and run.get('head_sha') == commit and run.get('path') == WORKFLOW,
            'Terminal run belongs to another run, revision or workflow')
    require(run.get('status') == 'completed' and run.get('conclusion') in {
        'success', 'failure', 'cancelled', 'timed_out', 'neutral', 'skipped',
        'action_required', 'startup_failure', 'stale'}, 'Run is not terminal')
    require(type(artifact.get('id')) is int and artifact['id'] > 0,
            'Missing artifact identity')
    require(artifact.get('name') == 'proof-known-release-' + str(run_id)
            and artifact.get('workflow_run', {}).get('id') == run_id
            and artifact['workflow_run'].get('head_sha') == commit,
            'Artifact belongs to another run or recipe revision')
    require(artifact.get('size_in_bytes') == archive_bytes
            and artifact.get('digest') == 'sha256:' + archive_sha,
            'Artifact metadata does not bind the supplied archive')


def policy_gate(build, proof):
    require(type(build.get('rss_group_limit_bytes')) is int and 0 < build['rss_group_limit_bytes'] <= 12 * GIB,
            'Invalid build RSS policy')
    require(build.get('per_process_address_space_limit_bytes') == 32 * GIB,
            'Build address-space policy changed')
    require(build.get('free_memory_floor_bytes') == build.get('free_disk_floor_bytes') == GIB
            and build.get('poll_seconds') == 0.05, 'Build floors or sample period changed')
    expected = dict(build)
    expected.update(rss_group_limit_bytes=min(build['rss_group_limit_bytes'], 4 * GIB),
                    per_process_address_space_limit_bytes=8 * GIB,
                    free_memory_floor_bytes=GIB, free_disk_floor_bytes=GIB)
    require(proof == expected, 'Proof policy is not the exact bounded build-policy derivation')


def producer_context(producer, pins, manifest):
    producer = Path(producer)
    require(producer.stat().st_size == pins.ARCHIVE_BYTES and file_sha(producer) == pins.ARCHIVE_SHA,
            'Wrong retained producer archive')
    with zipfile.ZipFile(producer) as z:
        zip_names(z)
        actual = {name: member_sha(z, member) for member, name in pins.MEMBERS.items()}
        require(actual == pins.EXTRACTED_SHA, 'Producer payload hashes differ')
        build, work = data(z, 'build-receipt.json'), data(z, 'workload-receipt.json')
        source = data(z, 'source-manifest.json')
        require(build['source_parent'] == pins.PARENT and build['candidate_sha256'] == pins.REFERENCE_COMPILER_SHA,
                'Wrong historical source/compiler identity')
        require(build['source_changes'] == source['files'], 'Historical source metadata mismatch')
        require({p: r['candidate_sha256'] for p, r in source['files'].items()} ==
                {p: r['reference_sha256'] for p, r in manifest['files'].items()}, 'Wrong historical source for new delta')
        require(work['status'] == 'completed' and work['inputs_unchanged'] is True,
                'Historical experiment binding did not complete')
        require(work['input_fingerprints']['build_receipt'] == pins.RECEIPT_SHA
                and work['input_fingerprints']['compilers']['candidate'] == pins.REFERENCE_COMPILER_SHA,
                'Historical build/byte binding mismatch')
        row = work['variants']['candidate']
        exact_steps(row)
        require(row['controls_passed'] is True and row['full_core_proved'] is False,
                'Historical reference was relabelled')
        full = row['steps'][-1]
        metrics = data(z, 'proofs/candidate/complete_core_theorem.metrics.json')
        require(full['accepted_as_expected'] is False and metrics == full['measurements']
                and metrics['status'] == 'stopped' and metrics['stop_reason'] == 'rss_limit'
                and metrics['stop_observation']['phase'] == 'project:facade-check', 'Historical stop differs')
        historical = {'role': 'Historical failed reference only; neither rebuilt nor rerun in this experiment',
                      'archive_sha256': pins.ARCHIVE_SHA, 'build_receipt_sha256': pins.RECEIPT_SHA,
                      'workload_receipt_sha256': pins.REFERENCE_WORKLOAD_SHA, 'compiler_sha256': pins.REFERENCE_COMPILER_SHA,
                      'source_stamp_sha256': pins.REFERENCE_STAMP_SHA, 'controls_passed_in_prior_run': True,
                      'full_core_proved_in_prior_run': False, 'prior_stop_observation': metrics['stop_observation'],
                      'no_cross_run_performance_superiority_claim': True}
        templates = {name: data(z, 'proofs/candidate/' + name + '.command.json')
                     for name in [*REQUIRED, 'complete_core_theorem']}
    old_temp = Path(templates['logic'][0]).parent.parent
    require(old_temp.is_absolute() and templates['logic'][:8] == [
        str(old_temp / 'proof-kept-artifacts/compiler-candidate'), 'logic', '--crate-name', 'child_lifecycle',
        '--threads', '1', '--output', str(old_temp / 'proof-kept-workloads/candidate/checked-logic')],
        'Unexpected pinned producer command shape')
    require(all(x[0] == templates['logic'][0] for x in templates.values()), 'Mixed historical compiler commands')
    return {'build': build, 'workload': work, 'templates': templates, 'old_temp': old_temp, 'historical': historical}


def expected_command(context, name, new_temp):
    if name != 'complete_core_typing':
        return remap(context['templates'][name], context['old_temp'], new_temp)
    own = new_temp / 'proof-known-workloads/candidate'
    logic = remap(context['templates']['logic'][8:], context['old_temp'], new_temp)
    logic += ['--checked-logic', str(own / 'checked-logic')]
    return [str(new_temp / 'proof-known-artifacts/compiler-candidate'), 'typing', '--crate-name', 'core',
            '--library-crates', 'core', '--threads', '1', '--search-depth', '128', '--max-type-depth', '128',
            *logic, '--output', str(own / 'core.typing'), str(own / 'core.theorem')]


def command_gate(command, expected, name):
    require(command == expected, 'Command differs from the exact reviewed source/dependency template: ' + name)
    require(not any(word.split('=', 1)[0] in FORBIDDEN for word in command), 'Weakening option')
    require(command.count('--threads') == 1 and command[command.index('--threads') + 1] == '1', 'Nonserial proof command')
    if name == 'complete_core_theorem':
        mappings = [command[i + 1] for i, word in enumerate(command) if word == '--antt']
        require(len(mappings) == 641 and len({x.split('=', 1)[0] for x in mappings}) == 641,
                'Missing or duplicate complete-core proof mappings')
        require(command[command.index('--max-type-depth') + 1] == '2'
                and command[command.index('--search-depth') + 1] == '128', 'Wrong theorem depth')
    if name in ('helper_typing', 'complete_core_typing'):
        require(command[command.index('--max-type-depth') + 1] == '128', 'Wrong typing depth')


def step_outcome_gate(step, metrics, log, manifest):
    name = step['name']
    markers = [line[len('[rattle-phase] '):] for line in log.splitlines() if line.startswith('[rattle-phase] ')]
    require(markers == step['phase_markers'], 'Raw phase markers differ')
    require(step['last_observed_phase'] == metrics.get('last_observed_phase')
            and step['post_cleanup_log_phase'] == metrics.get('post_cleanup_log_phase')
            and step['stop_observation'] == metrics.get('stop_observation'), 'Copied phase/stop fields differ')
    require(all(label in manifest['positive_theorem_markers'] for label in markers), 'Unrecognized source phase marker')
    if markers:
        require(metrics.get('post_cleanup_log_phase') == markers[-1], 'Supervisor phase tail differs from raw log')
    if name in NEGATIVES:
        require(metrics['status'] == 'completed' and metrics['returncode'] == 1 and metrics['stop_reason'] is None,
                'Negative was not normal rejection')
        require(step['expected_rejection'] == NEGATIVES[name] and NEGATIVES[name] in log
                and "has goals that its tactic doesn't prove" in log, 'Wrong semantic rejection')
        require(markers == manifest['negative_theorem_markers'], 'Wrong negative marker path')
    elif step['accepted_as_expected'] is True:
        require(step['expected_rejection'] is None and metrics['status'] == 'completed'
                and metrics['returncode'] == 0 and metrics['stop_reason'] is None, 'Accepted step did not complete normally')
        if name in ('helper_theorem', 'complete_core_theorem'):
            require(markers == manifest['positive_theorem_markers'], 'Wrong accepted theorem path')
    else:
        require(name in ('complete_core_theorem', 'complete_core_typing')
                and metrics['status'] in ('completed', 'stopped', 'failed'), 'Unexpected unaccepted step')
        require(not step.get('archived_outputs'), 'Unaccepted step has accepted object metadata')
    return markers


def archived_source_gate(z, pins):
    for name, expected in {'source-manifest.json': pins.MANIFEST_SHA,
                           'phase-markers.patch': pins.PHASE_PATCH_SHA,
                           'release-kept.patch': pins.RELEASE_PATCH_SHA,
                           'known-release.patch': pins.KNOWN_PATCH_SHA}.items():
        require(member_sha(z, name) == expected, 'Archived source record differs: ' + name)


def audit_artifact(z, final, manifest, pins, context):
    zip_names(z)
    archived_source_gate(z, pins)
    b, w = data(z, 'build-receipt.json'), data(z, 'workload-receipt.json')
    limits, build_limits = data(z, 'proof-limits.json'), data(z, 'limits.json')
    policy_gate(build_limits, limits)
    require(w['status'] == 'completed' and w['inputs_unchanged'] is True, 'Workload provenance did not complete')
    require(w['order'] == ['candidate'] and set(w['variants']) == {'candidate'}, 'Expected exactly one fresh candidate')
    require(b['status'] == 'built_not_yet_proof_validated' and b['source_parent'] == manifest['source_parent'] == pins.PARENT,
            'Wrong build state/source parent')
    require(b['source_changes'] == manifest['files'], 'Wrong source delta')
    for key, value in {'seed_sha256': pins.SEED_SHA, 'producer_archive_sha256': pins.ARCHIVE_SHA,
                       'producer_build_receipt_sha256': pins.RECEIPT_SHA, 'generator_antt_sha256': pins.GENERATOR_SHA,
                       'native_image_sha256': pins.IMAGE_SHA, 'source_manifest_sha256': pins.MANIFEST_SHA,
                       'phase_patch_sha256': pins.PHASE_PATCH_SHA, 'release_patch_sha256': pins.RELEASE_PATCH_SHA,
                       'known_patch_sha256': pins.KNOWN_PATCH_SHA, 'reference_compiler_sha256': pins.REFERENCE_COMPILER_SHA}.items():
        require(b.get(key) == value, 'Wrong pinned build metadata: ' + key)
    require(b['historical_reference'] == w['historical_reference'] == context['historical'], 'Historical reference changed')
    for name in ('producer-build-receipt.json', 'original-build-receipt.json', 'reference-workload-receipt.json',
                 'reference-source-manifest.json', 'reference-source-stamp.rt'):
        require(member_sha(z, name) == pins.EXTRACTED_SHA[name], 'Archived historical input differs: ' + name)
    require(data(z, 'extraction.json') == {'archive_sha256': pins.ARCHIVE_SHA, 'archive_bytes': pins.ARCHIVE_BYTES,
                                        'extracted': pins.EXTRACTED_SHA}, 'Wrong producer extraction record')
    expected_scripts = {name: value for name, value in final.items() if name != 'native-i5.yml'}
    expected_scripts['FINAL-HASHES.json'] = FREEZE_SHA
    fp = w['input_fingerprints']
    require(b['script_hashes'] == expected_scripts == fp['scripts'], 'Recipe identity mismatch')
    require(b['profile_sha256'] == context['build']['profile_sha256'], 'Compiler build profile differs')
    require(member_sha(z, 'build-inputs-before.json') == b['build_inputs_before_sha256'], 'Initial build snapshot differs')
    initial = data(z, 'build-inputs-before.json')
    require(initial['scripts'] == expected_scripts and initial['seed_sha256'] == pins.SEED_SHA
            and initial['producer_archive_sha256'] == pins.ARCHIVE_SHA, 'Initial build binding mismatch')
    require(initial['profile_sha256'] == {'candidate': context['build']['profile_sha256']}
            and initial['build_limits_sha256'] == member_sha(z, 'limits.json'), 'Initial profile or limits differ')
    for field, member in [('build_receipt', 'build-receipt.json'), ('proof_limits', 'proof-limits.json'),
                          ('build_limits', 'limits.json')]:
        require(fp[field] == member_sha(z, member), 'Workload input binding differs: ' + field)
    require(w['resource_policies'] == {'build': build_limits, 'proof': limits}, 'Wrong workload resource policy')
    require(b['compiler_native_correctness_proved'] is False and b['logic_checker_source_changed'] is False
            and w['compiler_native_correctness_proved'] is False and w['ffi_or_linux_proved'] is False,
            'Incorrect compiler/whole-native scope')
    require(w['core_theorem_profile'] == PROFILE and b['native_boundary_bytes_equal'] is True, 'Wrong core or native scope')
    tools = {}
    for name, field in [('native-image', 'native_image_sha256'), ('generator-antt', 'generator_antt_sha256')]:
        tools[name] = member_sha(z, name)
        require(tools[name] == pins.EXTRACTED_SHA[name] == b[field] == fp['native_tools'][name], 'Native tool binding mismatch')
    current_logic = data(z, 'proofs/candidate/logic.command.json')
    new_temp = Path(current_logic[0]).parent.parent
    require(new_temp.is_absolute(), 'Relative runtime root is not accepted')
    for key in ('helper', 'lifecycle', 'helper_proof', 'logic_hashes', 'logic_sources', 'core'):
        require(fp[key] == remap(context['workload']['input_fingerprints'][key], context['old_temp'], new_temp),
                'Library/logic inputs differ from pinned producer: ' + key)
    intended = {key: value for key, value in context['workload']['generated_input_hashes'].items()
                if key.startswith('candidate/')}
    require(len(intended) == 16 and w['generated_input_hashes'] == intended, 'Wrong production/mutation input inventory')
    for key, value in intended.items():
        require(member_sha(z, 'proof-inputs/' + key) == value, 'Production/mutation bytes differ')
    row = w['variants']['candidate']
    exact_steps(row)
    require(row['controls_passed'] is True, 'Candidate controls did not pass')
    compiler = member_sha(z, 'compiler-candidate')
    require(compiler == b['candidate_sha256'] == fp['compilers']['candidate']
            and set(fp['compilers']) == {'candidate'} and compiler != pins.REFERENCE_COMPILER_SHA,
            'New compiler byte binding mismatch')
    require(set(b['sources']) == set(fp['arm_sources']) == {'candidate'}, 'Wrong source-arm inventory')
    before, after = 'candidate-reuse-before-link.json', 'candidate-reuse-after-link.json'
    require(small_member(z, before) == small_member(z, after) and member_sha(z, before) == b['boundary_receipts']['candidate'],
            'Image reuse receipt mismatch')
    require(fp['reuse_receipts'] == {before: member_sha(z, before), after: member_sha(z, before)},
            'Workload boundary fingerprint mismatch')
    boundary = data(z, before)
    require(boundary['source'] == b['sources']['candidate'] == fp['arm_sources']['candidate'], 'Candidate source binding mismatch')
    source = boundary['source']
    require(source['variant'] == 'candidate' and source['source_parent'] == pins.PARENT
            and source['source_tree'] == context['build']['sources']['candidate']['source_tree'], 'Wrong candidate source tree')
    require(source['changed_source_sha256'] == {path: value['candidate_sha256'] for path, value in manifest['files'].items()},
            'Wrong source bytes in boundary')
    require(boundary['regenerated'] == pins.BOUNDARY and boundary['historical_reference'] == context['historical'],
            'Wrong native boundary or historical association')
    require(boundary['native_image_sha256'] == pins.IMAGE_SHA and boundary['generator_antt_sha256'] == pins.GENERATOR_SHA
            and boundary['producer_archive_sha256'] == pins.ARCHIVE_SHA
            and boundary['producer_build_receipt_sha256'] == pins.RECEIPT_SHA, 'Wrong native boundary producer/tools')
    generated = b['generated']['candidate']
    require(set(b['generated']) == {'candidate'} and fp['generated_build_inputs'] == {'candidate': generated},
            'Generated source fingerprints differ')
    require(set(generated) == set(pins.GENERATED), 'Generated module inventory differs')
    for path in pins.GENERATED:
        require(member_sha(z, 'generated/candidate/' + path + '/src/lib.rt') == generated[path], 'Generated module bytes differ')
    require(generated[pins.GENERATED[0]] == pins.BOUNDARY['abi_listings_sha256']
            and generated[pins.GENERATED[1]] == pins.BOUNDARY['logic_hashes_source_sha256'],
            'Generated ABI/logic differs from retained image')
    require(generated[pins.GENERATED[2]] == boundary['compiler_source_stamp_sha256']
            and generated[pins.GENERATED[2]] != pins.REFERENCE_STAMP_SHA, 'Source stamp was not independently regenerated')
    steps = []
    accepted_members = set()
    for step in row['steps']:
        name = step['name']
        prefix = 'proofs/candidate/' + name
        metrics, command = data(z, prefix + '.metrics.json'), data(z, prefix + '.command.json')
        log = small_member(z, prefix + '.log').decode(errors='replace')
        command_gate(command, expected_command(context, name, new_temp), name)
        require(metrics == step['measurements'] and metrics['command'] == command, 'Raw metric/command differs')
        require(metrics['supervisor_sha256'] == final['measure.py'] and metrics['limits'] == limits, 'Supervisor/policy mismatch')
        require(member_sha(z, prefix + '.log') == step['log_sha256'], 'Raw log binding mismatch')
        markers = step_outcome_gate(step, metrics, log, manifest)
        output_gate(z, step, command)
        accepted_members.update(step.get('archived_outputs', {}))
        steps.append({'name': name, 'accepted_as_expected': step['accepted_as_expected'],
                      'status': metrics['status'], 'returncode': metrics['returncode'], 'seconds': metrics['seconds'],
                      'stop_reason': metrics['stop_reason'], 'stop_observation': metrics.get('stop_observation'),
                      'phase_markers': markers, 'sampled_peak_group_rss_bytes': metrics['sampled_peak_group_rss_bytes'],
                      'sampled_peak_group_as_bytes': metrics['sampled_peak_group_as_bytes'],
                      'archived_outputs': step.get('archived_outputs', {})})
    actual_objects = {n for n in z.namelist() if n.startswith('proofs/candidate/accepted/') and not n.endswith('/')}
    require(actual_objects == accepted_members, 'Accepted object inventory differs from exact step records')
    completion = {x['name']: x['accepted_as_expected'] for x in steps if x['name'].startswith('complete_core_')}
    established = completion.get('complete_core_theorem') is True and completion.get('complete_core_typing') is True
    require(row['full_core_proved'] is established and w['full_core_established'] is established, 'Incorrect full-core verdict')
    require(row['status'] == ('complete' if established else 'controls_passed_full_core_incomplete'), 'Incorrect candidate completion status')
    ranking_rows = [{'name': 'current_candidate', 'completion_score': int(established), 'historical': False},
                    {'name': 'historical_reference', 'completion_score': 0, 'historical': True}]
    ranking_rows.sort(key=lambda x: -x['completion_score'])
    return {'status': 'evidence_bindings_accepted', 'scope': 'One fresh candidate; retained reference is historical only',
            'source_parent': pins.PARENT, 'proof_limits': limits, 'native_tools': tools,
            'receipt_hashes': {n: member_sha(z, n) for n in ('build-receipt.json', 'workload-receipt.json', 'proof-limits.json')},
            'historical_reference': context['historical'], 'candidate': {'compiler_sha256': compiler,
                'controls_passed': True, 'semantic_negative_controls': 7, 'full_core_proved': established, 'steps': steps},
            'full_core_established': established, 'completion_ranking': ranking_rows,
            'ranking_scope': 'Completion only: 1 requires theorem plus typing; 0 is incomplete. No cross-run performance ranking.',
            'compiler_native_correctness_proved': False, 'ffi_or_linux_proved': False,
            'limitations': ['The caller supplies trusted terminal/API records; this is not authenticated execution.',
                            'A successful ordinary build is not a compiler/destructor-contract theorem.',
                            'Budget stops do not measure completed peak memory or throughput.',
                            'Source markers and sampled RSS can straddle boundaries and do not attribute allocations.',
                            'Before/after hashes detect persistent changes, not arbitrary restored changes.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--recipe', required=True, type=Path)
    parser.add_argument('--workflow', type=Path, help='Explicit frozen workflow if stored outside the recipe directory')
    parser.add_argument('--producer', required=True, type=Path)
    parser.add_argument('--run-record', required=True, type=Path)
    parser.add_argument('--artifact-record', required=True, type=Path)
    parser.add_argument('--sha256', required=True)
    parser.add_argument('--bytes', required=True, type=int)
    parser.add_argument('--run', required=True, type=int)
    parser.add_argument('--commit', required=True)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    require(not args.output.exists() and not args.output.is_symlink(), 'Refusing to replace a previous analysis')
    require(hex_digest(args.sha256) and type(args.bytes) is int and args.bytes > 0, 'Invalid archive identity')
    self_before = file_sha(Path(__file__))
    final, manifest, pins, local_paths, local_before = load_recipe(args.recipe, args.workflow)
    identities = {name: read_small(path) for name, path in [('run', args.run_record), ('artifact', args.artifact_record)]}
    identity_gate(json.loads(identities['run']), json.loads(identities['artifact']),
                  args.run, args.commit, args.sha256, args.bytes)
    require(args.archive.stat().st_size == args.bytes and file_sha(args.archive) == args.sha256, 'Archive size or digest mismatch')
    context = producer_context(args.producer, pins, manifest)
    with zipfile.ZipFile(args.archive) as z:
        result = audit_artifact(z, final, manifest, pins, context)
    result.update(ci_run=args.run, ci_commit=args.commit, archive_sha256=args.sha256, archive_bytes=args.bytes,
                  auditor_sha256=self_before, recipe_freeze_sha256=FREEZE_SHA,
                  producer_template_archive_sha256=pins.ARCHIVE_SHA,
                  identity_record_sha256={name: sha_bytes(raw) for name, raw in identities.items()})
    require(args.archive.stat().st_size == args.bytes and file_sha(args.archive) == args.sha256,
            'Analyzed archive changed before result publication')
    require(args.producer.stat().st_size == pins.ARCHIVE_BYTES and file_sha(args.producer) == pins.ARCHIVE_SHA,
            'Pinned command-template archive changed')
    require({name: file_sha(path) for name, path in local_paths.items()} == local_before
            and file_sha(Path(__file__)) == self_before, 'Auditor or local recipe changed')
    require(read_small(args.run_record) == identities['run'] and read_small(args.artifact_record) == identities['artifact'],
            'Run/artifact identity changed')
    result['inputs_unchanged_after_audit'] = True
    args.output.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(result, indent=2) + '\n').encode()
    with args.output.open('xb') as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    require(args.output.read_bytes() == raw, 'Analysis output readback differs')
    print(json.dumps({k: result[k] for k in ('ci_run', 'full_core_established', 'completion_ranking')}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
