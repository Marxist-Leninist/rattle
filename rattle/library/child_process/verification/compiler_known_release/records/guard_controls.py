#!/usr/bin/env python3
"""Small admission controls for analyze.py; never runs a compiler or proof."""
import argparse
import copy
import importlib.util
import io
import json
from pathlib import Path
import sys
import zipfile

sys.dont_write_bytecode = True
if sys.flags.optimize:
    raise RuntimeError('Optimized Python is not permitted')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--recipe', required=True, type=Path)
    p.add_argument('--producer', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    if a.output.exists():
        raise RuntimeError('Refusing to replace prior control evidence')
    path = Path(__file__).with_name('analyze.py')
    spec = importlib.util.spec_from_file_location('known_release_auditor', path)
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    before = audit.file_sha(path)
    final, manifest, pins, paths, recipe_before = audit.load_recipe(a.recipe)
    context = audit.producer_context(a.producer, pins, manifest)
    controls = [{'name': 'actual_pinned_recipe_and_producer_payloads', 'passed': True}]

    def accept(name, action):
        action()
        controls.append({'name': name, 'passed': True})

    def reject(name, action, diagnostic):
        try:
            action()
        except RuntimeError as error:
            audit.require(diagnostic in str(error), 'Unexpected rejection diagnostic: ' + str(error))
            controls.append({'name': name, 'passed': True, 'observed_rejection': str(error)})
        else:
            raise RuntimeError('Invalid evidence accepted: ' + name)

    source_names = ('source-manifest.json', 'phase-markers.patch', 'release-kept.patch', 'known-release.patch')
    for changed in (None, *source_names):
        container = io.BytesIO()
        with zipfile.ZipFile(container, 'w') as stub:
            for name in source_names:
                raw = (a.recipe / name).read_bytes()
                stub.writestr(name, raw + (b'\n' if name == changed else b''))
        container.seek(0)
        with zipfile.ZipFile(container) as stub:
            if changed is None:
                accept('actual_recipe_bytes_in_source_record_container', lambda: audit.archived_source_gate(stub, pins))
            else:
                reject('reject_changed_archived_' + changed, lambda: audit.archived_source_gate(stub, pins),
                       'Archived source record differs: ' + changed)
    row = context['workload']['variants']['candidate']
    accept('actual_ordered_thirteen_stage_inventory', lambda: audit.exact_steps(row))
    bad = copy.deepcopy(row)
    bad['steps'][6] = copy.deepcopy(bad['steps'][5])
    reject('reject_duplicate_semantic_control', lambda: audit.exact_steps(bad), 'Missing, duplicate or reordered')
    bad = copy.deepcopy(row)
    bad['steps'].pop(4)
    reject('reject_missing_helper_typing', lambda: audit.exact_steps(bad), 'Missing, duplicate or reordered')
    bad = copy.deepcopy(row)
    bad['steps'][5]['accepted_as_expected'] = False
    reject('reject_failed_required_control', lambda: audit.exact_steps(bad), 'required control')
    bad = copy.deepcopy(row)
    bad['steps'][-1]['accepted_as_expected'] = True
    reject('reject_full_acceptance_without_typing', lambda: audit.exact_steps(bad), 'Typing must follow')
    with zipfile.ZipFile(a.producer) as z:
        helper = copy.deepcopy(next(x for x in row['steps'] if x['name'] == 'helper_theorem'))
        command = context['templates']['helper_theorem']
        accept('actual_nonempty_accepted_helper_object', lambda: audit.output_gate(z, helper, command))
        bad = copy.deepcopy(helper)
        bad['archived_outputs'] = {}
        reject('reject_missing_accepted_object_record', lambda: audit.output_gate(z, bad, command), 'missing or ambiguous')
        member = 'proofs/candidate/accepted/helper_theorem/helpers.theorem'
        empty = io.BytesIO()
        with zipfile.ZipFile(empty, 'w') as stub:
            stub.writestr(member, b'')
        empty.seek(0)
        bad = copy.deepcopy(helper)
        bad['output_sha256'] = {'helpers.theorem': audit.sha_bytes(b'')}
        bad['archived_outputs'] = {member: audit.sha_bytes(b'')}
        with zipfile.ZipFile(empty) as stub:
            reject('reject_self_consistent_empty_object', lambda: audit.output_gate(stub, bad, command), 'Empty accepted object')
        bad = copy.deepcopy(row['steps'][-1])
        bad['accepted_as_expected'] = True
        bad['output_sha256'] = {}
        bad['archived_outputs'] = {}
        reject('reject_vacuous_full_theorem_object', lambda: audit.output_gate(
            z, bad, context['templates']['complete_core_theorem']), 'missing or ambiguous')
        neg = copy.deepcopy(next(x for x in row['steps'] if x['name'] == 'negative_gate'))
        metrics = copy.deepcopy(neg['measurements'])
        log = audit.small_member(z, 'proofs/candidate/negative_gate.log').decode()
        accept('actual_semantic_negative_diagnostic', lambda: audit.step_outcome_gate(neg, metrics, log, manifest))
        stopped = copy.deepcopy(metrics)
        stopped.update(status='stopped', returncode=-15, stop_reason='rss_limit')
        reject('reject_resource_stop_as_semantic_negative', lambda: audit.step_outcome_gate(
            neg, stopped, log, manifest), 'Negative was not normal rejection')
        wrong = copy.deepcopy(neg)
        wrong['expected_rejection'] = 'some-other-goal'
        reject('reject_wrong_semantic_goal', lambda: audit.step_outcome_gate(
            wrong, metrics, log, manifest), 'Wrong semantic rejection')
        build_limits, proof_limits = audit.data(z, 'limits.json'), audit.data(z, 'proof-limits.json')
    new_temp = Path('/synthetic/relocated-run')
    command = audit.expected_command(context, 'complete_core_theorem', new_temp)
    accept('exact_remapped_641_file_command', lambda: audit.command_gate(command, command, 'complete_core_theorem'))
    wrong = list(command)
    wrong[0] = str(new_temp / 'historical/compiler-candidate')
    reject('reject_historical_compiler_as_new_command', lambda: audit.command_gate(
        wrong, command, 'complete_core_theorem'), 'exact reviewed source/dependency template')
    wrong = list(command)
    indices = [i + 1 for i, x in enumerate(wrong) if x == '--antt']
    wrong[indices[1]] = wrong[indices[0]]
    reject('reject_duplicate_core_mapping', lambda: audit.command_gate(
        wrong, command, 'complete_core_theorem'), 'exact reviewed source/dependency template')
    accept('actual_bounded_resource_policy', lambda: audit.policy_gate(build_limits, proof_limits))
    wrong = dict(proof_limits, free_disk_floor_bytes=0)
    reject('reject_weakened_disk_floor', lambda: audit.policy_gate(build_limits, wrong), 'bounded build-policy derivation')
    # These are explicitly synthetic metadata fixtures, not a new CI observation.
    run = {'id': 123, 'head_sha': '1' * 40, 'path': audit.WORKFLOW, 'status': 'completed', 'conclusion': 'success'}
    artifact = {'id': 456, 'name': 'proof-known-release-123', 'size_in_bytes': 100,
                'digest': 'sha256:' + '2' * 64, 'workflow_run': {'id': 123, 'head_sha': '1' * 40}}
    accept('synthetic_consistent_run_identity', lambda: audit.identity_gate(run, artifact, 123, '1' * 40, '2' * 64, 100))
    wrong = copy.deepcopy(artifact)
    wrong['workflow_run']['id'] = 124
    reject('reject_artifact_from_another_run', lambda: audit.identity_gate(
        run, wrong, 123, '1' * 40, '2' * 64, 100), 'Artifact belongs to another')
    wrong = copy.deepcopy(artifact)
    wrong['digest'] = 'sha256:' + '3' * 64
    reject('reject_archive_digest_identity_mismatch', lambda: audit.identity_gate(
        run, wrong, 123, '1' * 40, '2' * 64, 100), 'does not bind')
    audit.require(audit.file_sha(path) == before, 'Auditor changed during controls')
    audit.require({name: audit.file_sha(p) for name, p in paths.items()} == recipe_before,
                  'Recipe changed during controls')
    audit.require(a.producer.stat().st_size == pins.ARCHIVE_BYTES and audit.file_sha(a.producer) == pins.ARCHIVE_SHA,
                  'Producer changed during controls')
    receipt = {'status': 'passed', 'scope': 'Auditor admission guards only; no compiler, proof or candidate artifact audit',
               'auditor_sha256': before, 'control_script_sha256': audit.file_sha(Path(__file__)),
               'recipe_freeze_sha256': audit.FREEZE_SHA, 'producer_archive_sha256': pins.ARCHIVE_SHA,
               'control_count': len(controls), 'inputs_unchanged_after': True, 'controls': controls,
               'synthetic_identity_fixtures_are_execution_evidence': False,
               'full_core_established_by_controls': False}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('x') as f:
        json.dump(receipt, f, indent=2)
        f.write('\n')
    print(json.dumps({'status': receipt['status'], 'control_count': len(controls),
                      'receipt_sha256': audit.file_sha(a.output)}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
