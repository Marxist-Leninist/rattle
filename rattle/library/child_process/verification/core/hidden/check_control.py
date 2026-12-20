#!/usr/bin/env python3
"""Classify the specific completed invalid-proof control; never accept a resource stop."""
import argparse
import hashlib
import json
from pathlib import Path


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('accepted-receipt', 'rejected-receipt', 'accepted-source', 'rejected-source'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    accepted = json.loads(args.accepted_receipt.read_text())
    rejected = json.loads(args.rejected_receipt.read_text())
    good = args.accepted_source.read_bytes()
    bad = args.rejected_source.read_bytes()
    old = b'rewriting 0 refl (sym w.are)'
    require(good.count(old) == 1 and good.replace(old, b'rewriting 0 refl refl') == bad,
            'The control must change exactly the ownership-derived rewrite')
    require(accepted.get('status') == 'passed' and accepted.get('proof_inputs_unchanged') is True,
            'The baseline did not pass unchanged')
    require([x['name'] for x in accepted['steps']] == ['hidden_theorem', 'hidden_typing'],
            'Incomplete accepted pipeline')
    for step in accepted['steps']:
        require(step['accepted'] is True and step['returncode'] == 0 and step['timed_out'] is False
                and step['measurements']['compiler_returncode'] == 0
                and step['measurements']['supervision']['status'] == 'completed',
                'Baseline proof step did not complete successfully')
    require(rejected.get('status') == 'failed' and len(rejected['steps']) == 1
            and rejected.get('error') == 'RuntimeError: Selected proof did not pass: hidden_theorem',
            'Not the expected proof-stage refusal')
    step = rejected['steps'][0]
    observed = step['measurements']
    require(step['name'] == 'hidden_theorem' and step['accepted'] is False
            and step['returncode'] == 1 and step['timed_out'] is False
            and observed['compiler_returncode'] == 1
            and observed['supervision']['status'] == 'completed'
            and observed['supervision']['stop_reason'] is None,
            'A timeout, resource stop or other failure is not a negative proof control')
    log = args.rejected_receipt.parent / step['log']
    require(log.resolve().is_relative_to(args.rejected_receipt.parent.resolve()), 'Log escapes run directory')
    contents = log.read_bytes()
    require(digest(contents) == step['log_sha256'], 'Diagnostic log changed')
    require(all(x in contents for x in (b'past_words refl', b'does not hold', b'found 2 errors')),
            'The expected source-linked field-extraction refusal is missing')
    require(not (args.rejected_receipt.parent / 'hidden.theorem').exists(),
            'Rejected control unexpectedly has a theorem output')
    left, right = accepted['input_fingerprints'], rejected['input_fingerprints']
    for name in ('previous_fixed_files', 'original_core', 'candidate_core', 'checked_logic', 'core_artifacts'):
        require(left[name] == right[name], 'Control changed dependency: ' + name)
    require(left['proof_entries']['HiddenAddress.antt'] == digest(good), 'Wrong accepted source bytes')
    expected = dict(left['proof_entries'])
    expected['HiddenAddress.antt'] = digest(bad)
    require(expected == right['proof_entries'], 'Control changed another proof entry')
    print(json.dumps({'status': 'expected_checker_refusal',
                      'accepted_receipt_sha256': digest(args.accepted_receipt.read_bytes()),
                      'rejected_receipt_sha256': digest(args.rejected_receipt.read_bytes()),
                      'interpretation': 'Invalid ownership/source-association proof rejected; not a behavioral counterexample'}))


if __name__ == '__main__':
    main()
