#!/usr/bin/env python3
"""Check the actual count-times-four refusal, never a resource or binding stop."""
import argparse
import hashlib
import json
from pathlib import Path
import re

TARGET = 'slice-disjoint-unproved-aligned_run'
ACTIVE = 'rattle/library/core/src/slice/disjoint/unproved.rt'
CANONICAL = 'rattle/library/third_party/rust/core/src/slice/disjoint/unproved.rt'


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def load_run(path):
    path = path.resolve(strict=True)
    raw = path.read_bytes()
    data = json.loads(raw)
    logs = {}
    for row in data['steps']:
        log = (path.parent / row['log']).resolve(strict=True)
        require(log.is_relative_to(path.parent), 'Log escapes run directory')
        require(sha(log) == row['log_sha256'], 'Log changed')
        logs[row['name']] = log.read_text()
        for suffix, expected in [('command', row['command']), ('metrics', row['measurements'])]:
            require(json.loads((path.parent / (row['name'] + '.' + suffix + '.json')).read_text()) == expected,
                    'Saved command or measurements changed')
    for file, digest in data['input_fingerprints']['files'].items():
        require(sha(file) == digest, 'Recorded fixed input changed')
    require(path.read_bytes() == raw, 'Receipt changed during assessment')
    return data, logs


def completed(row, code):
    observed = row['measurements']['supervision']
    return (row['returncode'] == code and row['timed_out'] is False
            and row['accepted'] is (code == 0)
            and row['status'] == ('passed' if code == 0 else 'failed')
            and row['measurements']['compiler_returncode'] == code
            and observed['status'] == 'completed' and observed['stop_reason'] is None)


def source_binding(source, receipt):
    """Compare supplied source paths with the receipt's complete core fingerprints."""
    source = source.resolve(strict=True)
    def fingerprint(root):
        if not root.exists():
            return {'missing': True}
        entries = []
        def visit(directory, relative, ancestors):
            resolved = directory.resolve(strict=True)
            require(resolved not in ancestors, 'Source contains a directory cycle')
            ancestors = ancestors | {resolved}
            for child in sorted(directory.iterdir(), key=lambda p: p.name):
                name = (relative / child.name).as_posix()
                if child.is_dir():
                    entries.append([name, 'directory'])
                    visit(child, Path(name), ancestors)
                elif child.is_file():
                    entries.append([name, 'file', sha(child)])
                else:
                    raise RuntimeError('Unsupported source object')
        visit(root, Path(), set())
        content = json.dumps(entries, separators=(',', ':'), ensure_ascii=True).encode()
        return {'sha256': hashlib.sha256(content).hexdigest(),
                'file_count': sum(row[1] == 'file' for row in entries), 'entry_count': len(entries)}
    actual = {name: fingerprint(source / 'rattle/library/core' / name)
              for name in ('src', 'specs', 'lemmas', 'proofs')}
    require(actual == receipt['input_fingerprints']['candidate_core'],
            'Supplied candidate source is not the one bound by the receipt')
    aliases = receipt['input_fingerprints']['source_aliases']
    require(set(aliases) == {ACTIVE, CANONICAL}, 'Unexpected recorded source aliases')
    require(all(sha(source / path) == digest for path, digest in aliases.items()),
            'Supplied source aliases differ from the receipt')


def assess(positive_receipt, negative_receipt, positive_source, negative_source):
    positive, _ = load_run(positive_receipt)
    negative, logs = load_run(negative_receipt)
    require(positive['status'] == 'passed' and positive.get('proof_inputs_unchanged') is True,
            'Positive pipeline did not pass unchanged')
    require([s['name'] for s in positive['steps'][-2:]] == ['aligned_run_theorem', 'aligned_run_typing']
            and all(completed(s, 0) for s in positive['steps']), 'Positive proof or typing incomplete')
    require(negative['status'] == 'failed'
            and negative.get('error') == 'RuntimeError: Step did not pass: aligned_run_theorem',
            'Wrong failure classification')
    require([s['name'] for s in negative['steps']] == ['core_interface', 'core_contracts', 'aligned_run_theorem'],
            'Negative must have fresh interface/contracts and one theorem attempt')
    require(all(completed(s, 0) for s in negative['steps'][:2]) and completed(negative['steps'][2], 1),
            'Not successful preparation followed by normal compiler refusal')
    require(negative.get('preparation_reuse') is None
            and negative['fresh_preparation_clean_prefix']['generated_contracts_cache_reused'] is False,
            'Negative reused preparation or a sibling cache')
    for key in ('selected_functions', 'configuration', 'resource_limits', 'logic_hashes_sha256',
                'logic_sources', 'preparation_receipt_sha256', 'proof_map_sha256'):
        require(positive[key] == negative[key], 'Configuration or proof map changed: ' + key)
    require(positive['selected_functions'] == [TARGET], 'Wrong target')
    for key in ('original_core', 'checked_logic'):
        require(positive['input_fingerprints'][key] == negative['input_fingerprints'][key],
                'Shared dependency changed')
    source_binding(positive_source, positive)
    source_binding(negative_source, negative)
    good, bad = (positive_source / ACTIVE).read_text(), (negative_source / ACTIVE).read_text()
    old, new = 'count: blocks * new_per_block,', 'count: blocks * new_per_block * 4,'
    require(good.count(old) == 1 and good.replace(old, new) == bad, 'Wrong mutation')
    def inventory(root):
        return {p.relative_to(root).as_posix(): sha(p) for p in root.rglob('*') if p.is_file()}
    before, after = inventory(positive_source), inventory(negative_source)
    require(set(before) == set(after), 'Source membership changed')
    require(sorted(p for p in before if before[p] != after[p]) == sorted([ACTIVE, CANONICAL]),
            'Another source changed')
    require(before[ACTIVE] == before[CANONICAL] and after[ACTIVE] == after[CANONICAL], 'Source alias mismatch')
    diagnostic = logs['aligned_run_theorem']
    require(re.findall(r'^error: `([^`]+)`', diagnostic, re.M) == [TARGET]
            and re.findall(r'^    goal ([^,]+),', diagnostic, re.M) == ['overflow_mul-result-3']
            and '* 4) < (address_space target)' in diagnostic
            and diagnostic.rstrip().endswith('found 1 error'), 'Wrong semantic diagnostic')
    require(not (negative_receipt.parent / 'aligned_run.theorem').exists(), 'Unexpected negative theorem')
    return {'status': 'semantic_negative_passed_by_expected_rejection',
            'positive_receipt_sha256': sha(positive_receipt), 'negative_raw_receipt_sha256': sha(negative_receipt),
            'negative_log_sha256': negative['steps'][2]['log_sha256'],
            'positive_source_sha256': before[ACTIVE], 'negative_source_sha256': after[ACTIVE],
            'exact_rejected_goal': 'overflow_mul-result-3', 'exact_error_count': 1,
            'fresh_interface_and_contracts_passed': True, 'resource_stop': False, 'input_binding_rejection': False,
            'mutation': 'Only returned count gains a factor of four; guards, helper and proof map unchanged',
            'mathematical_witness': 'A = 2^32, len = A/4, both sizes = 1, start = 0: storage < A/2, mutated count = A',
            'interpretation': 'Actual multiplication safety obligation refused; not a checked proof of a negated theorem',
            'assessment_trust': 'Observed execution and trusted recorded receipts; hashes are provenance, not checker soundness',
            'assessment_script_sha256': sha(Path(__file__)), 'full_core_proved': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('positive-receipt', 'negative-receipt', 'positive-source', 'negative-source', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), 'Use a new result path')
    result = assess(args.positive_receipt, args.negative_receipt, args.positive_source, args.negative_source)
    args.output.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
