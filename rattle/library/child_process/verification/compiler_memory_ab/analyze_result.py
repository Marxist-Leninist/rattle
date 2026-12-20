#!/usr/bin/env python3
"""Read-only audit of the exact completed CI A/B artifact; never runs a compiler."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ARCHIVE_SHA = '1ab5eda263621df7ef032b698673b042bec7b9aabe335b82038ffd076162d1d3'
ARCHIVE_BYTES = 125562872
PARENT = '4dc633f9d4988f1ef8232f0f9603259134395325'
SUPERVISOR_SHA = '780e7b4db01bb50ddc729197f323b6d847c576df5bc058b44962378985ac429c'
FORBIDDEN = {'--only', '--sliced', '--trial', '--unproved', '--unproved-module', '--axiom', '--no-callees'}


def stream_sha(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b''):
        h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise RuntimeError('Refusing to replace earlier analysis')
    assert args.archive.stat().st_size == ARCHIVE_BYTES
    with args.archive.open('rb') as stream:
        assert stream_sha(stream) == ARCHIVE_SHA
    with zipfile.ZipFile(args.archive) as z:
        names = z.namelist()
        assert len(names) == len(set(names)), 'Duplicate ZIP members'
        def sha(name):
            with z.open(name) as stream:
                return stream_sha(stream)
        def data(name):
            return json.loads(z.read(name))
        b, w, limits = (data(x) for x in ('build-receipt.json', 'workload-receipt.json', 'proof-limits.json'))
        assert b['source_parent'] == PARENT
        assert b['native_boundary_bytes_equal'] and not b['logic_checker_source_changed']
        assert w['status'] == 'completed' and w['inputs_unchanged']
        assert not w['compiler_native_correctness_proved'] and not w['ffi_or_linux_proved']
        assert w['core_theorem_profile'] == {'max_type_depth': 2, 'search_depth': 128, 'proof_files': 641, 'excluded_modules': [], 'only': None, 'sliced': False, 'trial': False, 'axioms_added': [], 'typing_depth': 128}
        assert limits['rss_group_limit_bytes'] == 4 * 1024**3
        assert limits['per_process_address_space_limit_bytes'] == 8 * 1024**3
        assert limits['free_memory_floor_bytes'] == limits['free_disk_floor_bytes'] == 1024**3
        assert w['resource_policies']['proof'] == limits
        assert w['input_fingerprints']['build_receipt'] == sha('build-receipt.json')
        assert w['input_fingerprints']['proof_limits'] == sha('proof-limits.json')
        assert w['input_fingerprints']['build_limits'] == sha('limits.json')
        assert sha('native-image') == b['native_image_sha256']
        result = {'scope': 'Read-only audit of one matched compiler engineering experiment',
                  'archive_sha256': ARCHIVE_SHA, 'archive_bytes': ARCHIVE_BYTES,
                  'ci_run': 50578831304, 'ci_revision': '604e8ff94a230ec1f8b9a620c90c76868b79edbe',
                  'source_parent': PARENT, 'proof_limits': limits,
                  'receipt_hashes': {x: sha(x) for x in ('build-receipt.json', 'workload-receipt.json', 'proof-limits.json', 'limits.json')},
                  'variants': {}, 'native_image_sha256': b['native_image_sha256'],
                  'full_core_established_for_both': False, 'compiler_native_correctness_proved': False,
                  'ffi_or_linux_proved': False,
                  'sampling_limit': 'Memory peaks are sampled; both full-core runs were stopped at the same RSS budget and are right-censored. No completed full-core peak or full-core speedup is measured.',
                  'comparison_limit': 'One baseline-first then candidate trial; no repetition or noise-controlled speed claim.',
                  'performance_conclusion': 'No lower-memory completed full-core execution established. Completed contracts and helper theorem have slightly higher sampled RSS with candidate.'}
        for arm in ('baseline', 'candidate'):
            row = w['variants'][arm]
            compiler_sha = sha('compiler-' + arm)
            assert compiler_sha == b[arm + '_sha256'] == w['input_fingerprints']['compilers'][arm]
            assert row['status'] == 'controls_passed_full_core_incomplete'
            assert row['controls_passed'] and not row['full_core_proved']
            steps = []
            negatives = 0
            for step in row['steps']:
                prefix = 'proofs/' + arm + '/' + step['name']
                m = data(prefix + '.metrics.json')
                command = data(prefix + '.command.json')
                assert m == step['measurements'] and m['command'] == command
                assert m['supervisor_sha256'] == SUPERVISOR_SHA
                assert m['limits'] == limits
                assert not any(word.split('=', 1)[0] in FORBIDDEN for word in command)
                assert sha(prefix + '.log') == step['log_sha256']
                if step['name'].startswith('negative_'):
                    negatives += 1
                    log = z.read(prefix + '.log').decode(errors='replace')
                    assert m['status'] == 'completed' and m['returncode'] == 1 and m['stop_reason'] is None
                    assert step['expected_rejection'] in log
                    assert "has goals that its tactic doesn't prove" in log
                    assert not step['output_sha256']
                elif step['name'] == 'complete_core_theorem':
                    assert m['status'] == 'stopped' and m['returncode'] == -15 and m['stop_reason'] == 'rss_limit'
                    assert not step['accepted_as_expected'] and not step['output_sha256']
                    assert command.count('--antt') == 641
                    assert command[command.index('--max-type-depth') + 1] == '2'
                    assert command[command.index('--search-depth') + 1] == '128'
                else:
                    assert step['accepted_as_expected'] and m['status'] == 'completed' and m['returncode'] == 0
                for path, digest in step.get('archived_outputs', {}).items():
                    assert sha(path) == digest == step['output_sha256'][Path(path).name]
                steps.append({'name': step['name'], 'accepted_as_expected': step['accepted_as_expected'],
                              'status': m['status'], 'returncode': m['returncode'], 'stop_reason': m['stop_reason'],
                              'seconds': m['seconds'], 'sampled_peak_group_rss_bytes': m['sampled_peak_group_rss_bytes'],
                              'sampled_peak_group_as_bytes': m['sampled_peak_group_as_bytes'],
                              'wait_accounted_peak_child_rss_bytes': m['wait_accounted_peak_child_rss_bytes'],
                              'archived_outputs': step.get('archived_outputs', {})})
            assert negatives == 7 and len(steps) == 13
            result['variants'][arm] = {'compiler_sha256': compiler_sha,
                                       'compiler_bytes': z.getinfo('compiler-' + arm).file_size,
                                       'controls_passed': True, 'full_core_proved': False,
                                       'steps': steps}
        for path, digest in w['generated_input_hashes'].items():
            assert sha('proof-inputs/' + path) == digest
        assert not w['full_core_established_for_both']
        result['status'] = 'artifact_integrity_and_recorded_outcomes_checked'
        result['analysis_source_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
    print(json.dumps({'status': result['status'], 'output': str(args.output), 'sha256': hashlib.sha256(args.output.read_bytes()).hexdigest()}))


if __name__ == '__main__':
    main()
