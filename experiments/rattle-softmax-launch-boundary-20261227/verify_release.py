#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check every packaged file and the identity of the final evidence inputs."""
from pathlib import Path
import hashlib
import json


def main():
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / 'RELEASE.json').read_text())
    if manifest['schema'] != 'rattle.softmax.launch.release.v1':
        raise ValueError('Unknown release schema')
    for name, expected in manifest['files'].items():
        rel = Path(name)
        if rel.is_absolute() or '..' in rel.parts:
            raise ValueError('Unsafe manifest path')
        raw = (root / rel).read_bytes()
        if len(raw) != expected['bytes'] or hashlib.sha256(raw).hexdigest() != expected['sha256']:
            raise ValueError('Release mismatch: ' + name)
    build = json.loads((root / 'build-04/build_receipt.json').read_text())
    digest = build['library_sha256']
    assert build['status'] == 'passed' and build['unproved_option_used'] is False
    assert build['no_fallback_requested_for_object_and_verdict'] is True
    assert hashlib.sha256((root / 'build-04/rattle_softmax_launch_proved.so').read_bytes()).hexdigest() == digest
    native = json.loads((root / 'native_receipt.json').read_text())
    comp = json.loads((root / 'composition_final.json').read_text())
    mock = json.loads((root / 'cuda_mock_final.json').read_text())
    machine = json.loads((root / 'machine-tv-05.json').read_text())
    negative = json.loads((root / 'proof_mutants_reviewed.json').read_text())
    assert native['status'] == comp['status'] == mock['status'] == negative['status'] == 'passed'
    assert native['library_sha256'] == comp['inputs']['library_sha256'] == mock['inputs']['library_sha256'] == digest
    assert comp['actual_native_library_loaded'] is True and mock['actual_rattle_library_used'] is True
    assert native['cases_executed'] == 22893 and native['failure_count'] == 0
    assert comp['total'] == comp['passed'] == 240 and comp['failed'] == 0
    assert mock['total'] == mock['passed'] == 61 and mock['failed'] == 0
    assert mock['real_cuda_calls'] == 0 and mock['gpu_execution'] is False
    assert negative['total'] == negative['rejected'] == 4
    if (machine.get('status') != 'passed' or machine.get('input_mode') != 'actual_elf'
            or machine.get('library_sha256') != digest or len(machine.get('leaves', [])) != 6):
        raise ValueError('Machine comparison is incomplete')
    if machine['checker_sha256'] != hashlib.sha256((root / 'verify_machine_contracts.py').read_bytes()).hexdigest():
        raise ValueError('Machine checker differs from the final run')
    for leaf in machine['leaves']:
        if (leaf['equivalence']['status'] != 'UNSAT'
                or leaf['mutation']['result']['status'] != 'SAT'
                or leaf['mutation']['native_counterexample_replay']['difference_observed'] is not True):
            raise ValueError('Incomplete machine evidence: ' + leaf['name'])
    physical = json.loads((root / 'physical-integration-02.json').read_text())
    if (manifest['physical_wrapper_status'] != 'passed' or physical['status'] != 'passed'
            or physical['native_sha256'] != digest
            or physical['harness_sha256'] != hashlib.sha256((root / 'qualify_cuda_integration.py').read_bytes()).hexdigest()
            or physical['registry_sha256'] != hashlib.sha256((root / 'kernel_registry.json').read_bytes()).hexdigest()
            or physical['gpu_launches'] != 32 or physical['completed_launch_pairs'] != 16
            or physical['invalid_launch_rejections'] != 5 or physical['empty_batch_no_kernel'] is not True
            or len(physical['cases']) != 16
            or not all(c['pass'] and c['finite'] and c['canaries_intact'] for c in physical['cases'])):
        raise ValueError('Incomplete physical integration evidence')
    print(json.dumps({'status': 'passed', 'files_verified': len(manifest['files']),
                      'library_sha256': digest,
                      'native_calls': native['cases_executed'] + comp['native_calls_total'] + mock['actual_native_rattle_calls'],
                      'physical_gpu_execution_claimed': True, 'physical_cases': len(physical['cases'])}))


if __name__ == '__main__':
    main()
