#!/usr/bin/env python3
"""Verify release bytes and recompute the saved complete-step timing index."""
from pathlib import Path
import hashlib
import json
import math
import statistics


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def main():
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / 'RELEASE.json').read_text())
    files = manifest['files']
    actual = {str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()}
    require(actual == set(files) | {'RELEASE.json'}, 'Missing or unmanifested files')
    for name, spec in files.items():
        raw = (root / name).read_bytes()
        require(len(raw) == spec['bytes'], 'Length mismatch: ' + name)
        require(hashlib.sha256(raw).hexdigest() == spec['sha256'], 'Hash mismatch: ' + name)
    p = json.loads((root / 'pure/results/direct_sass_training.json').read_text())
    require(p['status'] == 'passed' and not p['cleanup_errors'], 'Complete direct-SASS qualification failed')
    require(len(p['runs']) == 9 and all(r['status'] == 'passed' for r in p['runs']), 'Missing passing direct-SASS run')
    raw_count = 0
    case_medians = []
    for timing in p['timings']:
        medians = {}
        for arm, blocks in timing['samples'].items():
            require(len(blocks) == 7, 'Expected seven timing blocks')
            means = []
            for block in blocks:
                samples = block['step_ms']
                require(len(samples) == 10 and all(math.isfinite(v) and v > 0 for v in samples), 'Invalid timed steps')
                raw_count += len(samples)
                mean = statistics.mean(samples)
                require(mean == block['mean_ms'] and statistics.median(samples) == block['median_ms'], 'Block summary mismatch')
                means.append(mean)
            medians[arm] = statistics.median(means)
            require(medians[arm] == timing['summary'][arm]['median_block_mean_ms'], 'Case median mismatch')
        case_medians.append(medians)
    require(len(case_medians) == 3 and raw_count == 630, 'Incomplete timing coverage')
    indices = {}
    embedded = {r['implementation']: r['index'] for r in p['combined_full_step_index']['ranking_best_to_worst']}
    for arm in ('rattle_direct_sass', 'pytorch_manual', 'pytorch_autograd'):
        index = 100 * math.exp(statistics.mean(math.log(t['pytorch_autograd'] / t[arm]) for t in case_medians))
        require(math.isclose(index, embedded[arm], rel_tol=1e-14), 'Combined index mismatch')
        indices[arm] = index
    for run in p['runs']:
        require(run['one_step']['passed'] and run['finite_difference']['passed'] and run['canaries_ok'], 'Direct-SASS gate failure')
        require(run['save_load_prediction_bitwise_equal'], 'Saved-model prediction replay failed')
        filename = Path(run['saved_model']['path']).name
        model = root / 'pure/results/direct_sass_training_models' / filename
        require(hashlib.sha256(model.read_bytes()).hexdigest() == run['saved_model']['sha256'], 'Saved-model bytes mismatch')
    hybrid = []
    for directory in ('results192', 'results512'):
        h = json.loads((root / 'hybrid' / directory / 'hybrid_training_report.json').read_text())
        require(len(h['runs']) == 9, 'Incomplete hybrid experiment')
        all_passed = all(r['status'] == 'passed' and all(r['gates'].values()) for r in h['runs'])
        eligible = all_passed and h['softmax_stream_gate']['passed'] and h['runtime_closed'] and not h['errors']
        require(h['combined_index']['eligible'] == eligible, 'Hybrid index eligibility mismatch')
        if not eligible:
            require(h['combined_index']['hybrid_index'] is None and not h['combined_index']['ranking'], 'Ineligible hybrid score was published')
        steps = h['protocol']['steps']
        for run in h['runs']:
            require(all(len(arm['raw_steps']) == steps for arm in run['arms'].values()), 'Missing hybrid raw steps')
            checkpoint = root / 'hybrid' / directory / run['checkpoint']['file']
            require(hashlib.sha256(checkpoint.read_bytes()).hexdigest() == run['checkpoint']['sha256'], 'Hybrid checkpoint mismatch')
        hybrid.append({'steps': steps, 'qualification_status': h['status'], 'passed_runs': sum(r['status'] == 'passed' for r in h['runs']), 'score_eligible': eligible})
    print(json.dumps({'artifact_verification': 'passed', 'files_verified': len(files) + 1,
                      'direct_sass_raw_timed_steps': raw_count, 'combined_direct_sass_suite_indices': indices,
                      'hybrid_qualifications': hybrid}))


if __name__ == '__main__':
    main()
