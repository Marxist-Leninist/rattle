#!/usr/bin/env python3
"""Verify this release's bytes and recompute saved V2 timing summaries offline."""
from pathlib import Path
import hashlib
import json
import math
import statistics


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / 'RELEASE.json').read_text())
    expected = manifest['files']
    actual = {str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()}
    require(actual == set(expected) | {'RELEASE.json'}, 'Missing or unexpected release files')
    for name, spec in expected.items():
        path = root / name
        raw = path.read_bytes()
        require(len(raw) == spec['bytes'], 'Length mismatch: ' + name)
        require(hashlib.sha256(raw).hexdigest() == spec['sha256'], 'Hash mismatch: ' + name)
    report = json.loads((root / 'step4c_gpu_softmax_v2_review_report.json').read_text())
    require(report['status'] == 'passed', 'Physical review did not pass')
    require(len(report['qualification_checks']) == 11 and all(report['qualification_checks'].values()), 'Qualification gate failure')
    raw_series = report['raw_timing_samples']
    require(len(raw_series) == 74, 'Expected 74 timing series')
    medians = {}
    for label, series in raw_series.items():
        samples = series['samples_us']
        require(len(samples) == 7 and all(math.isfinite(v) and v > 0 for v in samples), 'Invalid samples: ' + label)
        median = statistics.median(samples)
        mad = statistics.median(abs(v - median) for v in samples)
        require(median == series['median_us'], 'Median mismatch: ' + label)
        require(mad == series['median_absolute_deviation_us'], 'MAD mismatch: ' + label)
        require(min(samples) == series['minimum_us'] and max(samples) == series['maximum_us'], 'Range mismatch: ' + label)
        medians[label] = median
    shapes = [(4096, 32), (4096, 64), (4096, 128), (4096, 256), (2048, 512), (1024, 1024), (512, 2048), (256, 4096), (128, 8192)]
    ratios = []
    for b, n in shapes:
        prefix = str(b) + 'x' + str(n) + ':'
        rattle = sum(medians[prefix + 'rattle:' + direction + ':graph'] for direction in ('fwd', 'bwd'))
        pytorch = sum(medians[prefix + 'pytorch:' + direction + ':graph'] for direction in ('fwd', 'bwd'))
        ratios.append(pytorch / rattle)
    index = 100 * math.exp(sum(math.log(v) for v in ratios) / len(ratios))
    require(math.isclose(index, report['combined_graph_speed_index']['rattle_index'], rel_tol=1e-14), 'Combined index mismatch')
    provenance = report['provenance']
    require(hashlib.sha256((root / 'qualify_softmax_v2_review.py').read_bytes()).hexdigest() == provenance['harness_sha256'], 'Harness provenance mismatch')
    meta_raw = (root / 'inputs/rattle_emitted_v2_meta.json').read_bytes()
    require(hashlib.sha256(meta_raw).hexdigest() == provenance['metadata_sha256'], 'Metadata provenance mismatch')
    meta = json.loads(meta_raw)
    require(len(meta['kernels']) == 12, 'Expected 12 kernels')
    for kernel in meta['kernels']:
        name = kernel['cubin_file']
        digest = hashlib.sha256((root / 'inputs/cubins' / name).read_bytes()).hexdigest()
        require(digest == kernel['cubin_sha256'] == provenance['input_cubin_sha256'][name], 'Cubin provenance mismatch: ' + name)
    print(json.dumps({'status': 'passed', 'files_verified': len(expected) + 1, 'timing_series': len(raw_series), 'raw_samples': 7 * len(raw_series), 'rattle_combined_index': index, 'pytorch_combined_index': 100.0}))


if __name__ == '__main__':
    main()
