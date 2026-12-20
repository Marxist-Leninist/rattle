#!/usr/bin/env python3
"""Render concrete AnTT arithmetic obligations from the pinned public manifest."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
COUNTS = {'c_bridge': 161, 'antt_sites': 18, 'native_location_union': 179,
          'kernel_disk': 68, 'kernel_capture': 44, 'linux_source': 223}
DENOMINATORS = {'c_bridge': 1076, 'antt_sites': 177, 'native_location_union': 1253,
                'kernel_disk': 23068672, 'kernel_capture': 68, 'linux_source': 11084}


def span_list(intervals):
    return '[ ' + ',\n    '.join('record { lo = %d; hi = %d; valid = omega }' % (lo, hi)
                                for lo, hi in intervals) + ' ]'


def render(raw):
    manifest = json.loads(raw)
    claims = {c['id']: c for c in manifest['claims']}
    measurements = {m['id']: m for m in manifest['measurements']}
    lines = ['-- SPDX-License-Identifier: Apache-2.0',
             '-- Concrete values from the SHA-256-pinned public interval manifest.',
             '-- Different artifacts remain separate; this checks arithmetic only.',
             'from Rattle.interval_union.crate.proofs.Algebra use Span, measure, normalize',
             'from std.List use List, [], ◌∷◌',
             'from std.Path use refl, ◌≡◌', '']
    facts = []
    bindings = []
    for name, size in COUNTS.items():
        row = measurements[name]
        intervals = []
        for claim_id in row['claim_ids']:
            claim = claims[claim_id]
            if claim['artifact_id'] != row['artifact_id']:
                raise ValueError('Cross-artifact arithmetic input')
            intervals.extend(claim['ranges'])
        for lo, hi in intervals + row['denominator']:
            if type(lo) is not int or type(hi) is not int or not 0 <= lo < hi:
                raise ValueError('Invalid nonempty interval')
        base = name.replace('_', '-')
        for suffix, spans, count in [('', intervals, size), ('-denominator', row['denominator'], DENOMINATORS[name])]:
            definition = base + suffix
            fact = definition + '-count'
            lines.extend(['-- Artifact: ' + row['artifact_id'],
                          'abbrev pub ' + definition + ' : List Span',
                          definition + ' = ' + span_list(spans),
                          'pub ' + fact + ' : measure (normalize ' + definition + ') ≡ ' + str(count),
                          fact + ' = refl', ''])
            facts.append(fact)
        bindings.append({'measurement': name, 'artifact_id': row['artifact_id'],
                         'claim_ids': row['claim_ids'], 'raw_ranges': intervals,
                         'expected_union_count': size, 'denominator_ranges': row['denominator'],
                         'expected_denominator_count': DENOMINATORS[name]})
    binding = {'schema_version': 1,
               'manifest_sha256': hashlib.sha256(raw).hexdigest(),
               'scope': 'exact interval arithmetic from manifest, no parser or artifact-semantic proof',
               'artifacts': manifest['artifacts'], 'measurements': bindings, 'named_facts': facts}
    return '\n'.join(lines), binding


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest', type=Path)
    a = p.parse_args()
    raw = a.manifest.read_bytes()
    text, binding = render(raw)
    (ROOT / 'inputs').mkdir(exist_ok=True)
    (ROOT / 'inputs/snapshot-manifest.json').write_bytes(raw)
    (ROOT / 'inputs/snapshot-binding.json').write_text(json.dumps(binding, indent=2) + '\n')
    (ROOT / 'proofs/Cases.antt').write_text(text)


if __name__ == '__main__':
    main()
