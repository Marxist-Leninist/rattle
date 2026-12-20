#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exhaustive finite projections plus boundary and CAS interleaving checks."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import policy as P
from cases import BASE, D, MAX, generate, reference

ROOT = Path(__file__).resolve().parent


def check():
    totals = {}
    def compare(group, row):
        fields = tuple(row.values())
        result = P.decide(*fields)
        expected = reference(fields)
        if result != expected:
            raise AssertionError((group, row, result, expected))
        totals[group] = totals.get(group, 0) + 1

    suffix, table = generate()
    if not (ROOT / 'main.rt').read_text().endswith(suffix):
        raise AssertionError('Generated Rattle probes differ')
    for case in table['checks']:
        compare('shared_cases', dict(zip(BASE, case['args'], strict=True)))
    for p, op in product(range(256), repeat=2):
        compare('all_phase_action_codes', dict(BASE, phase=p, expected_phase=p, action=op,
                                               owner=8 if p else 0))
    for p, expected in product(range(256), repeat=2):
        compare('all_phase_cas_pairs', dict(BASE, phase=p, expected_phase=expected,
                                              action=1, owner=0 if p == 0 else 8, expires=29))
    evidence = [('', '', 0, 0), (D,'',901,0), (D,D,0,0), (D,D,901,900), (D,D,901,901),
                (D,'0'*64,901,901), ('0'*64,'0'*64,MAX,MAX)]
    for p, op, ids, lease, fence, proof in product(
            range(8), range(12), [(0,0), (0,8), (8,0), (8,8), (8,9), (MAX,MAX)],
            [(0,0,0), (1,0,2), (0,1,1), (0,1,2), (1,1,2), (MAX-1,MAX,MAX), (MAX,0,MAX)],
            [(0,0),(1,0),(0,1),(MAX-1,MAX-1),(MAX,MAX)], evidence):
        owner, actor = ids
        now, end, lease = lease
        g, expected = fence
        d, r, n, m = proof
        compare('finite_product', dict(BASE, phase=p, expected_phase=p, action=op, owner=owner,
                                        actor=actor, now=now, expires=end, new_expires=lease,
                                        generation=g, expected_generation=expected,
                                        digest=d, restored_digest=r, size=n, restored_size=m))
    for bit in range(256):
        corrupted = f'{int(D,16) ^ (1 << bit):064x}'
        row = dict(BASE, restored_digest=corrupted)
        compare('single_bit_corruptions', row)
        if P.decide(**row) != P.REJECT:
            raise AssertionError(bit)
    for field in BASE:
        if field in ('digest','restored_digest'):
            bad = [None, 0, b'0'*64, '0'*63, '0'*65, 'X'*64, 'A'*64, ' '*64, [], {}]
        else:
            too_large = 256 if field in ('phase','expected_phase','action') else MAX+1
            bad = [None, False, True, -1, too_large, 0.0, '1', [], {}]
        for value in bad:
            if P.decide(**dict(BASE, **{field:value})) != P.REJECT:
                raise AssertionError((field,value))
            totals['malformed_python_input'] = totals.get('malformed_python_input',0)+1

    # Two contenders have both observed the same free row. Only one CAS commits.
    # A later claim by the original owner cannot validate its stale completion.
    for first, second in ((8,9),(9,8)):
        row = dict(BASE, owner=0, actor=first, phase=0, expected_phase=0, generation=0,
                   expected_generation=0, action=1, expires=0)
        def step(expected, **changes):
            witness = dict(row, **changes)
            decision = P.decide(**witness)
            if decision != expected:
                raise AssertionError((witness, decision, expected))
            totals['cas_trace'] = totals.get('cas_trace',0)+1
            if decision == P.REJECT:
                return
            row.update(changes)
            row['generation'] += 1
            row['expected_generation'] = row['generation']
            row['phase'] = row['expected_phase'] = decision
            if decision == P.FREE:
                row.update(owner=0, expires=0)
            elif row['action'] in (P.CLAIM,P.REPAIR,P.RENEW):
                row.update(owner=row['actor'], expires=row['new_expires'])
        step(P.CLAIMED)
        step(P.REJECT, actor=second, expected_phase=0, expected_generation=0)
        step(P.REJECT, actor=second)
        step(P.CLAIMED, actor=second, now=32, new_expires=33)
        step(P.REJECT, actor=first, expected_generation=1, action=P.BACKUP)
        for op in (P.BACKUP, P.VERIFY, P.PLAN, P.APPLY):
            step(op, action=op)
        old = row['generation']
        step(P.REJECT, actor=first, action=P.CLAIM, now=35, new_expires=36)
        step(P.NEEDS_REPAIR, action=P.FAIL)
        step(P.REJECT, actor=first, action=P.REPAIR)
        step(P.CLAIMED, action=P.REPAIR, now=35, new_expires=36)
        for op in (P.BACKUP, P.VERIFY, P.PLAN, P.APPLY):
            step(op, action=op)
        step(P.REJECT, action=P.COMPLETE, expected_generation=old)
        step(P.FREE, action=P.COMPLETE)
        step(P.REJECT, action=P.COMPLETE, expected_generation=old)
    return dict(checks=totals, passed=sum(totals.values()), files={
        name:sha256((ROOT/name).read_bytes()).hexdigest()
        for name in ('policy.py','cases.py','main.rt','crosscheck.py')})


if __name__ == '__main__':
    print(json.dumps(check(), indent=2))
