#!/usr/bin/env python3
"""Sensitivity test of my harness (myoracle.py unchanged): the checks that ran against the native library are run
against a Python model with one planted fault at a time. A fault counts as detected when a comparison mismatches or
when a check aborts (a faulty value leaves the published precondition, or a zero denominator); either would have
made the native run fail. The unfaulted model must produce no mismatch and no abort."""
import sys, json, time
from collections import Counter
import myoracle as O
lo, hi = int(sys.argv[1]), int(sys.argv[2]); t0 = time.time()
ap = O.authors_pairs(); sample = ap[::7] + ap[-1552:] + O.my_pairs(300, 99)
def run(impl):
    o = O.blank(); O.check_functions(impl, 3000, 911, o); fm = sum(o['function_mismatches'].values()); fc = sum(o['function_cases'].values())
    vm = 0; aborts = 0; checks = 0; caught = Counter()
    for idx, pair in enumerate(sample):
        oo = O.blank()
        try:
            O.check_vectors(impl, [pair], idx, oo, 't', False)
        except (AssertionError, ZeroDivisionError, TypeError, ValueError) as e:
            aborts += 1; caught['abort:' + type(e).__name__] += 1; continue
        for k, v in oo['vector_mismatches']['t'].items(): vm += v; caught[k] += v
        checks += sum(v for k, v in oo['vector_checks']['t'].items() if not k.startswith('pooled_identity_without'))
    return {'function_cases': fc, 'function_mismatches': fm, 'vector_checks': checks, 'vector_mismatches': vm, 'aborted_pairs': aborts,
            'detected': fm + vm + aborts > 0, 'caught_by': [k for k, _ in caught.most_common(4)]}
res = {}
if lo == 0: res['__unfaulted_model__'] = run(O.MODEL)
for fname, target, fn in O.FAULTS[lo:hi]:
    impl = dict(O.MODEL); impl[target] = fn; r = run(impl); r['function'] = target; res[fname] = r
print(json.dumps({'faults': res, 'pairs_per_run': len(sample), 'seconds': round(time.time() - t0, 2), 'total_faults_in_list': len(O.FAULTS)}, indent=1))
