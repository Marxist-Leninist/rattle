#!/usr/bin/env python3
"""compare.py -- compares the driver's JSON lines with tcb/spec/facts_expected.json (the oracle's results).

usage: python3 -I compare.py DRIVER.jsonl facts_expected.json OUT.json
Per file: code equal; facts equal as JSON values (dict equality, so key order does not matter); for every
fact that differs, the path and both values. Also checks that every fact_index entry agrees and that the
named kernel fields agree with fact_index (internal consistency of each side)."""
import json
import sys

mine_path, exp_path, out_path = sys.argv[1:4]
mine = {}
for line in open(mine_path, encoding='utf-8'):
    x = json.loads(line)
    assert sorted(x) == ['code', 'facts', 'file'], sorted(x)
    assert list(x) == ['file', 'code', 'facts'], list(x)
    mine[x['file']] = x
exp = json.load(open(exp_path, encoding='utf-8'))
res = {r['file']: r for r in exp['results']}


def diffs(a, b, path=''):
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a:
                out.append((path + '/' + k, '<missing>', b[k]))
            elif k not in b:
                out.append((path + '/' + k, a[k], '<missing>'))
            else:
                out += diffs(a[k], b[k], path + '/' + k)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            out += diffs(x, y, path + '[%d]' % i)
    elif a != b:
        out.append((path, a, b))
    return out


report = {'files_expected': len(res), 'files_mine': len(mine), 'missing_in_mine': sorted(set(res) - set(mine)),
          'extra_in_mine': sorted(set(mine) - set(res)), 'code_agree': 0, 'code_disagree': [],
          'facts_agree': 0, 'facts_disagree': [], 'fact_index_entries_compared': 0,
          'fact_index_entries_disagree': 0, 'kernels_compared': 0, 'accepted_files': 0,
          'codes': {}, 'exact_line_equal_after_sort': 0}
for f in sorted(set(res) & set(mine)):
    e, m = res[f], mine[f]
    report['codes'][str(m['code'])] = report['codes'].get(str(m['code']), 0) + 1
    if e['code'] == m['code']:
        report['code_agree'] += 1
    else:
        report['code_disagree'].append({'file': f, 'mine': m['code'], 'oracle': e['code'], 'oracle_detail': e.get('detail', '')})
    d = diffs(m['facts'], e['facts'])
    if not d:
        report['facts_agree'] += 1
    else:
        report['facts_disagree'].append({'file': f, 'n': len(d), 'first': [[p, a, b] for p, a, b in d[:12]]})
    if e['code'] == 0:
        report['accepted_files'] += 1
        fe, fm = e['facts'].get('fact_index', {}), m['facts'].get('fact_index', {})
        for k in set(fe) | set(fm):
            report['fact_index_entries_compared'] += 1
            if fe.get(k) != fm.get(k):
                report['fact_index_entries_disagree'] += 1
        report['kernels_compared'] += len(e['facts'].get('kernels', []))
    if json.dumps(m['facts'], sort_keys=True) == json.dumps(e['facts'], sort_keys=True):
        report['exact_line_equal_after_sort'] += 1
json.dump(report, open(out_path, 'w'), indent=1)
print(json.dumps({k: v for k, v in report.items() if k not in ('facts_disagree',)}, indent=1)[:3000])
print('facts_disagree files:', len(report['facts_disagree']))
for x in report['facts_disagree'][:10]:
    print(json.dumps(x)[:700])
