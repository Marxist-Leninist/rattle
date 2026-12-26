#!/usr/bin/env python3
"""Summarise signs and leave-one-seed-out sensitivity. The main ranking uses all seeds."""
from pathlib import Path
import json
import statistics
import sys


def report(data):
    base = 'FULL+State+Delta'
    n = data['fixed_steps']
    answer = {}
    for item in data['ranking']:
        arm = item['arm']
        if arm == base:
            continue
        deltas = {}
        for k in (n//4, n//2):
            vals = [r['earlier_bpb'][arm][str(k)]-r['earlier_bpb'][base][str(k)] for r in data['runs']]
            deltas[str(k)] = statistics.mean(vals)
        deltas[str(n)] = statistics.mean(item['tokens_paired_deltas'])
        cutoffs = [v < 0 for v in deltas.values()]
        ratios = {}
        for r in data['runs']:
            tr = r['trials']
            ratios[r['seed']] = 100*statistics.mean(tr[arm][b]['bpb']/tr[base][b]['bpb']
                                                    for b in ('time', 'tokens'))
        sensitivity = {skip:statistics.mean(v for seed, v in ratios.items() if seed != skip)
                       for skip in ratios}
        answer[arm] = dict(mean_bpb_minus_base=deltas, end_sign_differs_from_quarter=cutoffs[0]!=cutoffs[-1],
                           end_sign_differs_from_half=cutoffs[1]!=cutoffs[-1],
                           below_base_at_final_tokens=sum(v < 0 for v in item['tokens_paired_deltas']),
                           below_base_at_time=sum(v < 0 for v in item['time_paired_deltas']),
                           index_if_seed_omitted=sensitivity)
    return answer


if __name__ == '__main__':
    path = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name('longer.json')
    print(json.dumps(report(json.loads(path.read_text())), indent=2))
