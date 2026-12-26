#!/usr/bin/env python3
"""Check every recorded budget and recompute the one combined index without PyTorch."""
from pathlib import Path
import hashlib
import json
import math
import statistics
import sys

HERE = Path(__file__).resolve().parent
BASE = 'FULL+State+Delta'


def require(ok):
    if not ok:
        raise ValueError("Receipt inconsistency")


def verify(path):
    data = json.loads(path.read_text())
    require(hashlib.sha256((HERE/'train.py').read_bytes()).hexdigest() == data['source_sha256'])
    runs = data['runs']
    require(data['device'] == 'cpu' and data['threads'] == 1)
    require([r['seed'] for r in runs] == [15321, 15322, 15323])
    require(len({r['initial_sha256'] for r in runs}) == 3)
    arms = list(runs[0]['trials'])
    require(len(arms) == 5 and BASE in arms)
    require(len(data['ranking']) == len(arms))
    require(data['data']['held_out'] == 'GUIDE' and data['data']['test_chunks'] == 84)
    require(data['test_targets'] == data['seq_len']*data['data']['test_chunks'])
    checkpoints = [str(data['fixed_steps']//4), str(data['fixed_steps']//2)]
    expected = []
    for a in arms:
        ratios = []
        for r in runs:
            require(list(r['trials']) == arms)
            for n in checkpoints:
                v = r['earlier_bpb'][a][n]
                require(math.isfinite(v) and v > 0)
            trial = r['trials'][a]
            vt, vw = trial['tokens'], trial['time']
            require(vt['tokens'] == data['fixed_tokens'] and vt['steps'] == data['fixed_steps'])
            require(vw['seconds'] <= data['fixed_seconds'] < vw['crossing_seconds'])
            require((vt['steps'] <= vw['steps']) == (vt['seconds'] <= data['fixed_seconds']))
            for budget, row in trial.items():
                require(row['tokens'] == row['steps']*data['batch']*data['seq_len'])
                require(row['steps'] > 0 and row['seconds'] > 0)
                require(math.isfinite(row['bpb']) and row['bpb'] > 0)
                ratios.append(row['bpb']/r['trials'][BASE][budget]['bpb'])
        expected.append((100*statistics.mean(ratios), a))
    print('| Rank | Variant | Index ↓ | ¼ tokens | ½ tokens | Full tokens | Fixed time | Timed updates by seed |')
    print('|---:|---|---:|---:|---:|---:|---:|---|')
    for i, ((score, a), row) in enumerate(zip(sorted(expected), data['ranking']), 1):
        require(a == row['arm'] and abs(row['index']-score) < 1e-9)
        for b in ['time', 'tokens']:
            vals = [r['trials'][a][b] for r in runs]
            require(abs(statistics.mean(v['bpb'] for v in vals)-row[b+'_bpb']) < 1e-9)
            require([v['bpb']-r['trials'][BASE][b]['bpb'] for v,r in zip(vals, runs)]
                    == row[b+'_paired_deltas'])
        counts = ', '.join(str(r['trials'][a]['time']['steps']) for r in runs)
        early = [statistics.mean(r['earlier_bpb'][a][n] for r in runs) for n in checkpoints]
        print(f"| {i} | {a} | {score:.3f} | {early[0]:.4f} | {early[1]:.4f} | {row['tokens_bpb']:.4f} | {row['time_bpb']:.4f} | {counts} |")


if __name__ == '__main__':
    verify(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'longer.json')
