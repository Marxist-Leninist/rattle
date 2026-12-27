#!/usr/bin/env python3
"""Deterministic fixed-gate selection; no compilation, GPU access or tuning."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics


def gmean(values):
    values=list(values)
    if not values or any(not math.isfinite(v) or v<=0 for v in values):
        raise ValueError('Geometric mean requires positive finite measured values')
    return math.exp(statistics.mean(math.log(v) for v in values))


def summarize(raw,protocol):
    methods=['pytorch','old_rattle']+['native_'+str(t) for t in protocol['proposal_order']]
    cells={}
    for row in raw:
        key=','.join(map(str,row['shape']))+'/'+row['mode']
        cell=cells.setdefault(key,{'shape':row['shape'],'mode':row['mode'],'seeds':[],'methods':{}})
        if row['seed'] in cell['seeds']:
            raise ValueError('Duplicate cell seed')
        cell['seeds'].append(row['seed'])
        for method,samples in row['raw_wall_ms'].items():
            if len(samples)!=protocol['timing_trials']:
                raise ValueError('Incomplete timing trials')
            median=statistics.median(samples)
            cell['methods'].setdefault(method,[]).append({'seed':row['seed'],'median_ms':median,
                'mad_ms':statistics.median(abs(x-median) for x in samples),'min_ms':min(samples),'max_ms':max(samples)})
    expected={','.join(map(str,s))+'/'+m for s in protocol['timing_shapes_bmkn'] for m in protocol['timing_modes']}
    if set(cells)!=expected:
        raise ValueError('Incomplete or extra timing cells')
    for cell in cells.values():
        if sorted(cell['seeds'])!=sorted(protocol['seeds']):
            raise ValueError('Incomplete seeds')
        cell['cell_ms']={m:gmean(x['median_ms'] for x in rows) for m,rows in cell['methods'].items()}
    return cells


def select(report,protocol):
    if report.get('prelaunch_passed') is not True or report.get('baseline_correctness') is not True:
        raise ValueError('Missing mandatory proof/baseline correctness')
    cells=summarize(report['timing'],protocol)
    incumbent='old_rattle';ledger=[]
    for threads in protocol['proposal_order']:
        method='native_'+str(threads)
        correct=report['candidate_correctness'].get(method) is True
        row={'proposal':method,'incumbent_before':incumbent,'strict_prelaunch_passed':True,'correctness_passed':correct}
        if not correct:
            row.update(decision='reject',reason='numerical or replay correctness gate failed')
        elif not all(method in x['cell_ms'] for x in cells.values()):
            row.update(decision='reject',reason='incomplete matched timing evidence')
        else:
            speedup=gmean(x['cell_ms'][incumbent]/x['cell_ms'][method] for x in cells.values())
            ratios={key:x['cell_ms'][method]/x['cell_ms'][incumbent] for key,x in cells.items()}
            accepted=(speedup>=protocol['acceptance']['minimum_geometric_speedup_over_incumbent'] and
                      max(ratios.values())<=protocol['acceptance']['maximum_any_cell_time_ratio_to_incumbent'])
            row.update(geometric_speedup_over_incumbent=speedup,cell_time_ratios=ratios,
                       worst_cell_time_ratio=max(ratios.values()),decision='admit' if accepted else 'reject',
                       reason='all fixed gates passed' if accepted else 'fixed speed or per-cell regression gate failed')
            if accepted:incumbent=method
        row['incumbent_after']=incumbent;ledger.append(row)
    selected_threads=int(incumbent.split('_')[1]) if incumbent.startswith('native_') else None
    ranked=['pytorch','old_rattle']+([incumbent] if selected_threads else [])
    def ranking(mode=None):
        subset=[c for c in cells.values() if mode is None or c['mode']==mode]
        result=[{'implementation':m,'score':100*gmean(c['cell_ms']['pytorch']/c['cell_ms'][m] for c in subset)} for m in ranked]
        return sorted(result,key=lambda x:x['score'],reverse=True)
    return {'schema':'rattle-gemm-fixed-selection-v1','qualified':selected_threads is not None,
            'selected_threads':selected_threads,'selected_method':incumbent,'ledger':ledger,'cells':cells,
            'combined_six_cell_ranking':ranking(),'matched_forward_and_gradients_ranking':ranking('forward_and_gradients'),
            'forward_operator_ranking':ranking('forward'),'protocol_sha256':report['protocol_sha256'],
            'prelaunch_sha256':report['prelaunch_sha256'],'gpu_report_sha256':None,
            'scope':protocol['formal_scope'],'no_dory_q4_or_whole_training_speed_claim':True}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('report',type=Path);ap.add_argument('--protocol',type=Path,default=Path(__file__).with_name('optimization_protocol.json'))
    ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    if args.output.exists():ap.error('Fresh selection output required')
    report=json.loads(args.report.read_text());protocol=json.loads(args.protocol.read_text())
    if report['protocol_sha256']!=hashlib.sha256(args.protocol.read_bytes()).hexdigest():raise ValueError('Protocol changed')
    result=select(report,protocol);result['gpu_report_sha256']=hashlib.sha256(args.report.read_bytes()).hexdigest()
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'qualified':result['qualified'],'selected_threads':result['selected_threads'],'ranking':result['combined_six_cell_ranking']}))

if __name__=='__main__':main()
