#!/usr/bin/env python3
"""Deterministic fixed-gate selection; no compilation, GPU access or tuning."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics


def require(ok,message):
    if not ok:raise ValueError(message)


def context_from_files(directory):
    from rattle_native_gemm import verify_prelaunch
    p=Path(directory);admission=verify_prelaunch(p)
    return {'protocol_sha256':hashlib.sha256((p/'optimization_protocol.json').read_bytes()).hexdigest(),
            'prelaunch_sha256':hashlib.sha256((p/'prelaunch.json').read_bytes()).hexdigest(),
            'artifact_sha256':admission['files']}


def validate_report(report,protocol,context):
    require(report.get('schema')=='rattle-gemm-bounded-loop-report-v1','Unexpected report schema')
    require(report.get('prelaunch_passed') is True and report.get('baseline_correctness') is True,'Missing mandatory proof/baseline correctness')
    require(report.get('passed') is True and report.get('all_canaries') is True and report.get('errors')==[] and report.get('close_errors')==[],
            'GPU report incomplete or unsuccessful')
    for key in ('protocol_sha256','prelaunch_sha256','artifact_sha256'):
        require(report.get(key)==context[key],'Changed proof, protocol or artifact identity: '+key)
    candidates=['native_'+str(t) for t in protocol['proposal_order']]
    correctness=report['candidate_correctness']
    require(set(correctness)==set(candidates) and all(type(v) is bool for v in correctness.values()),'Missing candidate status')
    methods=['old_rattle']+candidates;derived={m:True for m in methods}
    require(report.get('device',{}).get('capability')==[7,5],'Missing sm75 hardware provenance')
    expected_observations={'before_context','after_timing'}|{'before_timing_'+','.join(map(str,s))+'_seed'+str(seed) for s in protocol['timing_shapes_bmkn'] for seed in protocol['seeds']}
    observations=report.get('gpu_observations',[])
    require(len(observations)==len(expected_observations) and {x.get('label') for x in observations}==expected_observations,'Incomplete device-state observations')
    for observation in observations:
        require(observation.get('competing_compute_pids')==[],'Competing GPU process during matched run')
        require(type(observation.get('own_pid')) is int and observation['own_pid']>0,'Missing process provenance')
    def comp(record,elements):
        require(type(record.get('passed')) is bool and type(record.get('finite')) is bool,'Missing numerical status')
        require(record.get('elements')==elements,'Comparison element count differs')
        if record['passed']:
            require(record['finite'] is True,'Nonfinite result marked passed')
            require(all(type(record.get(k)) in (int,float) and math.isfinite(record[k]) and record[k]>=0 for k in ('max_abs','relative_l2')),'Invalid numerical metrics')
        return record['passed']
    def core_row(row,replay=False):
        shape=row['shape'];require(len(shape)==4 and all(type(v) is int for v in shape),'Invalid correctness shape')
        b,m,k,n=shape;elements={'forward':b*m*n,'da':b*m*k,'db':b*k*n}
        flags=[]
        for group in ('vs_fp64','vs_pytorch'):
            require(set(row[group])==set(elements),'Missing matrix comparison')
            flags.extend(comp(row[group][name],count) for name,count in elements.items())
        names=['inputs_unchanged','canaries']+(['same_captured_addresses','poison_rejected','stale_result_rejected','wrong_sign_rejected'] if replay else ['no_pytorch_arithmetic'])
        require(all(type(row.get(name)) is bool for name in names),'Missing memory/replay/fallback result')
        require(row['canaries'] is True,'Any allocation-canary failure prohibits ranking')
        flags.extend(row[name] for name in names)
        require(type(row.get('passed')) is bool and row['passed']==all(flags),'Inconsistent correctness aggregate')
        return all(flags)
    def coverage(rows,expected,keyfn,check):
        seen=set()
        for row in rows:
            key=keyfn(row)
            require(key in expected and key not in seen,'Missing, duplicate or unexpected correctness cell')
            seen.add(key);derived[row['method']] &= check(row)
        require(seen==expected,'Incomplete correctness coverage')
    expected={(tuple(s),seed,m) for s in protocol['correctness_shapes_bmkn'] for seed in protocol['seeds'] for m in methods}
    coverage(report['cases'],expected,lambda r:(tuple(r['shape']),r['seed'],r['method']),core_row)
    def transpose_row(row):
        require(len(row['shape'])==4 and all(type(v) is int for v in row['shape']),'Invalid transpose shape')
        require(type(row.get('ta')) is int and type(row.get('tb')) is int,'Invalid transpose flags')
        b,m,k,n=row['shape'];flags=[comp(row['vs_fp64'],b*m*n),comp(row['vs_pytorch'],b*m*n)]
        require(type(row.get('inputs_unchanged')) is bool and row.get('canaries') is True,'Missing transpose memory checks')
        flags += [row['inputs_unchanged'],row['canaries']]
        require(type(row.get('passed')) is bool and row['passed']==all(flags),'Inconsistent transpose aggregate')
        return all(flags)
    expected={(tuple(s),ta,tb,m) for s in protocol['transpose_shapes_bmkn'] for ta in (0,1) for tb in (0,1) for m in candidates}
    coverage(report['transpose_cases'],expected,lambda r:(tuple(r['shape']),r['ta'],r['tb'],r['method']),transpose_row)
    expected={(tuple(protocol['replay_shape_bmkn']),seed,m) for seed in protocol['replay_seeds'] for m in methods}
    coverage(report['replay'],expected,lambda r:(tuple(r['shape']),r['seed'],r['method']),lambda r:core_row(r,True))
    require(derived['old_rattle'] is True,'Baseline correctness summary contradicts cases')
    require({m:derived[m] for m in candidates}==correctness,'Candidate status contradicts complete numerical/replay evidence')
    return correctness


def gmean(values):
    values=list(values)
    if not values or any(not math.isfinite(v) or v<=0 for v in values):
        raise ValueError('Geometric mean requires positive finite measured values')
    return math.exp(statistics.mean(math.log(v) for v in values))


def summarize(raw,protocol,correctness):
    methods=['pytorch','old_rattle']+['native_'+str(t) for t in protocol['proposal_order'] if correctness['native_'+str(t)]]
    cells={}
    for row in raw:
        require(len(row['shape'])==4 and all(type(x) is int for x in row['shape']) and type(row['seed']) is int,'Invalid timing shape or seed')
        require(row['seed'] in protocol['seeds'],'Unexpected timing seed')
        require(set(row['raw_wall_ms'])==set(methods),'Missing or unexpected method within a matched seed')
        expected=[]
        for trial in range(protocol['timing_trials']):
            shift=(protocol['seeds'].index(row['seed'])+trial)%len(methods)
            order=methods[shift:]+methods[:shift]
            expected.append(order[::-1] if trial%2 else order)
        require(row.get('order')==expected,'Unmatched paired trial order')
        key=','.join(map(str,row['shape']))+'/'+row['mode']
        cell=cells.setdefault(key,{'shape':row['shape'],'mode':row['mode'],'seeds':[],'methods':{}})
        if row['seed'] in cell['seeds']:
            raise ValueError('Duplicate cell seed')
        cell['seeds'].append(row['seed'])
        for method,samples in row['raw_wall_ms'].items():
            require(all(type(x) in (int,float) and math.isfinite(x) and x>0 for x in samples),'Invalid wall timing')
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


def select(report,protocol,context):
    correctness=validate_report(report,protocol,context)
    cells=summarize(report['timing'],protocol,correctness)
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
            'measured_device':report['device'],
            'scope':protocol['formal_scope'],'no_dory_q4_or_whole_training_speed_claim':True}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('report',type=Path);ap.add_argument('--protocol',type=Path,default=Path(__file__).with_name('optimization_protocol.json'))
    ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    if args.output.exists():ap.error('Fresh selection output required')
    report=json.loads(args.report.read_text());protocol=json.loads(args.protocol.read_text())
    if report['protocol_sha256']!=hashlib.sha256(args.protocol.read_bytes()).hexdigest():raise ValueError('Protocol changed')
    result=select(report,protocol,context_from_files(args.protocol.parent));result['gpu_report_sha256']=hashlib.sha256(args.report.read_bytes()).hexdigest()
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'qualified':result['qualified'],'selected_threads':result['selected_threads'],'ranking':result['combined_six_cell_ranking']}))

if __name__=='__main__':main()
