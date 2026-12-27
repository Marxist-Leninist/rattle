#!/usr/bin/env python3
"""Synthetic selector rejection controls; these are not GPU benchmark results."""
import copy
import itertools
import json
from pathlib import Path
from select_candidate import select


def fixture(protocol):
    context={'protocol_sha256':'0'*64,'prelaunch_sha256':'1'*64,'artifact_sha256':{'synthetic_only':'2'*64}}
    methods=['old_rattle']+['native_'+str(t) for t in protocol['proposal_order']]
    report={'schema':'rattle-gemm-bounded-loop-report-v1','passed':True,'all_canaries':True,'errors':[],'close_errors':[],
            'prelaunch_passed':True,'baseline_correctness':True,'candidate_correctness':{m:True for m in methods[1:]},
            **context,'device':{'capability':[7,5],'name':'synthetic control, not hardware evidence'},
            'timing':[],'cases':[],'transpose_cases':[],'replay':[]}
    labels=['before_context','after_timing']+['before_timing_'+','.join(map(str,s))+'_seed'+str(seed) for s in protocol['timing_shapes_bmkn'] for seed in protocol['seeds']]
    report['gpu_observations']=[{'label':label,'own_pid':1,'competing_compute_pids':[]} for label in labels]
    def comp(count):return {'passed':True,'finite':True,'max_abs':0.0,'relative_l2':0.0,'elements':count}
    def core(shape,seed,method,replay=False):
        b,m,k,n=shape;cs={'forward':comp(b*m*n),'da':comp(b*m*k),'db':comp(b*k*n)}
        row={'shape':shape,'seed':seed,'method':method,'vs_fp64':copy.deepcopy(cs),'vs_pytorch':copy.deepcopy(cs),
             'passed':True,'inputs_unchanged':True,'canaries':True}
        row.update({k:True for k in (['same_captured_addresses','poison_rejected','stale_result_rejected','wrong_sign_rejected'] if replay else ['no_pytorch_arithmetic'])})
        return row
    for shape,seed,method in itertools.product(protocol['correctness_shapes_bmkn'],protocol['seeds'],methods):
        report['cases'].append(core(shape,seed,method))
    for shape,ta,tb,method in itertools.product(protocol['transpose_shapes_bmkn'],[0,1],[0,1],methods[1:]):
        b,m,k,n=shape
        report['transpose_cases'].append({'shape':shape,'ta':ta,'tb':tb,'method':method,'vs_fp64':comp(b*m*n),'vs_pytorch':comp(b*m*n),
                                           'passed':True,'inputs_unchanged':True,'canaries':True})
    for seed,method in itertools.product(protocol['replay_seeds'],methods):
        report['replay'].append(core(protocol['replay_shape_bmkn'],seed,method,True))
    for shape,mode,seed in itertools.product(protocol['timing_shapes_bmkn'],protocol['timing_modes'],protocol['seeds']):
        row={'shape':shape,'mode':mode,'seed':seed,'raw_wall_ms':{m:[v]*protocol['timing_trials'] for m,v in [('pytorch',1.0),('old_rattle',6.0),('native_128',3.0),('native_256',2.9)]}}
        report['timing'].append(row)
    reorder(report,protocol)
    return report,context


def reorder(report,protocol):
    for row in report['timing']:
        methods=list(row['raw_wall_ms']);orders=[]
        for trial in range(protocol['timing_trials']):
            shift=(protocol['seeds'].index(row['seed'])+trial)%len(methods);order=methods[shift:]+methods[:shift]
            orders.append(order[::-1] if trial%2 else order)
        row['order']=orders


def run_tests(protocol):
    base,context=fixture(protocol);controls=[]
    assert select(base,protocol,context)['selected_threads']==256
    changed=copy.deepcopy(base)
    for row in changed['timing']:
        value=3*1.06 if row['shape']==protocol['timing_shapes_bmkn'][0] and row['mode']==protocol['timing_modes'][0] else 3*0.8
        row['raw_wall_ms']['native_256']=[value]*protocol['timing_trials']
    assert select(changed,protocol,context)['selected_threads']==128
    controls.append({'name':'per_cell_regression_despite_combined_gain','rejected':True})
    changed=copy.deepcopy(base)
    row=next(r for r in changed['cases'] if r['method']=='native_256')
    row['vs_fp64']['da']['passed']=False;row['passed']=False;changed['candidate_correctness']['native_256']=False
    for row in changed['timing']:del row['raw_wall_ms']['native_256']
    reorder(changed,protocol)
    assert select(changed,protocol,context)['selected_threads']==128
    controls.append({'name':'honest_numerical_failure_excludes_fast_candidate','rejected':True})
    def reject(name,mutate):
        bad=copy.deepcopy(base);mutate(bad)
        try:select(bad,protocol,context)
        except (ValueError,KeyError,TypeError) as exc:controls.append({'name':name,'rejected':True,'error_type':type(exc).__name__,'reason':str(exc)})
        else:raise AssertionError('Malformed report accepted: '+name)
    reject('missing_proof',lambda r:r.update(prelaunch_passed=False))
    reject('failed_run',lambda r:r.update(passed=False))
    reject('failed_cleanup',lambda r:r.update(close_errors=['failure']))
    reject('recorded_error',lambda r:r.update(errors=['failure']))
    reject('failed_global_canary',lambda r:r.update(all_canaries=False))
    reject('changed_artifact',lambda r:r.update(artifact_sha256={'synthetic_only':'3'*64}))
    reject('changed_proof',lambda r:r.update(prelaunch_sha256='3'*64))
    reject('changed_protocol',lambda r:r.update(protocol_sha256='3'*64))
    reject('missing_device_observation',lambda r:r['gpu_observations'].pop())
    reject('competing_gpu_process',lambda r:r['gpu_observations'][0].update(competing_compute_pids=[9]))
    reject('missing_timing_seed',lambda r:r['timing'].pop())
    reject('duplicate_timing_seed',lambda r:r['timing'].append(copy.deepcopy(r['timing'][0])))
    reject('missing_method_in_seed',lambda r:r['timing'][0]['raw_wall_ms'].pop('native_128'))
    reject('extra_method_in_seed',lambda r:r['timing'][0]['raw_wall_ms'].update(unexpected=[1.0]*7))
    reject('missing_trial',lambda r:r['timing'][0]['raw_wall_ms']['native_128'].pop())
    reject('wrong_pair_order',lambda r:r['timing'][0]['order'][0].reverse())
    for value,name in [(0.0,'zero_time'),(-1.0,'negative_time'),(float('nan'),'nan_time'),(float('inf'),'infinite_time'),(True,'boolean_time')]:
        reject(name,lambda r,value=value:r['timing'][0]['raw_wall_ms']['native_128'].__setitem__(0,value))
    reject('missing_core_case',lambda r:r['cases'].pop())
    reject('duplicate_core_case',lambda r:r['cases'].append(copy.deepcopy(r['cases'][0])))
    reject('missing_gradient',lambda r:r['cases'][0]['vs_fp64'].pop('da'))
    reject('nonfinite_marked_passed',lambda r:r['cases'][0]['vs_fp64']['da'].update(finite=False))
    reject('bad_elements',lambda r:r['cases'][0]['vs_fp64']['da'].update(elements=1))
    reject('negative_error_metric',lambda r:r['cases'][0]['vs_fp64']['da'].update(max_abs=-1))
    reject('missing_transpose_case',lambda r:r['transpose_cases'].pop())
    reject('bad_transpose_type',lambda r:r['transpose_cases'][0].update(ta=True))
    reject('failed_case_canary',lambda r:r['cases'][0].update(canaries=False))
    reject('missing_replay_case',lambda r:r['replay'].pop())
    reject('failed_poison_control',lambda r:r['replay'][0].update(poison_rejected=False))
    reject('changed_capture_addresses',lambda r:r['replay'][0].update(same_captured_addresses=False))
    reject('failed_input_immutability',lambda r:r['cases'][0].update(inputs_unchanged=False))
    reject('false_candidate_summary',lambda r:r['candidate_correctness'].update(native_128=False))
    return controls


if __name__=='__main__':
    protocol=json.loads(Path(__file__).with_name('optimization_protocol.json').read_text())
    controls=run_tests(protocol)
    print(json.dumps({'passed':True,'kind':'synthetic admission controls, not GPU evidence','controls':controls},indent=2))
