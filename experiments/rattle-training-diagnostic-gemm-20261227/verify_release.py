#!/usr/bin/env python3
"""Check artifact identities and receipt semantics without rerunning a GPU job.

This verifies the saved evidence, not the physical truth of arbitrary receipts.
Sources and exact emitted binaries are included for independent reruns.
"""
from pathlib import Path
import copy, hashlib, itertools, json, math, statistics

ROOT=Path(__file__).resolve().parent
SHAPES=[(1,3,5,7),(2,5,7,3),(3,1,1,1),(2,17,33,9),
        (1,7,1024,3),(1,3,1025,5),(2,3,2051,3),(1,1025,7,3)]
TIMED=[(2,8,16,16),(2,16,32,24),(1,32,64,32)]
SEEDS=[101,202,303]
class InvalidEvidence(ValueError):pass
def need(value,message):
    if not value:raise InvalidEvidence(message)
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def close(a,b):return math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-14)
def load(name):
    def bad(x):raise InvalidEvidence('Nonfinite JSON value: '+x)
    return json.loads((ROOT/name).read_text(),parse_constant=bad)
def finite_tree(value):
    if isinstance(value,float):need(math.isfinite(value),'Nonfinite metric')
    elif isinstance(value,dict):
        for v in value.values():finite_tree(v)
    elif isinstance(value,list):
        for v in value:finite_tree(v)

def validate_paired(report,original):
    finite_tree(report);finite_tree(original)
    need(original['status']=='failed','Original qualification must remain failed')
    need(original['combined_index']['eligible'] is False and original['combined_index']['hybrid_index'] is None,'Original speed gate changed')
    need(report['original_qualification']=='failed; unchanged' and report['combined_speed_index'] is None,'Diagnostic promoted qualification')
    p=report['protocol'];need(p['cases']==[32,64,128] and p['seeds']==SEEDS and p['steps']==512,'Paired protocol changed')
    need(p['probe_steps']==list(range(0,513,16)) and p['live_trajectories']==['pytorch','hybrid'],'Probe coverage changed')
    need(p['ranking'] is None,'Unmeasured diagnostic rank')
    need(report['status']=='passed' and not report['errors'] and report['runtime_closed'] is True,'Diagnostic did not finish cleanly')
    thresholds=original['protocol']['thresholds'];need(report['original_thresholds']==thresholds,'Original numerical gate changed')
    old={(r['case']['sequence'],r['seed']):r for r in original['runs']}
    expected=set(itertools.product([32,64,128],SEEDS))
    need(len(report['runs'])==9 and {(r['sequence'],r['seed']) for r in report['runs']}==expected,'Missing or duplicate diagnostic runs')
    failed=old[(128,101)]
    need(failed['gates']['matched_learning_curves'] is False,'Original failed curve hidden')
    need(close(failed['curve_comparison']['mean_absolute_train_loss_difference'],0.0367486288944292),'Original failed curve changed')
    need(thresholds['mean_absolute_train_loss_difference_max']==0.03,'Curve tolerance changed')
    probes=[]
    for run in report['runs']:
        oldrun=old[(run['sequence'],run['seed'])]
        for key in ['train_inputs','train_labels','batch_indices','initial_state']:
            need(run['hashes'][key]==oldrun['hashes'][key],'Original data/batches/weights identity mismatch')
        need(run['status']=='local_parity_passed' and run['local_parity_passed'] is True,'Run parity failure')
        need(len(run['probes'])==66 and {(v['step'],v['source_trajectory']) for v in run['probes']}==set(itertools.product(range(0,513,16),['pytorch','hybrid'])),'Missing or duplicate probes')
        for probe in run['probes']:
            need(all(probe[k] is True for k in ['finite','optimizer_steps_match','isolation_passed','passed']),'Probe gate failure')
            need(probe['live_state_before_sha256']==probe['live_state_after_sha256'],'Live state modified by probe')
            need(0<=probe['loss_absolute_difference']<=thresholds['loss_abs'],'Same-state loss gate failure')
            for group,t in [('logits','logits'),('input_gradient','gradient')]:
                c=probe[group];need(c['passed'] is True and c['finite'] is True,'Tensor check failed')
                need(c['atol']==thresholds[t+'_atol'] and c['rtol']==thresholds[t+'_rtol'],'Tensor tolerance changed')
            for group in ['parameter_gradients','next_parameters']:
                c=probe[group];need(c['count']==17 and c['passed'] is True and not c['failures'],'Parameter coverage/gate failure')
        for arm in ['pytorch','hybrid']:need(len(run['losses'][arm])==512,'Incomplete live trajectory')
        mean=statistics.mean(abs(a-b) for a,b in zip(run['losses']['pytorch'],run['losses']['hybrid']))
        need(close(mean,run['free_running_mean_absolute_loss_difference']),'Incorrect trajectory summary')
        probes.extend(run['probes'])
    summary={'runs':9,'probes':594,'local_passed':594,'isolation_passed':594,
             'maximum_same_state_loss_difference':max(x['loss_absolute_difference'] for x in probes)}
    need(report['summary']==summary,'Incorrect probe aggregate')
    controls=report['checker_controls'];need(controls['passed'] is True and len(controls['cases'])==4,'Missing checker controls')
    need(all(all(v.values()) for v in controls['cases'].values()),'Checker mutation escaped')
    isolation=report['isolation_selftest']
    need(isolation['passed'] is True and isolation['checks_nonempty_momentum'] is True and isolation['checks_existing_live_gradients'] is True,'Stateful isolation self-test missing')
    need(isolation['live_state_before_sha256']==isolation['live_state_after_sha256'],'Self-test changed live state')
    return summary

def check_numerics(cases,expected):
    need(len(cases)==len(expected) and {(tuple(c['shape']),c['seed']) for c in cases}==expected,'GPU shape/seed coverage changed')
    for c in cases:
        need(all(c[k] is True for k in ['passed','inputs_unchanged','canaries','no_pytorch_arithmetic_in_candidate']),'GPU correctness/bounds/fallback gate failed')
        for group in ['vs_torch','vs_fp64']:
            need(set(c[group])=={'forward','da','db'},'Missing output or gradient')
            for v in c[group].values():
                need(v['passed'] is True and v['atol']==3e-4 and v['rtol']==3e-4,'Numerical check failed or tolerance changed')
                need(v['max_absolute_difference']>=0 and v['relative_l2_difference']>=0,'Invalid error metric')

def validate_gemm(gpu,cpu,supplement):
    for r in [gpu,cpu,supplement]:finite_tree(r);need(r['passed'] is True and not r['errors'],'Incomplete qualification')
    need(not gpu['close_errors'] and not supplement['close_errors'] and gpu['all_canaries'] is True,'Runtime close/bounds error')
    need(gpu['protocol']['numerical_modes']==[0,12] and gpu['protocol']['fallback']=='none','Arithmetic path changed')
    need(gpu['protocol']['k_tile']==1024 and gpu['protocol']['row_tile']==128,'Dispatch limits changed')
    check_numerics(gpu['cases'],set(itertools.product(SHAPES,SEEDS)))
    check_numerics(supplement['cases'],{(s,101) for s in TIMED})
    need(supplement['source_sha256']==gpu['source_sha256'],'Supplement source differs')
    need(supplement['protocol']['seed']==101 and supplement['protocol']['shapes']==[list(s) for s in TIMED],'Supplement protocol changed')
    c=cpu['cpu'];need(c['passed'] is True,'CPU layout failure')
    need(len(c['cases'])==24 and all(v['passed'] and v['inputs_unchanged'] for v in c['cases']),'CPU cases incomplete')
    need(len(c['negative']['checks'])==12 and all(v['rejected'] for v in c['negative']['checks']) and c['negative']['numerical_launches_during_rejections']==0,'Negative dispatch guard failed')
    need(len(c['tile_partition_checks'])==26 and all(v['passed'] for v in c['tile_partition_checks']),'Tile boundaries incomplete')
    timing=gpu['timing'];need(len(timing['cases'])==3 and [tuple(v['shape']) for v in timing['cases']]==TIMED and timing['trials']==5,'Timing protocol changed')
    ratios=[]
    for c in timing['cases']:
        raw=c['raw_wall_ms'];need(set(raw)=={'pytorch','rattle'} and all(len(a)==5 and all(x>0 for x in a) for a in raw.values()),'Missing or invalid timing sample')
        ratio=statistics.median(raw['pytorch'])/statistics.median(raw['rattle'])
        need(close(ratio,c['pytorch_over_rattle_ratio']),'Timing ratio mismatch');ratios.append(ratio)
    index=100*math.exp(statistics.mean(math.log(v) for v in ratios))
    rank=timing['combined_index']['ranking']
    need(len(rank)==2 and rank[0]['implementation']=='PyTorch batched matrix operations' and rank[0]['score']==100,'Baseline/ranking changed')
    need(rank[1]['implementation']=='Rattle bounded-matvec GEMM composition' and close(rank[1]['score'],index),'Combined index mismatch')
    return {'gpu_cases':24,'supplemental_timed_shape_cases':3,'cpu_cases':24,
            'negative_cases':12,'tile_boundary_checks':26,'combined_operator_index':index}

def mutation_checks(paired,original,gpu,cpu,supplement):
    checks=[]
    mutations=[('promote_failed_curve',lambda r:r.update(original_qualification='passed')),
               ('invent_diagnostic_speed',lambda r:r.update(combined_speed_index=101)),
               ('drop_probe',lambda r:r['runs'][0]['probes'].pop()),
               ('change_live_state',lambda r:r['runs'][0]['probes'][0].update(live_state_after_sha256='0'*64)),
               ('exceed_loss_gate',lambda r:r['runs'][0]['probes'][0].update(loss_absolute_difference=0.1)),
               ('change_data_identity',lambda r:r['runs'][0]['hashes'].update(train_inputs='0'*64))]
    for name,change in mutations:
        r=copy.deepcopy(paired);change(r)
        try:validate_paired(r,original)
        except InvalidEvidence:checks.append(name)
        else:raise InvalidEvidence('Receipt mutation escaped: '+name)
    for name,change in [('inflate_operator_index',lambda r:r['timing']['combined_index']['ranking'][1].update(score=200)),
                        ('drop_gpu_case',lambda r:r['cases'].pop())]:
        r=copy.deepcopy(gpu);change(r)
        try:validate_gemm(r,cpu,supplement)
        except InvalidEvidence:checks.append(name)
        else:raise InvalidEvidence('Receipt mutation escaped: '+name)
    return checks

def main():
    manifest=load('RELEASE.json');declared=manifest['files']
    observed={str(p.relative_to(ROOT)) for p in ROOT.rglob('*') if p.is_file()}
    need(observed==set(declared)|{'RELEASE.json','SHA256SUMS.txt'},'Manifest file inventory differs')
    for name,info in declared.items():
        path=ROOT/name;need(not path.is_symlink() and path.stat().st_size==info['bytes'] and digest(path)==info['sha256'],'Manifest mismatch: '+name)
    paired=load('paired/results/paired_state_report.json');original=load('paired/original/hybrid_training_report.json')
    gpu=load('gemm/gpu_result.json');cpu=load('gemm/rattle_gemm_cpu.json');supplement=load('gemm/timed_shape_correctness.json')
    need(digest(ROOT/'paired/rattle_paired_state_audit.py')==paired['sources']['diagnostic'],'Diagnostic source differs')
    for name,h in paired['sources']['original'].items():need(digest(ROOT/'paired/original'/name)==h,'Original source differs')
    need(digest(ROOT/'paired/inputs/rattle_emitted_v2_meta.json')==paired['input_provenance']['metadata_sha256'],'Softmax metadata differs')
    for name,h in paired['input_provenance']['input_cubin_sha256'].items():need(digest(ROOT/'paired/inputs/cubins'/name)==h,'Softmax cubin differs')
    need(load('paired/results/protocol_before_execution.json')['protocol']==paired['protocol'],'Paired registration changed')
    for name,h in gpu['source_sha256'].items():need(digest(ROOT/'gemm'/name)==h and cpu['source_sha256'][name]==h,'GEMM source differs')
    need(digest(ROOT/'gemm/train_direct_sass.py')=='5508627718287f619278b205c9714e4e2de978ef1f4ace8465f74751047d2895','Pinned numerical driver differs')
    for name,h in gpu['kernel_identities'].items():need(digest(ROOT/'gemm/inputs'/name)==h['sha256'],'Emitted binary differs')
    need(supplement['base_report_sha256']==digest(ROOT/'gemm/gpu_result.json'),'Supplement base receipt differs')
    need(supplement['supplement_sha256']==digest(ROOT/'gemm/verify_gemm_timing_shapes.py'),'Supplement source differs')
    need(load('gemm/gpu_result_protocol.json')['protocol']==gpu['protocol'],'GEMM registration changed')
    need(load('gemm/copy_abi_check.json')['passed'] is True,'CUDA copy ABI mismatch')
    for row in load('benchmark_evidence.json')['rows']:need(row['result']['ok'] is True and not row['result']['errors'],'Evidence normalization failed')
    a=validate_paired(paired,original);b=validate_gemm(gpu,cpu,supplement)
    rejected=mutation_checks(paired,original,gpu,cpu,supplement)
    print(json.dumps({'passed':True,'paired':a,'gemm':b,'receipt_mutations_rejected':rejected,
      'scope':'Saved artifact and receipt consistency verification; not a fresh GPU run or formal proof.'},indent=2))

if __name__=='__main__':main()
