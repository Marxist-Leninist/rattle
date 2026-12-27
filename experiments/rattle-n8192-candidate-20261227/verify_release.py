#!/usr/bin/env python3
"""Offline integrity and result recomputation; never runs GPU code."""
import hashlib, itertools, json, math, statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def read(n): return json.loads((ROOT/n).read_text())
def check():
    manifest=read('RELEASE.json')
    actual={p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*') if p.is_file()}
    assert actual==set(manifest['files'])|{'RELEASE.json','SHA256SUMS.txt'},'unmanifested/missing file'
    for n,v in manifest['files'].items():
        raw=(ROOT/n).read_bytes()
        assert len(raw)==v['bytes'] and hashlib.sha256(raw).hexdigest()==v['sha256'],n
    p=read('candidate/protocol.json'); g=read('candidate/pre_gpu_gate.json'); r=read('candidate/gpu_report_v2.json')
    assert hashlib.sha256((ROOT/'candidate/protocol.json').read_bytes()).hexdigest()==r['protocol_sha256']=='5ea753d8a9cea6f564026d6f46ca1759f7ced2421020fed2a70ba1ab3b04bf79'
    assert g['passed'] and g['gpu_execution'] is False and g['scalar_guard_cases']==5832 and g['original_selector_cases']==26
    assert len(g['negative_controls_detected'])==7
    assert r['correctness_passed'] and r['production_selector_modified'] is False
    expected=set(itertools.product(p['seeds'],p['correctness_batches'],p['correctness_patterns']))
    assert {(c['seed'],c['B'],c['pattern']) for c in r['correctness']}==expected and len(r['correctness'])==45
    for c in r['correctness']:
        assert c['N']==8192 and set(c['methods'])==set(p['methods'])
        for v in c['methods'].values():
            assert v['passed'] and v['finite'] and v['canaries_intact'] and v['inputs_unchanged'] and v['all_masked_exact_zero']
            for key in ['max_abs_probability_error','max_abs_vjp_error','max_probability_sum_error','max_abs_vjp_row_sum']:
                assert math.isfinite(v[key]) and v[key]<=p['correctness_gate'][key]
    assert len(r['host_guard_rejected'])==8 and len(r['comparison_controls_detected'])==4
    assert {x['seed'] for x in r['timing']}==set(p['seeds']) and len(r['timing'])==3
    for row in r['timing']:
        assert row['B']==128 and row['N']==8192 and row['inputs_unchanged'] and row['canaries_intact']
        for v in row['methods'].values():
            ss=v['samples_us']; assert len(ss)==7 and all(math.isfinite(x) and x>0 for x in ss)
            median=statistics.median(ss)
            assert median==v['median_us'] and statistics.median(abs(x-median) for x in ss)==v['mad_us']
            assert min(ss)==v['min_us'] and max(ss)==v['max_us']
    indices={m:100*math.exp(statistics.mean(math.log(row['methods']['pytorch']['median_us']/row['methods'][m]['median_us']) for row in r['timing'])) for m in p['methods']}
    assert [v['implementation'] for v in r['combined_ranking']]==sorted(indices,key=lambda m:-indices[m])
    for rank,v in enumerate(r['combined_ranking'],1):
        assert v['rank']==rank and v['correctness_eligible'] and abs(v['index']-indices[v['implementation']])<1e-10
    promoted=all(row['methods']['candidate_n8192']['median_us']<=.99*row['methods'][m]['median_us'] for row in r['timing'] for m in ['unchanged_v2','pytorch'])
    assert r['promotion_gate_passed']==promoted and promoted and r['status']=='qualified_experimental_candidate'
    assert all(not o['competing_compute_pids'] for o in r['gpu_observations'])
    assert read('candidate/gpu_after.json')['compute_apps']==''
    failed=read('candidate/gpu_report.json'); assert failed['status']=='error' and failed['correctness']==[] and failed['timing']==[] and 'CUDA load: 201' in failed['error']
    build=read('candidate/out/build_receipt.json'); assert len(build['steps'])==7 and all(s['returncode']==0 for s in build['steps'])
    assert build['zero_unproved'] and build['zero_fallback'] and build['zero_global_axioms']
    old=read('base/extracted_sass_v2_specs.json'); new=read('candidate/extracted_sass_v2_specs.json')
    assert new['kernels'][:12]==old['kernels'] and len(new['kernels'])==13
    assert new['total_slots']==2936 and new['kernels'][12]['n_slots']==640
    for k in new['kernels']:
        raw=(ROOT/'candidate/out/cubins'/f"rattle_v2_{k['name']}.cubin").read_bytes()
        text=raw[k['text_offset']:k['text_offset']+k['text_bytes']]
        assert hashlib.sha256(raw).hexdigest()==k['cubin_sha256'] and hashlib.sha256(text).hexdigest()==k['text_sha256']
    prior=read('base/step4c_gpu_softmax_v2_review_report.json')
    original=next(x for x in prior['cuda_event_benchmark_graph_replay'] if x['B']==128 and x['N']==8192)
    old_time=original['rattle_fwd_us']+original['rattle_bwd_us']; torch_time=original['pytorch_fwd_us']+original['pytorch_aten_bwd_us']
    assert prior['device']=='NVIDIA GeForce GTX 1650' and old_time>torch_time
    evidence=read('benchmark_evidence.json'); assert len(evidence['rows'])==3 and all(row['result']['ok'] and not row['result']['errors'] for row in evidence['rows'])
    transfer=read('transfer_receipt.json'); assert transfer['gpu_lease_released'] and transfer['new_rentals']==0 and transfer['explicit_payload_bytes']==sum(t['bytes'] for t in transfer['transfers'])
    return {'passed':True,'files_checked':len(manifest['files']),'numerical_cases':45,'method_case_comparisons':135,'timed_seeds':3,'raw_timings':63,'ranking':r['combined_ranking'],'original_regression_percent':100*(old_time/torch_time-1),'production_selector_changed':False,'scope':'Offline integrity and result recomputation; no new GPU execution, no training inference.'}
if __name__=='__main__': print(json.dumps(check(),indent=2))
