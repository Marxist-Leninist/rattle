#!/usr/bin/env python3
"""Independently reanalyse saved direct-SASS training evidence, without a GPU."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import statistics
import numpy as np

EXPECTED_HARNESS = '5508627718287f619278b205c9714e4e2de978ef1f4ace8465f74751047d2895'
EXPECTED_RECEIPT = '759bbc5955e636d087e0a9972b04859ab9d37e73f31eec795890a2c23f1400af'
EXPECTED_CASES = [(64,16,4),(128,32,4),(256,64,4)]
EXPECTED_SEEDS = [101,202,303]


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--receipt',type=Path,required=True)
    parser.add_argument('--models',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    raw=args.receipt.read_bytes();r=json.loads(raw)
    errors=[]
    def check(ok,description):
        if not ok: errors.append(description)
    check(digest(raw)==EXPECTED_RECEIPT,'Unexpected physical receipt bytes')
    check(r['harness_sha256']==EXPECTED_HARNESS,'Unexpected harness hash')
    check(r['status']=='passed','Physical run did not pass')
    check(not r['cleanup_errors'],'Cleanup errors were recorded')
    check(r['steps']==192,'Unexpected training steps')
    check(r['seeds']==EXPECTED_SEEDS,'Unexpected seed declaration')
    check([(d['B'],d['D_including_bias'],d['outputs']) for d in r['cases_declared']]==EXPECTED_CASES,'Unexpected shape declaration')
    check(len(r['runs'])==9,'Expected nine training runs')
    seen=set();model_reviews=[]
    expected_calls={'0':0,'3':0,'12':0}
    update_count=0;additional_forward_losses=0
    worst_final_weight_difference=0.0
    worst_loss_ratio=0.0
    worst_fp64_replay_difference=0.0
    worst_one_step={k:0.0 for k in ['prediction','loss','gradient','parameter']}
    for run in r['runs']:
        B,D,O,seed=run['B'],run['D_including_bias'],run['outputs'],run['seed']
        key=(B,D,O,seed);check(key not in seen,'Duplicate training run');seen.add(key)
        check((B,D,O) in EXPECTED_CASES and seed in EXPECTED_SEEDS,'Unexpected run identity')
        check(run['status']=='passed' and run['canaries_ok'],'Run/canary failure')
        check(run['one_step']['passed'] and run['one_step']['canaries_ok'],'Recorded one-step failure')
        for name in ['torch_autograd','torch_manual']:
            for category in worst_one_step:
                item=run['one_step'][name][category]
                check(item['passed'],'Recorded one-step comparison rejected')
                check(math.isfinite(item['max_abs_error']),'Nonfinite one-step summary')
                check(item['atol']==2e-5 and item['rtol']==5e-4,'One-step tolerance changed')
                worst_one_step[category]=max(worst_one_step[category],item['max_abs_error'])
        check(run['finite_difference']['passed'] and run['finite_difference']['max_abs_difference']<=1e-7,'Finite-difference gate failure')
        check(run['initial_weights_nonzero'],'Zero initial weights')
        check(run['save_load_prediction_bitwise_equal'],'GPU save/load mismatch recorded')
        # Recreate the declared fixed input recipe independently of the harness.
        rng=np.random.default_rng(seed)
        teacher=(rng.normal(size=(O,D))/math.sqrt(D)).astype(np.float32)
        data=[]
        for rows in [B,2*B]:
            x=rng.normal(size=(rows,D)).astype(np.float32);x[:,-1]=1
            y=(teacher.astype(np.float64)@x.astype(np.float64).T+rng.normal(scale=0.02,size=(O,rows))).astype(np.float32)
            data.append((x,y))
        x,y=data[0];vx,vy=data[1]
        initial=(rng.normal(size=(O,D))*0.05).astype(np.float32)
        check(digest(x.tobytes()+y.tobytes()+vx.tobytes()+vy.tobytes()+initial.tobytes())==run['data_sha256'],'Input recipe hash mismatch')
        candidates=list(args.models.rglob(Path(run['saved_model']['path']).name))
        check(len(candidates)==1,'Missing/ambiguous saved checkpoint')
        if len(candidates)!=1: continue
        model_path=candidates[0];model_raw=model_path.read_bytes()
        check(digest(model_raw)==run['saved_model']['sha256'],'Saved model hash mismatch')
        check(len(model_raw)==run['saved_model']['bytes'],'Saved model length mismatch')
        weights={};replay={}
        with np.load(model_path,allow_pickle=False) as model:
            check(model['architecture'].tolist()==[D,O],'Checkpoint architecture mismatch')
            check(int(model['seed'])==seed,'Checkpoint seed mismatch')
            check(int(model['final_bias_input_column'])==D-1,'Checkpoint bias-column mismatch')
            metadata=json.loads(str(model['metadata']))
            check(metadata=={'objective':'MSE','optimizer':'SGD','lr':0.4,'steps':192,'training_batch':B},'Checkpoint training metadata mismatch')
            for name in ['rattle_direct_sass','pytorch_autograd','pytorch_manual']:
                w=model[name]
                weights[name]=w.copy()
                check(w.shape==(O,D) and w.dtype==np.float32 and np.all(np.isfinite(w)),'Invalid checkpoint weights')
                check(digest(np.ascontiguousarray(w).tobytes())==run['final_weights_sha256'][name],'Learned weight byte hash mismatch')
                recorded=run['training'][name]
                curve=recorded['curve']
                check([c['step'] for c in curve]==[0,32,64,96,128,160,192],'Unexpected curve evaluation steps')
                check(all(math.isfinite(c[k]) and c[k]>=0 for c in curve for k in ['train_loss','heldout_loss']),'Invalid learning curve values')
                ratio=curve[-1]['heldout_loss']/curve[0]['heldout_loss']
                check(ratio==recorded['final_to_initial_heldout_loss'] and ratio<0.1 and recorded['learned'],'Learning gate mismatch')
                movement=float(np.linalg.norm(w.astype(np.float64)-initial))
                check(math.isclose(movement,recorded['weight_change_l2'],rel_tol=1e-12,abs_tol=1e-12) and movement>0.1,'Weight movement mismatch')
                worst_loss_ratio=max(worst_loss_ratio,ratio)
                fp64_loss=float(np.mean((w.astype(np.float64)@vx.astype(np.float64).T-vy.astype(np.float64))**2))
                error=abs(fp64_loss-curve[-1]['heldout_loss'])
                worst_fp64_replay_difference=max(worst_fp64_replay_difference,error)
                check(error<=2e-5+5e-3*abs(curve[-1]['heldout_loss']),'Checkpoint FP64 heldout replay mismatch')
                replay[name]={'heldout_fp64_mse_from_saved_weights':fp64_loss,'recorded_gpu_heldout_mse':curve[-1]['heldout_loss'],'absolute_difference':error}
        for name in ['pytorch_autograd','pytorch_manual']:
            difference=float(np.max(np.abs(weights['rattle_direct_sass']-weights[name])))
            check(difference==run['final_parameter_comparison'][name] and difference<=2e-4,'Final parameter parity mismatch')
            worst_final_weight_difference=max(worst_final_weight_difference,difference)
        reference=run['training']['pytorch_autograd']['curve'][-1]['heldout_loss']
        for name in ['rattle_direct_sass','pytorch_manual']:
            loss=run['training'][name]['curve'][-1]['heldout_loss']
            check(abs(loss-reference)<=2e-5+5e-3*abs(reference),'Final heldout comparison mismatch')
        updates=1+r['steps']
        forwards=2*len(run['training']['rattle_direct_sass']['curve'])+2
        if 'wrong_update_sign_control' in run:
            bad=run['wrong_update_sign_control']
            check(bad['steps']==8 and bad['detected'] and bad['ratio']==bad['final_loss']/bad['initial_loss'] and bad['ratio']>2,'Wrong-sign control mismatch')
            updates+=bad['steps'];forwards+=4
        expected_calls['0']+=2*updates
        expected_calls['3']+=updates+forwards
        expected_calls['12']+=(2*O+2)*updates+(O+2)*forwards
        update_count+=updates;additional_forward_losses+=forwards
        model_reviews.append({'case':[B,D,O],'seed':seed,'checkpoint':str(model_path),'checkpoint_sha256':digest(model_raw),'replay':replay})
    check(seen=={(*shape,seed) for shape in EXPECTED_CASES for seed in EXPECTED_SEEDS},'Missing run combinations')
    check(len(r['timings'])==3,'Expected three timed cases')
    names=['rattle_direct_sass','pytorch_autograd','pytorch_manual']
    timing_rows=[];series_count=0;step_sample_count=0
    for t in r['timings']:
        B,D,O=t['B'],t['D_including_bias'],t['outputs']
        medians={};mads={}
        check(len(t['block_order'])==7 and all(sorted(order)==sorted(names) for order in t['block_order']),'Invalid timing arm order')
        for name in names:
            blocks=t['samples'][name];check(len(blocks)==7,'Expected seven timing blocks')
            means=[]
            for block in blocks:
                values=block['step_ms']
                check(len(values)==10 and all(math.isfinite(v) and v>0 for v in values),'Invalid raw full-step timing')
                check(statistics.mean(values)==block['mean_ms'] and statistics.median(values)==block['median_ms'],'Per-block timing arithmetic mismatch')
                means.append(statistics.mean(values));step_sample_count+=len(values)
            median=statistics.median(means);mad=statistics.median(abs(v-median) for v in means)
            s=t['summary'][name]
            check(median==s['median_block_mean_ms'] and mad==s['block_mean_mad_ms'] and min(means)==s['min_block_mean_ms'] and max(means)==s['max_block_mean_ms'],'Timing summary mismatch')
            medians[name]=median;mads[name]=mad;series_count+=1
        # Five warm-up steps per timing block are source-declared and not timed.
        updates=7*(5+10)
        expected_calls['0']+=2*updates;expected_calls['3']+=updates;expected_calls['12']+=(2*O+2)*updates
        update_count+=updates
        timing_rows.append({'B':B,'D_including_bias':D,'outputs':O,'median_full_step_ms':medians,'block_mean_mad_ms':mads,
            'rattle_vs_autograd_factor':medians['pytorch_autograd']/medians['rattle_direct_sass'],
            'rattle_vs_manual_factor':medians['pytorch_manual']/medians['rattle_direct_sass']})
    index=[]
    embedded={v['implementation']:v for v in r['combined_full_step_index']['ranking_best_to_worst']}
    for name in names:
        factors=[t['median_full_step_ms']['pytorch_autograd']/t['median_full_step_ms'][name] for t in timing_rows]
        score=100*math.exp(statistics.mean(math.log(v) for v in factors))
        check(score==embedded[name]['index'] and factors==embedded[name]['per_case_speed_factors'],'Combined index mismatch')
        index.append({'implementation':name,'combined_index':score,'per_case_speed_factors':factors})
    check(expected_calls==r['native_launch_counts'],'Native launch counts disagree with full orchestration')
    result={'schema':'rattle.direct-sass.training.independent-result-review.v1','status':'passed' if not errors else 'failed',
        'scope':'CPU-only reanalysis of saved physical receipt and checkpoint bytes; no GPU rerun.',
        'physical_receipt_sha256':digest(raw),'harness_sha256':r['harness_sha256'],
        'training_runs_verified':len(seen),'model_checkpoints_verified':len(model_reviews),
        'timing_series_verified':series_count,'raw_timed_steps_verified':step_sample_count,
        'combined_ranking_from_raw':sorted(index,key=lambda v:-v['combined_index']),
        'per_case_timing_from_raw':timing_rows,'worst_recorded_one_step_max_abs':worst_one_step,
        'maximum_final_parameter_difference':worst_final_weight_difference,'worst_final_to_initial_heldout_loss_ratio':worst_loss_ratio,
        'maximum_fp64_checkpoint_replay_loss_difference':worst_fp64_replay_difference,
        'native_update_steps_reconstructed':update_count,'additional_forward_loss_calls_reconstructed':additional_forward_losses,
        'native_launch_counts_reconstructed':expected_calls,'native_total_kernel_launches':sum(expected_calls.values()),
        'checkpoint_reviews':model_reviews,
        'notes':['Raw first-step GPU arrays are not retained; parity checks are checked for internal consistency with the recorded gates, not reconstructed from device arrays.',
                 'Saved weights independently reproduce held-out loss using a separately recreated fixed dataset and FP64 CPU matrix operations. The recorded GPU save/load bitwise-equality result is not rerun here.',
                 'All three shapes and all three seeds remain in the result. The timing index applies to these complete small affine-model steps on one GPU, not arbitrary models.',
                 'Manual-gradient PyTorch removes autograd overhead. Comparing its per-case times is necessary before attributing all gains to generated machine code.'],
        'errors':errors}
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:result[k] for k in ['status','training_runs_verified','model_checkpoints_verified','raw_timed_steps_verified','combined_ranking_from_raw','native_launch_counts_reconstructed','errors']},indent=2))
    return bool(errors)


if __name__=='__main__':
    raise SystemExit(main())
