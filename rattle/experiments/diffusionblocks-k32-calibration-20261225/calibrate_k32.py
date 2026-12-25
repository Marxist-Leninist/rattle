#!/usr/bin/env python3
"""Validation-only K32 detached2pass frozen-checkpoint comparison.
Run only on idle explicitly authorized existing GPU after other jobs finish.
"""
import argparse,hashlib,json,math,os,pathlib,random,sys,time
import numpy as np
from calibration_core import TAUS,document_nll,calibration_cv,paired_ci,history_docs,new_document_windows
EXPECTED={
 6201:'16828adad9a060554ad1b3f80867840fe3f597354aeadbcb2a828b313b679292',
 6202:'2b865583c12a6cd87f2c01bb610e173c0963338d5318aa5584a11f9d4d7fb202',
 6203:'40ee918d3e9da8efa6de145320c6112234756eaa7d6d25d6ad314609dc69f452'}
def hobj(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--peer-dir',required=True);p.add_argument('--out',required=True);p.add_argument('--seed',type=int,choices=EXPECTED,required=True);a=p.parse_args()
 peer=pathlib.Path(a.peer_dir).resolve();out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=False)
 # Import exact original K32 W32 implementation, NOT the wider modified one.
 expected_native='00963ec696b539af2adf7d83b33fc4008429c25fa85d9804372c2e290ff6b7e6'
 expected_model='a0b84105ead2a0f1628355a4790b1888434c735d845b252429865bff1a2a1e96'
 expected_train='ec933a27ee0b02f3815b6097b46ff681d308c441f41bcecd410e38a33464e62d'
 expected_ptx='491f5bf165b86fc026f16b411d1105de2f4134842ea1ba19a03cb5a5d78ef839'
 for f,h in [('native_v2.py',expected_native),('model_v2.py',expected_model),('train_k32_v2.py',expected_train),('db_kernels_v2.ptx',expected_ptx)]:
  assert hashlib.sha256((peer/f).read_bytes()).hexdigest()==h,f
 ckpath=peer/'results_k32'/f'k32-2pass-{a.seed}.best.pt'
 assert hashlib.sha256(ckpath.read_bytes()).hexdigest()==EXPECTED[a.seed]
 sys.path.insert(0,str(peer))
 import torch
 import native_v2 as native
 import train_k32_v2 as tr
 from model_v2 import ModelV2
 assert torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory==3895132160
 assert os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
 native.load(str(peer/'db_kernels_v2.ptx'));data=tr.read_data()
 assert [data[s][2] for s in ('train','validation','test')]==['893b2a7c2b9f9f64d505154744e7582c9b3206b8fc75b30890708602fc681962','8ef749789ca0693435d20b3f81d5638c19edcebc5a68586dcf09bdf47ef9542f','051133c722932681a9ff46675c9279c5a54c5a724a9ea7713814551521e78c6b']
 ck=torch.load(ckpath,map_location='cpu',weights_only=True);m=ModelV2('diffusion',32,64,32,32,a.seed).cuda();m.load_state_dict(ck['model']);m.eval()
 # No test scores or test labels are used before selection freeze.
 old_dev=history_docs(*data['validation'][:2],7711,16)
 old_test=history_docs(*data['test'][:2],8821,32)
 dev_ex={h for _,h in old_dev};test_ex={h for _,h in old_test}
 cal_plan=new_document_windows(data['validation'][1],dev_ex,19931,2)
 test_plan=new_document_windows(data['test'][1],test_ex,29931,2)
 assert len(cal_plan)>=30 and len(test_plan)>=20
 assert not {h for h,_ in cal_plan}&dev_ex and not {h for h,_ in test_plan}&test_ex
 assert not {h for h,_ in cal_plan}&{h for h,_ in test_plan}
 def batch_from_offsets(split,offsets):
  raw=data[split][0];x=np.stack([np.frombuffer(raw[i:i+32],dtype=np.uint8).astype(np.int64) for i in offsets]);y=np.stack([np.frombuffer(raw[i+1:i+33],dtype=np.uint8).astype(np.int64) for i in offsets]);return torch.from_numpy(x).cuda(),y
 def collect(split,items,M,noise_seed,legacy=False):
  ng=torch.Generator().manual_seed(noise_seed);bank={};timing=np.zeros(M,dtype=np.float64)
  with torch.no_grad():
   for key,offsets in items:
    x,y=batch_from_offsets(split,offsets);z=[]
    assert len(offsets)==2
    for draw in range(M):
     torch.cuda.synchronize();t0=time.perf_counter()
     eps=torch.randn((2,32,32),generator=ng).cuda()
     z.append(m.sample_logits(x,eps,32).detach().cpu().numpy().copy())
     torch.cuda.synchronize();timing[draw]+=time.perf_counter()-t0
    bank[key]=(np.stack(z),y)
  return bank, timing
 # Reproduce legacy 16 windows/M8 and actual PTX score arithmetic.
 legacy_items=[(str(i),[old_dev[j][0] for j in range(i,i+2)]) for i in range(0,16,2)]
 legacy,tlegacy=collect('validation',legacy_items,8,8611,legacy=True)
 legacy_z=np.concatenate([v[0] for v in legacy.values()],axis=1);legacy_y=np.concatenate([v[1] for v in legacy.values()],axis=0)
 old_scores=[];old_cpu=[];z_gpu=torch.from_numpy(legacy_z).cuda();y_gpu=torch.from_numpy(legacy_y).cuda()
 with torch.no_grad():
  for tau in TAUS:
   lp=native.scaled_log_softmax(z_gpu,tau=float(tau));chunks=[]
   for pos in range(0,16,8):chunks.append(native.mix_logprobs(lp[:,pos:pos+8].contiguous()))
   mix=torch.cat(chunks,dim=0);old_scores.append(float(-mix.gather(-1,y_gpu[...,None]).mean().item()))
   old_cpu.append(document_nll(legacy_z,legacy_y,float(tau),8))
 old_tau=float(TAUS[int(np.argmin(old_scores))]);old_ptx_cpu_max=float(np.max(np.abs(np.asarray(old_scores)-old_cpu)))
 del z_gpu,y_gpu,legacy,legacy_z,legacy_y
 print('legacy_tau',old_tau,'legacy_ptx_cpu_error',old_ptx_cpu_max,'cal_docs',len(cal_plan),'test_docs',len(test_plan),flush=True)
 cal,tcal=collect('validation',cal_plan,8,106931)
 docs=[h for h,_ in cal_plan];ls=np.asarray([[document_nll(cal[h][0],cal[h][1],float(t),8) for t in TAUS] for h in docs]);fit=calibration_cv(ls,docs,folds=4);new_tau=fit['tau']
 selection={'checkpoint_sha256':EXPECTED[a.seed],'seed':a.seed,'fit_m':8,'tau_grid':TAUS.tolist(),'legacy_old_tau':old_tau,'legacy_ptx_nll_by_tau':dict(zip(map(str,TAUS),old_scores)),'legacy_cpu_max_error_nats':old_ptx_cpu_max,'legacy_dev_document_count':len(dev_ex),'calibration_documents':len(cal_plan),'calibration_windows':2*len(cal_plan),'calibration_doc_plan_sha256':hobj(cal_plan),'known_legacy_dev_docs_excluded':sorted(dev_ex),'known_legacy_test_docs_excluded':sorted(test_ex),'calibration_noise_seed':106931,'test_noise_seed':206931,'fit':fit,'temperature_frozen_before_test':True,'legacy_collection_s':float(tlegacy.sum()),'calibration_collection_s':float(tcal.sum())}
 # Durable freeze receipt BEFORE any new test logits or targets.
 frozen=out/'temperature_selection.json';frozen.write_text(json.dumps(selection,indent=2,sort_keys=True)+'\n');freeze_hash=hashlib.sha256(frozen.read_bytes()).hexdigest()
 print('FROZEN',freeze_hash,'old',old_tau,'new',new_tau,flush=True)
 del cal,ls
 test,ttest=collect('test',test_plan,16,206931)
 methods={'raw':1.0,'legacy_small_dev':old_tau,'new_doc_regularized':new_tau}
 results={};tdocs=[h for h,_ in test_plan]
 for M in (1,4,16):
  t0=time.perf_counter();scores={name:[document_nll(test[h][0],test[h][1],tau,M) for h in tdocs] for name,tau in methods.items()}
  results[str(M)]={'methods':{name:{'tau':methods[name],'mean_doc_nll_nats':float(np.mean(v)),'bpb':float(np.mean(v)/math.log(2))} for name,v in scores.items()},'paired_old_minus_raw':paired_ci(scores['legacy_small_dev'],scores['raw']), 'paired_new_minus_raw':paired_ci(scores['new_doc_regularized'],scores['raw']), 'paired_new_minus_old':paired_ci(scores['new_doc_regularized'],scores['legacy_small_dev']), 'draw_collection_prefix_s':float(ttest[:M].sum()),'cpu_score_s':time.perf_counter()-t0}
 final={'selection_sha256':freeze_hash,'checkpoint_sha256':EXPECTED[a.seed],'seed':a.seed,'test_documents':len(tdocs),'test_windows':2*len(tdocs),'test_bytes':64*len(tdocs),'test_doc_plan_sha256':hobj(test_plan),'test_draw_seed':206931,'test_draw_prefixes':[1,4,16],'test_never_used_for_tau_fit':True,'test_disjoint_known_legacy_doc_hashes':True,'results':results,'diffusion_likelihood_exact':False,'interpretation':'Finite seeded probability average; not exact continuous diffusion marginal. Equal doc weighting, paired cluster bootstrap; CI conditional on these frozen draw seeds/model.'}
 (out/'paired_test.json').write_text(json.dumps(final,indent=2,sort_keys=True)+'\n')
 print('COMPLETE',json.dumps(final['results'],sort_keys=True),flush=True)
if __name__=='__main__':main()
