"""Frozen-panel W128 repair evaluation. Run only after all confirmations terminal."""
import hashlib,json,math,os,pathlib,random,sys,time
import numpy as np
import torch
import native_v2 as native
import train_k32_v2 as tr
from model_v2 import ModelV2
sys.path.insert(0,'/workspace/dot-k32-calibration-20261225')
from calibration_core import history_docs,new_document_windows,paired_ci
P=pathlib.Path(__file__).resolve().parent;BASE=pathlib.Path('/workspace/dot-w128-k32-20261225/results_w128')
OUT=P/'fresh_heldout';OUT.mkdir(exist_ok=False)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def objsha(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
assert os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
native.load(str(P/'db_kernels_v2.ptx'));data=tr.read_data();raw,docs,_=data['test']
old=history_docs(raw,docs,8821,32);oldh={h for _,h in old}
cal_plan=new_document_windows(docs,oldh,29931,2);cal={h:o for h,o in cal_plan}
rng=random.Random(991337);plan=[]
for a,n,h in docs:
 if h in oldh:continue
 # Fresh windows are document-disjoint from prior W128 panel and no overlap
 # with the separate K32-W32 calibration windows in these docs.
 candidates=[j for j in range(a,a+n-32) if all(j+33<=k or k+33<=j for k in cal.get(h,[]))]
 if candidates:plan.append((rng.choice(candidates),h))
assert len(plan)>=30 and not {h for _,h in plan}&oldh
freeze={'plan':plan,'doc_count':len(plan),'plan_sha256':objsha(plan),'prior_W128_test_doc_count':len(oldh),'disjoint_from_W128_prior_test_docs':True,'no_overlap_with_K32_W32_calibration_windows':True,'draws':4,'draw_seed':258112,'selection':'25% clean anchor fixed by 30s dev pilot; no test score used for candidate or checkpoint selection; both best and final measured'}
f=OUT/'frozen_plan.json';f.write_text(json.dumps(freeze,indent=2,sort_keys=True)+'\n');fs=sha(f)
print('FROZEN',len(plan),fs,flush=True)
def evalck(arm,seed,cp,expected):
 assert sha(cp)==expected
 c=torch.load(cp,map_location='cpu',weights_only=True)
 assert c['seed']==seed and c['arm']==arm and c['depth']==32
 m=ModelV2('standard' if arm=='standard' else 'diffusion',128,256,32,32,seed).cuda();m.load_state_dict(c['model']);m.eval()
 ng=torch.Generator().manual_seed(freeze['draw_seed']);rows=[];tt=time.perf_counter()
 with torch.no_grad():
  for i in range(0,len(plan),2):
   offs=[p for p,h in plan[i:i+2]]
   x=torch.from_numpy(np.stack([np.frombuffer(raw[p:p+32],dtype=np.uint8).astype(np.int64) for p in offs])).cuda()
   y=torch.from_numpy(np.stack([np.frombuffer(raw[p+1:p+33],dtype=np.uint8).astype(np.int64) for p in offs])).cuda()
   if arm=='standard':lp=native.scaled_log_softmax(tr.ar_forward(m,x),tau=1.)
   elif arm=='loop':
    eps=torch.randn((len(offs),32,128),generator=ng).cuda();lp=native.scaled_log_softmax(tr.loop_forward(m,x,eps),tau=1.)
   else:lp=m.sample_mixture_logp(x,ng,draws=4,tau=1.)
   rows.extend((-lp.gather(-1,y[...,None]).squeeze(-1).mean(1)).cpu().tolist())
 torch.cuda.synchronize();elapsed=time.perf_counter()-tt;del m,c
 assert len(rows)==len(plan) and all(math.isfinite(x) for x in rows)
 return {'checkpoint_sha256':expected,'document_nll_nats':rows,'bpb':float(np.mean(rows)/math.log(2)),'seconds':elapsed,'draws':1 if arm in ('standard','loop') else 4,'exact_deterministic_categorical':arm=='standard'}
records={}
for seed in (6201,6202,6203):
 for arm in ('standard','loop','diffusion_1pass_stable','diffusion_2pass_stable'):
  sources=[('original',BASE/f'w128-k32-{arm}-{seed}.json')]
  if arm.startswith('diffusion'):sources.append(('anchor',P/'results_anchor_confirm'/f'{arm}-anchor-{seed}.json'))
  for variant,jp in sources:
   j=json.loads(jp.read_bytes());assert j['seed']==seed and j['arm']==arm
   if variant=='anchor':assert j['test_not_evaluated'] and j['candidate']=='anchor'
   for kind in ('best','final'):
    key=f'{arm}-{seed}-{variant}-{kind}'; q=evalck(arm,seed,jp.with_suffix('.'+kind+'.pt'),j[kind+'_ckpt_sha256']);q['source_json_sha256']=sha(jp);q['frozen_plan_sha256']=fs
    records[key]=q; print(key,round(q['bpb'],5),round(q['seconds'],2),flush=True)
    (OUT/(key+'.json')).write_text(json.dumps(q,indent=2,sort_keys=True)+'\n')
  if arm.startswith('diffusion'):
   for kind in ('best','final'):
    x=records[f'{arm}-{seed}-anchor-{kind}'];y=records[f'{arm}-{seed}-original-{kind}'];q=paired_ci(x['document_nll_nats'],y['document_nll_nats'])
    (OUT/f'paired-{arm}-{seed}-{kind}.json').write_text(json.dumps(q,indent=2,sort_keys=True)+'\n')
summary={k:{'bpb':v['bpb'],'seconds':v['seconds']} for k,v in records.items()}
(OUT/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n');print('COMPLETE',len(records),flush=True)

