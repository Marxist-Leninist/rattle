"""Frozen fresh 11-document panel, independent draw seed, no training or selection."""
import pathlib,json,hashlib,math,os,time
import numpy as np
import torch
import torch.nn.functional as F
import run_subword as S
from run_subword import B,T,V,batch,isdiff,full_diff
P=pathlib.Path(__file__).resolve().parent
@torch.no_grad()
def score(m,arm,data,plan,lengths,device,draws=4,extras=False):
 m.eval();start=time.perf_counter();r=torch.Generator().manual_seed(312519)
 nll=0.;one=0.;det=0.;nt=0;nb=0; rows=[]
 for i in range(0,len(plan),B):
  x,y=batch(data,plan[i:i+B],device)
  if isdiff(arm):
   lps=[]
   for _ in range(draws):
    eps=torch.randn((*x.shape,128),generator=r).to(device)
    lps.append(F.log_softmax(full_diff(m,x,eps),dim=-1).gather(-1,y[...,None]).squeeze(-1))
   lp=torch.logsumexp(torch.stack(lps),0)-math.log(draws)
   if extras:
    z=torch.zeros((*x.shape,128),device=device)
    det+=float(-F.log_softmax(full_diff(m,x,z),-1).gather(-1,y[...,None]).sum())
    h=m.encode_ctx(x);d=m.denoise_from_ctx(h,z,5.)
    one+=float(-F.log_softmax(m.coda_head(d),-1).gather(-1,y[...,None]).sum())
  else:lp=F.log_softmax(m(x),-1).gather(-1,y[...,None]).squeeze(-1)
  nll+=float(-lp.sum());nt+=y.numel();nb+=int(lengths[y.cpu().numpy()].sum())
  rows.extend((-lp.mean(1)).cpu().tolist())
 if device.type=='cuda':torch.cuda.synchronize()
 res={'nll_nats':nll,'tokens':nt,'bytes':nb,'bits_per_token':nll/math.log(2)/nt,'bits_per_target_byte':nll/math.log(2)/nb,'sec':time.perf_counter()-start,'draws':draws if isdiff(arm) else 1,'finite_categorical_mixture_not_continuous_marginal':isdiff(arm),'document_window_nll_nats':rows}
 if extras and isdiff(arm):res.update(one_step_bpt=one/math.log(2)/nt,deterministic_k32_bpt=det/math.log(2)/nt)
 m.train();return res


assert os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
planfile=P/'repair_confirm_plan.json'; assert S.sha(planfile.read_bytes())=='01884cfdd07c4c9b043accabca05033de06a7fe7228e2c18eeef0c322095f90e'
plan=json.loads(planfile.read_text());assert S.sha((P/'run_subword_repair.py').read_bytes())==plan['source_sha256']
panel=plan['fresh_test_plan']; assert S.digest(panel)==plan['fresh_test_plan_sha256'] and len(panel)==11
device=torch.device('cuda');parity=S.setup_gpu();data,lengths,manifest=S.read_data()
old=S.choose(data['test'],8821,48);assert S.digest(old)==plan['excluded_original_test_plan_sha256']
assert not ({h for _,h in panel}&({h for _,h in old}|set(plan['excluded_generation_doc_hashes'])))
out=P/'results_repair_confirm/fresh_comparison.json'; assert not out.exists()
r=[]
for seed in plan['seeds']:
 for variant,folder,prefix in [('original','results_subword','diffusion_1pass'),('spread','results_repair_confirm','spread')]:
  j=P/folder/f'{prefix}-{seed}.json';d=json.loads(j.read_text())
  if variant=='spread':assert d['test_not_scored'] and d['final_test'] is None and d['best_dev_test'] is None and d['candidate']=='spread'
  for kind in ('final','best'):
   cp=j.with_suffix('.'+kind+'.pt');assert S.sha(cp.read_bytes())==d[kind+'_sha256']
   model=S.build('diffusion_1pass',device);model.load_state_dict(torch.load(cp,map_location='cpu',weights_only=True)['model'])
   row=score(model,'diffusion_1pass',data['test'],panel,lengths,device,draws=4,extras=True)
   r.append({'variant':variant,'seed':seed,'state':kind,'checkpoint_sha256':d[kind+'_sha256'],**row})
   print(variant,seed,kind,row['bits_per_token'],flush=True);del model
assert len(r)==12 and len({(x['tokens'],x['bytes']) for x in r})==1
rows={ (x['variant'],x['seed'],x['state']):x for x in r};pairs=[]
for seed in plan['seeds']:
 for kind in ('final','best'):
  a,b=rows['original',seed,kind],rows['spread',seed,kind]
  delta=(np.asarray(b['document_window_nll_nats'])-np.asarray(a['document_window_nll_nats']))/math.log(2)
  rng=np.random.default_rng(38081);boots=delta[rng.integers(0,len(delta),(20000,len(delta)))].mean(axis=1)
  pairs.append({'seed':seed,'state':kind,'spread_minus_original_bpt':float(delta.mean()),'doc_bootstrap95_bpt':np.quantile(boots,[.025,.975]).tolist()})
out.write_text(json.dumps({'scope':'fresh subword panel only; no test selection; finite M4 categorical mixture not exact continuous marginal; fixed new common draw seed 312519','plan_sha256':S.sha(planfile.read_bytes()),'parity':parity,'rows':r,'paired_doc_bootstrap':pairs},indent=2,sort_keys=True)+'\n')
