"""Distinct compact genuine merge-token Sakana-style K32 pilot. No raw NELBO comparison."""
import argparse,copy,hashlib,json,math,os,pathlib,random,time
import numpy as np
import torch
import torch.nn.functional as F
import run_faithful_sakana_k16_native_gpu as M
from run_sakana_k32_native_gpu import PureSakanaDBlockLM_K32 as D
P=pathlib.Path(__file__).resolve().parent
V=4096;B=2;T=32;K=32
ARMS=('standard','loop','huginn','diffusion_1pass','diffusion_2pass')
SEEDS=(6201,6202,6203)
THRESHOLDS=(10.,9.,8.,7.)
def need(x,msg):
 if not x:raise RuntimeError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(o):return sha(json.dumps(o,sort_keys=True).encode())
def read_data():
 root=P/'token_data';m=json.loads((root/'manifest.json').read_bytes())
 need(m['schema']=='wikitext-token-document.v1' and m['rank_prefix']==V and m['no_token_id_remap'] and m['exact_roundtrip_document_count']==731,'token provenance')
 raw=(root/'merge_ranks.json').read_bytes(); need(sha(raw)==m['merge_ranks_sha256'],'merge rank digest')
 ranks=json.loads(raw); print('token ranks type',type(ranks).__name__,flush=True)
 import base64
 need(isinstance(ranks,list) and len(ranks)==V,'rank artifact shape')
 lengths=np.zeros(V,dtype=np.int64)
 seen_ranks=set()
 for key,value in ranks:
  need(isinstance(value,int) and 0<=value<V and value not in seen_ranks,'unique rank')
  seen_ranks.add(value); lengths[value]=len(base64.b64decode(key,validate=True))
 need(lengths.size==V and np.all(lengths>0),'byte lengths')
 out={};seen=set()
 for split,meta in m['splits'].items():
  raw=(root/(split+'.u16')).read_bytes();need(sha(raw)==meta['token_sha256'],'token file identity')
  arr=np.frombuffer(raw,dtype='<u2');need(len(arr)==meta['tokens'] and int(arr.max())<V,'vocab/data length')
  docs=[]
  for d in meta['documents']:
   a,n,h=d['offset'],d['length'],d['source_sha256'];need(h not in seen,'doc overlap');seen.add(h)
   need(sha(raw[2*a:2*(a+n)])==d['token_sha256'],'doc digest')
   if n>=T+1:docs.append((a,n,h))
  out[split]=(arr,docs)
 return out,lengths,m
def choose(split,seed,n,one_per_doc=True):
 arr,docs=split;r=random.Random(seed)
 ds=docs.copy();r.shuffle(ds)
 return [(a+r.randrange(n0-T),h) for a,n0,h in ds[:n]] if one_per_doc else [(lambda d:(d[0]+r.randrange(d[1]-T),d[2]))(r.choice(docs)) for _ in range(n)]
def batch(split,plan,device):
 arr,_=split
 x=np.stack([arr[a:a+T] for a,h in plan]);y=np.stack([arr[a+1:a+T+1] for a,h in plan])
 return torch.as_tensor(x.astype('int64'),device=device),torch.as_tensor(y.astype('int64'),device=device)
def build(arm,device):
 if arm=='standard':return M.StandardARLM(K).to(device)
 if arm=='teacher':return M.StandardARLM(6).to(device)
 if arm=='loop':return M.LoopedARLM(K,K).to(device)
 if arm=='huginn':return M.LoopedARLM(K,4).to(device)
 return D().to(device)
def isdiff(arm):return arm.startswith('diffusion')
def sigmas():
 lo,hi=.05,5.;rho=7.
 s=[(hi**(1/rho)+(lo**(1/rho)-hi**(1/rho))*i/(K-1))**rho for i in range(K)]
 s[0]=hi;s[-1]=lo
 return s+[0.]
def full_diff(m,x,eps):
 h=m.encode_ctx(x);z=eps*5.; ss=sigmas()
 for a,b in zip(ss,ss[1:]):
  d=m.denoise_from_ctx(h,z,a)
  z=d if b==0 else M.sass_axpby(z,d,b/a,1-b/a)
 return m.coda_head(z)
@torch.no_grad()
def score(m,arm,data,plan,lengths,device,draws=4,extras=False):
 m.eval();start=time.perf_counter();r=torch.Generator().manual_seed(986321)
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
def repaired_onepass(m,x,y,i,candidate):
 """One differentiable forward, no extra Euler rollout. 25% z0 high + 25% target-free Gaussian + 50% original MSE-only."""
 y0=m.cb[y]; h=m.encode_ctx(x)
 if i%4==0:
  sigma=m.sigma_max;z=torch.zeros_like(y0);anchor=True
 elif i%4==2:
  sigma=m.sigma_max if candidate=='highnoise' else m.sigma_min*((m.sigma_max/m.sigma_min)**(((i//4)%8+float(torch.rand(1)))/8))
  z=torch.randn_like(y0)*sigma;anchor=True
 else:
  sigma=m.sigma_min*((m.sigma_max/m.sigma_min)**float(torch.rand(1)))
  z=M.sass_axpby(y0,torch.randn_like(y0),1.,sigma);anchor=False
 d=m.denoise_from_ctx(h,z,sigma)
 loss=F.mse_loss(d,y0)
 if anchor:loss=loss+F.cross_entropy(m.coda_head(d).reshape(-1,V),y.reshape(-1),reduction='none').mean()
 loss.backward();return float(loss.detach())
def train_step(m,arm,x,y,i,opt,candidate='highnoise'):
 opt.zero_grad(set_to_none=True)
 if arm=='diffusion_1pass':loss=repaired_onepass(m,x,y,i,candidate)
 elif arm=='diffusion_2pass':loss=m.step_2pass_detached(x,y,i)
 else:
  l=F.cross_entropy(m(x).reshape(-1,V),y.reshape(-1),reduction='none').mean();l.backward();loss=float(l.detach())
 need(math.isfinite(loss),'nonfinite loss')
 norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
 opt.step();return loss,float(norm)
def setup_gpu():
 M.SASS_DRV=M.VerdictDirectSassDriver(P/'cubins')
 M.GEMM_DRV=M.TiledGemmDriver(P/'cubins/rattle_gpu_k16.cubin',M.SASS_DRV.libcuda,M.SASS_DRV.ctx)
 # Real full head sliced forward/grad parity vs independent torch; bounded preflight.
 x=torch.randn(2,7,128,device='cuda',requires_grad=True); h=M.RattleLinear(128,V).cuda()
 y=h(x);g=torch.randn_like(y);y.backward(g);dx=x.grad.detach().clone();dw=h.weight.grad.detach().clone()
 a=x.detach().clone().requires_grad_();w=h.weight.detach().clone().requires_grad_();b=h.bias.detach().clone().requires_grad_();z=F.linear(a,w,b);z.backward(g)
 errs={'forward_max':float((y-z).abs().max()),'dx_rel':float((dx-a.grad).norm()/a.grad.norm()),'dw_rel':float((dw-w.grad).norm()/w.grad.norm())}
 need(errs['forward_max']<1e-4 and errs['dx_rel']<1e-5 and errs['dw_rel']<1e-5,'actual tiled head parity')
 return errs
def cpu_smoke():
 # CPU-only mathematical reference; not used in GPU benchmarks.
 orig=M.build_rope_cache
 M.build_rope_cache=lambda a,b,device:orig(a,b,torch.device('cpu'))
 M._RattleLinearFn.apply=lambda x,w,b:F.linear(x,w,b)
 M.sass_axpby=lambda x,z,a,b:x*a+z*b
 class R:
  def run_op(self,op,x,z,a,b): return x*a+z*b
 M.SASS_DRV=R()
 mask_checks=0
 for t in range(1,65):
  m=M.build_proved_2t_causal_mask(t,torch.device('cpu'))
  for q in range(2*t):
   for k in range(2*t):
    allowed=(k<t and k<=q) if q<t else (k<t and k<=q-t) or k==q
    need(float(m[q,k])== (0. if allowed else -math.inf),'strict causal mask')
    mask_checks+=1
 # Actual codebook shape sphere/rank; strict future input/other noisy token intervention.
 torch.manual_seed(6201);model=build('diffusion_1pass',torch.device('cpu'))
 c=model.cb;need(c.shape==(V,128) and float((c.square().mean(1)-1).abs().max())<1e-5,'sphere')
 x=torch.randint(0,V,(2,T));z=torch.randn(2,T,128);j=10
 with torch.no_grad():
  a=model.denoise_from_ctx(model.encode_ctx(x),z,2.)
  xx=x.clone();xx[:,j+1:]=(xx[:,j+1:]+1)%V;zz=z.clone();zz[:,j+1:]+=10
  b=model.denoise_from_ctx(model.encode_ctx(xx),zz,2.)
  need(float((a[:,:j+1]-b[:,:j+1]).abs().max())<2e-5,'future leakage')
  zz=z.clone();zz[:,j-1]+=10
  b=model.denoise_from_ctx(model.encode_ctx(x),zz,2.)
  need(float((a[:,j]-b[:,j]).abs().max())<2e-5,'other noisy leakage')
 for arm in ARMS:
  torch.manual_seed(6201);m=build(arm,torch.device('cpu'));opt=torch.optim.AdamW(m.parameters(),lr=3e-4)
  y=torch.randint(0,V,(2,T));loss,norm=train_step(m,arm,x,y,0,opt);print('cpu-smoke',arm,loss,norm,flush=True)
 print('mask checks',mask_checks,'CPU smoke only',flush=True)
def main():
 a=argparse.ArgumentParser();a.add_argument('--cpu-smoke',action='store_true');a.add_argument('--arm',choices=ARMS+('teacher',));a.add_argument('--candidate',choices=('highnoise','spread'),required=True);a.add_argument('--seed',type=int,default=6201);a.add_argument('--budget',type=float,default=60);a.add_argument('--out',type=pathlib.Path);z=a.parse_args()
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 if z.cpu_smoke:cpu_smoke();return
 need(os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8','workspace')
 torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
 start=time.perf_counter();parity=setup_gpu();device=torch.device('cuda');data,lengths,manifest=read_data()
 torch.manual_seed(z.seed);model=build(z.arm,device);opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01)
 devplan=choose(data['validation'],7711,16);testplan=choose(data['test'],8821,48)
 need(len(devplan)==16 and len(testplan)==48,'frozen doc count')
 # Equal docs/window IDs across arms; test is not used in training or selection.
 rng=random.Random(z.seed+111);arr,docs=data['train'];curve=[];eval_s=0.;train_start=time.perf_counter();plus=15.;step=0;best=float('inf');best_state=None;peak=0
 torch.cuda.reset_peak_memory_stats()
 while True:
  plan=[]
  for _ in range(B):
   a,n,h=rng.choice(docs);plan.append((a+rng.randrange(n-T),h))
  x,y=batch(data['train'],plan,device)
  loss,norm=train_step(model,z.arm,x,y,step,opt,z.candidate);step+=1;torch.cuda.synchronize()
  elapsed=time.perf_counter()-train_start-eval_s
  stop=elapsed>=z.budget or time.perf_counter()-start>=240
  if elapsed>=plus or stop:
   while elapsed>=plus:plus+=15
   peak=max(peak,torch.cuda.max_memory_allocated());t0=time.perf_counter();r=score(model,z.arm,data['validation'],devplan,lengths,device);eval_s+=time.perf_counter()-t0
   q={'step':step,'train_s':elapsed,'inclusive_s':time.perf_counter()-start,**r};curve.append(q)
   if r['bits_per_token']<best:best=r['bits_per_token'];best_state={k:v.cpu().clone() for k,v in model.state_dict().items()};best_step=step
   print('dev',z.arm,z.seed,step,elapsed,r['bits_per_token'],q['inclusive_s'],flush=True)
   torch.cuda.reset_peak_memory_stats()
  if stop:break
 train_s=time.perf_counter()-train_start-eval_s
 final=z.out.with_suffix('.final.pt');torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'arm':z.arm,'seed':z.seed,'step':step,'rng':rng.getstate(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state()},final)
 final_test=None # No test scores until candidate is frozen.
 model.load_state_dict(best_state);best_path=z.out.with_suffix('.best.pt');torch.save({'model':best_state,'arm':z.arm,'seed':z.seed,'step':best_step},best_path)
 best_test=None
 crossings={}
 for threshold in THRESHOLDS:
  # No interpolation; sustained: two consecutive fixed observations at or below threshold.
  hits=[curve[i] for i in range(1,len(curve)) if curve[i-1]['bits_per_token']<=threshold and curve[i]['bits_per_token']<=threshold]
  crossings[str(threshold)]=None if not hits else {k:hits[0][k] for k in ('train_s','inclusive_s','step')}
 result={'schema':'scagi.subword-sakana-k32.v1','arm':z.arm,'seed':z.seed,'candidate':z.candidate,'test_not_scored':True,'params':sum(p.numel() for p in model.parameters()),'train_s':train_s,'inclusive_s':time.perf_counter()-start,'steps':step,'bytes_or_tokens_per_step':'tokens','target_tokens':step*B*T,'peak_allocated':peak,'curve':curve,'sustained_crossing_inclusive':crossings,'final_test':final_test,'best_dev_test':best_test,'best_dev_step':best_step,'dev_plan_sha256':digest(devplan),'test_plan_sha256':digest(testplan),'token_manifest_sha256':sha((P/'token_data/manifest.json').read_bytes()),'workspace':os.environ['CUBLAS_WORKSPACE_CONFIG'],'head_parity':parity,'native_cubins':M.SASS_DRV.shas,'gemm_sha':M.GEMM_DRV.cubin_sha256,'native_sass_launches':M.SASS_DRV.launches,'native_gemm_launches':M.GEMM_DRV.launches,'final_sha256':sha(final.read_bytes()),'best_sha256':sha(best_path.read_bytes()),'theorem_scope':'strict mask and scoped FP32 source contracts; actual entire model and GEMM not formally proved'}
 z.out.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
 print('DONE DEV ONLY',z.arm,z.seed,z.candidate,best,result['inclusive_s'],flush=True)
if __name__=='__main__':main()

