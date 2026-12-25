"""Deterministic matched WikiText byte language experiment.
Run one process per (arm,width,protocol,seed), CUDA only; no network.
"""
import argparse,pathlib,json,hashlib,time,resource,random,math,os
import torch
import torch.nn.functional as F
import native
from model import Model
DATA=pathlib.Path(os.environ['DB_DATA'])
T=32;B=2;K=16;EVAL_DRAWS=4;QUALITY_TARGET_BPB=5.25
SEEDS=(6201,6202,6203)
def need(x,m):
 if not x:raise RuntimeError(m)
def read_data():
 m=json.loads((DATA/'manifest.json').read_bytes());out={}
 need(m['schema']=='wikitext-byte-document.v1','dataset provenance')
 seen=set()
 for split,f in [('train','train.bin'),('validation','validation.bin'),('test','test.bin')]:
  meta=m['splits'][split];raw=(DATA/f).read_bytes()
  need(hashlib.sha256(raw).hexdigest()==meta['sha256'],'exact dataset sha')
  docs=[]
  for d in meta['documents']:
   start=d['offset'];n=d['length'];b=raw[start:start+n];need(len(b)==n and hashlib.sha256(b).hexdigest()==d['sha256'],'document digest')
   need(d['sha256'] not in seen,'duplicate document');seen.add(d['sha256'])
   if n>=T+1:docs.append((start,n,d['sha256']))
  need(bool(docs),'eligible documents');out[split]=(raw,docs,meta['sha256'])
 return out
def sample(split,rng,count=B):
 raw,docs,_=split;xx=[];yy=[];offset=[]
 for _ in range(count):
  start,n,h=docs[rng.randrange(len(docs))];p=start+rng.randrange(n-T)
  row=raw[p:p+T+1];xx.append(list(row[:-1]));yy.append(list(row[1:]));offset.append([p,h])
 return torch.tensor(xx,dtype=torch.long),torch.tensor(yy,dtype=torch.long),offset
def sigma_draw(g,b):
 # Rejection sample truncated EDM lognormal, independent per sequence.
 out=[]
 while len(out)<b:
  s=math.exp(-1.2+1.2*float(torch.randn((),generator=g)))
  if .002<=s<=80.:out.append(s)
 return torch.tensor(out,dtype=torch.float32)
def flop_step(arm,w,h):
 seq=T if arm=='standard' else 2*T
 blocks=1 if arm=='diffusion' else K
 block_mac=B*seq*(4*w*w+2*w*h)+2*B*seq*seq*w
 head_mac=B*T*w*256
 # forward + two backward matmuls for each projection/attention product.
 return 6*(blocks*block_mac+head_mac)
def count_flops(c):
 return 2*sum(v for k,v in c.items() if k in ('linear_fwd_mac','linear_bwd_mac','attention_matmul_fwd_mac','attention_matmul_bwd_est_mac'))
def io():
 out={}
 for s in pathlib.Path('/proc/self/io').read_text().splitlines():
  k,v=s.split(':');out[k]=int(v)
 return out
def differences(a,b):return {k:b[k]-a[k] for k in a}
def logp(model,x,g):
 if model.arm=='standard':return F.log_softmax(model.ar(x),dim=-1)
 lp=[]
 for _ in range(EVAL_DRAWS):
  e=torch.randn((x.shape[0],x.shape[1],model.w),generator=g).cuda()
  logits=model.loop(x,e) if model.arm=='loop' else model.sample_logits(x,e,K)
  lp.append(F.log_softmax(logits,dim=-1))
 return torch.logsumexp(torch.stack(lp),dim=0)-math.log(EVAL_DRAWS)
def evaluate(m,split,seed,windows):
 d=random.Random(seed);ng=torch.Generator().manual_seed(seed+900);n=0;loss=0.;correct=0;offsets=[]
 m.eval();native.reset();t=time.perf_counter()
 with torch.no_grad():
  for _ in range(windows//B):
   x,y,off=sample(split,d);x=x.cuda();y=y.cuda();lp=logp(m,x,ng);n+=y.numel();loss+=(-lp.gather(-1,y[...,None]).sum()).item();correct+=(lp.argmax(-1)==y).sum().item();offsets+=off
 return {'predictive_nll_nats':loss/n,'predictive_bpb':loss/n/math.log(2),'top1':correct/n,'tokens':n,'seconds':time.perf_counter()-t,'offsets_sha256':hashlib.sha256(json.dumps(offsets,sort_keys=True).encode()).hexdigest(),'native_counts':native.COUNT.copy(),'diffusion_likelihood_exact':False if m.arm=='diffusion' else None}
def generation(m,split,seed):
 raw,docs,_=split;rng=random.Random(seed);ng=torch.Generator().manual_seed(seed+900);n=0;repeat=0;sha=hashlib.sha256();outs=[]
 m.eval();native.reset();t=time.perf_counter()
 with torch.no_grad():
  for _ in range(4):
   start,L,_=docs[rng.randrange(len(docs))];off=start+rng.randrange(L-16);buf=list(raw[off:off+16]);new=[]
   for _ in range(16):
    x=torch.tensor([buf[-T:]],dtype=torch.long,device='cuda');lp=logp(m,x,ng)
    v=int(lp[0,-1].argmax());repeat+=int(bool(new) and new[-1]==v);new.append(v);buf.append(v);n+=1
   sha.update(bytes(new));outs.append({'continuation_sha256':hashlib.sha256(bytes(new)).hexdigest(),'distinct_bytes':len(set(new))})
 return {'prefixes':4,'target_free_continuation_tokens':n,'adjacent_repeat_fraction':repeat/max(1,n-4),'continuation_sha256':sha.hexdigest(),'sample_metadata':outs,'seconds':time.perf_counter()-t,'native_counts':native.COUNT.copy()}
def cpu_tree(x):
 if isinstance(x,torch.Tensor):return x.detach().cpu().clone()
 if isinstance(x,dict):return {k:cpu_tree(v) for k,v in x.items()}
 if isinstance(x,list):return [cpu_tree(v) for v in x]
 if isinstance(x,tuple):return tuple(cpu_tree(v) for v in x)
 return x
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--arm',choices=['standard','loop','diffusion'],required=True);ap.add_argument('--width',type=int,default=32);ap.add_argument('--hidden',type=int,default=64);ap.add_argument('--protocol',choices=['smoke','tokens','compute','wall'],required=True);ap.add_argument('--seed',type=int,choices=SEEDS,required=True);ap.add_argument('--steps',type=int,default=160);ap.add_argument('--out',required=True);args=ap.parse_args()
 need((args.width,args.hidden) in ((32,64),(12,24)) and (args.width==32 or args.arm=='standard'),'registered model shapes')
 need(1<=args.steps<=1000,'bounded step count')
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
 native.load('db_kernels.ptx');torch.backends.cuda.matmul.allow_tf32=False;data=read_data()
 count=flop_step(args.arm,args.width,args.hidden)
 budget=args.steps*flop_step('standard',32,64)
 steps=16 if args.protocol=='smoke' else (args.steps if args.protocol=='tokens' else (4000 if args.protocol=='wall' else budget//count))
 need(1<=steps<=4000,'bounded steps')
 setup0=time.perf_counter();m=Model(args.arm,args.width,args.hidden,T,K,args.seed).cuda();opt=torch.optim.AdamW(m.parameters(),lr=3e-4,weight_decay=.01)
 torch.cuda.synchronize();setup=time.perf_counter()-setup0;torch.cuda.reset_peak_memory_stats()
 data_rng=random.Random(args.seed+111);noise=torch.Generator().manual_seed(args.seed+222);sg=torch.Generator().manual_seed(args.seed+333)
 params=sum(p.numel() for p in m.parameters());start=time.perf_counter();cpu0=time.process_time();i0=io();native.reset();tr=[];offset_sha=hashlib.sha256()
 m.train();probes=[];eval_s=0.;cpu_eval_s=0.;peak_a=peak_r=0;wall_target=30.0;best=None;best_dev=float('inf');best_time=None
 for step in range(steps):
  x,y,offs=sample(data['train'],data_rng);x=x.cuda();y=y.cuda();offset_sha.update(json.dumps(offs,sort_keys=True).encode())
  opt.zero_grad(set_to_none=True)
  if args.arm=='standard':loss=F.cross_entropy(m.ar(x).transpose(1,2),y,reduction='none').mean()
  else:
   eps=torch.randn((B,T,args.width),generator=noise).cuda()
   loss=F.cross_entropy(m.loop(x,eps).transpose(1,2),y,reduction='none').mean() if args.arm=='loop' else m.diff_loss(x,y,sigma_draw(sg,B).cuda(),eps)
  need(torch.isfinite(loss),'nonfinite training loss');loss.backward()
  grad=torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);need(torch.isfinite(grad),'nonfinite gradient');opt.step()
  tr.append(float(loss.detach()))
  elapsed=time.perf_counter()-start-eval_s
  hit_wall=args.protocol=='wall' and elapsed>=wall_target
  if (step+1 in (40,80,120,160)) or ((step+1)%80==0) or hit_wall or step+1==steps:
   torch.cuda.synchronize();peak_a=max(peak_a,torch.cuda.max_memory_allocated());peak_r=max(peak_r,torch.cuda.max_memory_reserved());saved=native.COUNT.copy();s0=time.perf_counter();p0=time.process_time()
   dev=evaluate(m,data['validation'],7711,16);torch.cuda.synchronize();eval_s+=time.perf_counter()-s0;cpu_eval_s+=time.process_time()-p0;native.COUNT.clear();native.COUNT.update(saved);m.train();torch.cuda.reset_peak_memory_stats()
   if dev['predictive_bpb']<best_dev:
    best_dev=dev['predictive_bpb'];best_time=elapsed;best={'schema':'db-cap-best-v1','depth':K,'step':step+1,'model':cpu_tree(m.state_dict()),'optimizer':cpu_tree(opt.state_dict()),'noise_rng':noise.get_state().clone(),'sigma_rng':sg.get_state().clone(),'data_rng':data_rng.getstate(),'train_offsets_sha256':offset_sha.hexdigest(),'dev_bpb':best_dev}
   probes.append({'step':step+1,'training_seconds':elapsed,'wall_including_dev_seconds':time.perf_counter()-start,'modeled_matmul_flops':count*(step+1),'dev_bpb':dev['predictive_bpb'],'eval_seconds':dev['seconds']})
  if hit_wall:steps=step+1;break
 torch.cuda.synchronize();total_wall=time.perf_counter()-start;wall=total_wall-eval_s;gpu_peak_alloc=max(peak_a,torch.cuda.max_memory_allocated());gpu_peak_reserved=max(peak_r,torch.cuda.max_memory_reserved());cpu=time.process_time()-cpu0-cpu_eval_s;diskio=differences(i0,io());counts=native.COUNT.copy();rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
 actual=count_flops(counts);need(actual==count*steps,'shape accounting parity')
 tokens=steps*B*T
 # Immutable end-of-train checkpoint, exact artifact can be copied off-node.
 ckpt=pathlib.Path(args.out).with_suffix('.pt')
 with ckpt.open('xb') as cf:
  torch.save({'schema':'db-train-k16-cap-v1','sigma_cap':64,'depth':K,'arm':args.arm,'width':args.width,'hidden':args.hidden,'seed':args.seed,'step':steps,'model':m.state_dict(),'optimizer':opt.state_dict(),'noise_rng':noise.get_state(),'sigma_rng':sg.get_state(),'data_rng':data_rng.getstate(),'train_offsets_sha256':offset_sha.hexdigest()},cf);cf.flush();os.fsync(cf.fileno())
 csha=hashlib.sha256(ckpt.read_bytes()).hexdigest()
 fd=os.open(ckpt.parent,os.O_RDONLY|os.O_DIRECTORY);os.fsync(fd);os.close(fd)
 validation=evaluate(m,data['validation'],7711,16);test=evaluate(m,data['test'],8821,32);gen=generation(m,data['test'],9931)
 need(best is not None,'missing dev checkpoint');best_ckpt=pathlib.Path(args.out).with_suffix('.best.pt')
 with best_ckpt.open('xb') as bf:torch.save(best,bf);bf.flush();os.fsync(bf.fileno())
 m.load_state_dict(best['model']);best_val=evaluate(m,data['validation'],7711,16);need(best_val['predictive_bpb']==best_dev,'dev checkpoint restore');best_test=evaluate(m,data['test'],8821,32)
 result={'arm':args.arm,'width':args.width,'hidden':args.hidden,'heads':4,'effective_core_depth':K,'protocol':args.protocol,'seed':args.seed,'steps':steps,'tokens':tokens,'parameters':params,'setup_wall_s':setup,'training_wall_s':wall,'training_process_cpu_s':cpu,'target_bytes_s':tokens/wall,'train_peak_rss_kib':rss,'train_cuda_peak_allocated_bytes':gpu_peak_alloc,'train_cuda_peak_reserved_bytes':gpu_peak_reserved,'all_peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'train_objective_first':tr[0],'train_objective_last':tr[-1],'train_objective_last16_mean':sum(tr[-16:])/len(tr[-16:]),'native_counts':counts,'modeled_matmul_flops':actual,'compute_target':budget if args.protocol=='compute' else None,'wall_target_s':wall_target if args.protocol=='wall' else None,'wall_including_dev_s':total_wall,'dev_probe_wall_s':eval_s,'dev_probes':probes,'quality_target_dev_bpb':QUALITY_TARGET_BPB,'first_observed_target':next((q for q in probes if q['dev_bpb']<=QUALITY_TARGET_BPB),None),'process_io_deltas_training':diskio,'data_sha256':{k:v[2] for k,v in data.items()},'train_offsets_sha256':offset_sha.hexdigest(),'dev':validation,'test':test,'generation':gen,'checkpoint_sha256':csha,'stability_scope':'one-pass capped normalized sigma weights; final and independently dev-selected best both predefined','best_dev_step':best['step'],'best_dev_bpb':best_dev,'best_dev_training_s':best_time,'best_test':best_test,'best_checkpoint_sha256':hashlib.sha256(best_ckpt.read_bytes()).hexdigest(),'best_checkpoint_bytes':best_ckpt.stat().st_size,'checkpoint_bytes':ckpt.stat().st_size,'quality_scope':'tiny byte-model pilot, diffusion finite-4-draw predictive NLL not exact likelihood','native_scope':'Rattle-emitted PTX CUDA projections fwd/back, affine, causal mask, Euler; device-resident Torch attention/embedding/norm/CE/AdamW'}
 p=pathlib.Path(args.out)
 with p.open('x') as f:json.dump(result,f,sort_keys=True);f.write('\n');f.flush();os.fsync(f.fileno())
 print(json.dumps({k:result[k] for k in ('arm','protocol','seed','steps','tokens','parameters','training_wall_s','target_bytes_s','modeled_matmul_flops','train_peak_rss_kib')}|{'test_bpb':test['predictive_bpb']},sort_keys=True))
if __name__=='__main__':main()

