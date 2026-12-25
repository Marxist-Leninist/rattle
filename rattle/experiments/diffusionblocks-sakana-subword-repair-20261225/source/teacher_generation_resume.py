"""Qualified same-vocab teacher GenPPL and diversity; no teacher metric if dev gate fails."""
import pathlib,json,math,hashlib,os,time,random
import numpy as np
import torch
import torch.nn.functional as F
import run_subword as S
P=pathlib.Path(__file__).resolve().parent;R=P/'results_subword'
assert os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
S.setup_gpu();device=torch.device('cuda');data,lengths,manifest=S.read_data()
tjson=R/'teacher-6201.json';td=json.loads(tjson.read_bytes());tp=tjson.with_suffix('.best.pt')
assert S.sha(tp.read_bytes())==td['best_sha256']
teacher=S.build('teacher',device);teacher.load_state_dict(torch.load(tp,map_location='cpu',weights_only=True)['model']);teacher.eval()
# Explicit heldout dev qualification against smoothed training unigram, not arbitrary model labels.
plan=S.choose(data['validation'],7711,16);tr=data['train'][0];counts=np.bincount(tr,minlength=S.V)+1;prob=counts/counts.sum()
uni=0.;nt=0
for i,h in plan:
 y=data['validation'][0][i+1:i+S.T+1];uni+=float(-np.log(prob[y]).sum());nt+=len(y)
uni_bpt=uni/math.log(2)/nt
teach=min(x['bits_per_token'] for x in td['curve']); assert td['dev_plan_sha256']==S.digest(plan)
qualified=math.isfinite(teach) and teach<uni_bpt and teach<math.log2(S.V)
gate={'qualified':qualified,'teacher_dev_bits_token':teach,'train_unigram_dev_bits_token':uni_bpt,'uniform_bits_token':math.log2(S.V),'teacher_sha256':S.sha(tp.read_bytes()),'plan_sha256':S.digest(plan),'same_exact_token_vocab':True}
out=R/'teacher_generation.json'
if not qualified:
 out.write_text(json.dumps({'teacher_gate':gate,'GenPPL':'abstain: teacher did not beat unigram'},indent=2)+'\n');print(gate,flush=True);raise SystemExit(0)
# Fixed unseen prompt docs/window offsets; generation does not alter model selection.
rng=random.Random(9919);docs=data['test'][1].copy();rng.shuffle(docs); prompts=[]
for a,n,h in docs:
 if n>=S.T+16:
  j=a+rng.randrange(n-S.T-15);raw=data['test'][0];prompts.append((h,list(map(int,raw[j:j+S.T])),list(map(int,raw[j+S.T:j+S.T+16]))))
 if len(prompts)==8:break
assert len(prompts)==8
def distinct4(seq):
 ng=[tuple(s[i:i+4]) for s in seq for i in range(len(s)-3)]
 return len(set(ng))/len(ng)
@torch.no_grad()
def teacher_nll(context,continuation):
 sequence=list(context);nll=0.
 for tok in continuation:
  x=torch.tensor([sequence[-S.T:]],device=device)
  nll-=float(F.log_softmax(teacher(x)[0,-1],-1)[tok]);sequence.append(tok)
 return nll
def generated(model,arm,seed):
 rng=torch.Generator().manual_seed(779321+seed);noise=torch.Generator().manual_seed(879321+seed)
 gen=[];nll=0.;start=time.perf_counter()
 model.eval()
 with torch.no_grad():
  for _,p,_ in prompts:
   seq=list(p);new=[]
   for _ in range(16):
    x=torch.tensor([seq[-S.T:]],device=device)
    if S.isdiff(arm):logits=S.full_diff(model,x,torch.randn((1,S.T,128),generator=noise).to(device))[0,-1]
    else:logits=model(x)[0,-1]
    probs=F.softmax(logits,-1).cpu();tok=int(torch.multinomial(probs,1,generator=rng).item())
    seq.append(tok);new.append(tok)
   gen.append(new);nll+=teacher_nll(p,new)
 torch.cuda.synchronize()
 return {'teacher_genppl':math.exp(nll/(16*len(prompts))),'teacher_nll_nats_per_generated_token':nll/(16*len(prompts)),'distinct4':distinct4(gen),'generation_plus_teacher_s':time.perf_counter()-start,'generated_tokens':16*len(prompts),'generator_predictive_draws':1,'generated_content_not_published':True}
real_nll=sum(teacher_nll(p,t) for _,p,t in prompts)
partial_file=R/'teacher_generation_gpu_partial.json'; partial=json.loads(partial_file.read_text()); rows=list(partial['rows']); completed={(r['arm'],r['seed']) for r in rows}; assert len(completed)==len(rows)==11
for arm in S.ARMS:
 for seed in S.SEEDS:
  j=R/f'{arm}-{seed}.json';d=json.loads(j.read_bytes());cp=j.with_suffix('.best.pt');assert S.sha(cp.read_bytes())==d['best_sha256']
  if (arm,seed) in completed:
   assert next(q['best_checkpoint_sha256'] for q in rows if q['arm']==arm and q['seed']==seed)==d['best_sha256']; continue
  model=S.build(arm,device);model.load_state_dict(torch.load(cp,map_location='cpu',weights_only=True)['model'])
  r={'arm':arm,'seed':seed,'best_checkpoint_sha256':d['best_sha256'],**generated(model,arm,seed)};rows.append(r);del model;print(arm,seed,r,flush=True)
assert len(rows)==15 and len({(q['arm'],q['seed']) for q in rows})==15
out.write_text(json.dumps({'resumed_only_missing_rows':True,'partial_source_sha256':S.sha(partial_file.read_bytes()),'generation_speed_not_ranked_due_peer_interruption':True,'teacher_gate':gate,'prompt_doc_hashes':[h for h,_,_ in prompts],'real_teacher_ppl':math.exp(real_nll/(16*len(prompts))),'real_distinct4':distinct4([t for _,_,t in prompts]),'rows':rows,'scope':'8 prompts and 16 generated merge tokens each, top-free temperature1 categorical sampling; diffusion one target-free K32 Euler sample, not exact likelihood; teacher GenPPL is a separate proxy, not AR BPB ranking.'},indent=2,sort_keys=True)+'\n')

