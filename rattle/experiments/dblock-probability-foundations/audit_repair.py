#!/usr/bin/env python3
"""Bounded source audit + runtime observations; no model importing/execution.
Only explicitly recognized architecture profiles can be admitted for isolated
validation. Unsupported syntax/domain -> HOLD, never infer safety by absence.
"""
import ast,hashlib,math,json,pathlib
class Unsupported(ValueError):pass
def need(c,m):
 if not c:raise Unsupported(m)
def parse(text):return ast.parse(text)
def one(nodes,cls,name):
 xs=[x for x in nodes if isinstance(x,cls) and x.name==name];need(len(xs)==1,'missing/ambiguous '+name);return xs[0]
def member(c,n):return one(c.body,ast.FunctionDef,n)
def un(n):return ast.unparse(n)
def simple(n,env):
 if isinstance(n,ast.Constant) and type(n.value) in (bool,int,float):return n.value
 if isinstance(n,ast.Name) and n.id in env:return env[n.id]
 if isinstance(n,ast.BinOp) and isinstance(n.op,(ast.Add,ast.Sub,ast.Mult)):
  a,b=simple(n.left,env),simple(n.right,env);return a+b if isinstance(n.op,ast.Add) else a-b if isinstance(n.op,ast.Sub) else a*b
 if isinstance(n,ast.BoolOp):
  v=[bool(simple(x,env)) for x in n.values];return all(v) if isinstance(n.op,ast.And) else any(v) if isinstance(n.op,ast.Or) else (_ for _ in ()).throw(Unsupported('bool'))
 if isinstance(n,ast.Compare) and len(n.ops)==1:
  a,b=simple(n.left,env),simple(n.comparators[0],env);op=n.ops[0]
  if isinstance(op,ast.Lt):return a<b
  if isinstance(op,ast.LtE):return a<=b
  if isinstance(op,ast.Eq):return a==b
  if isinstance(op,ast.Gt):return a>b
  if isinstance(op,ast.GtE):return a>=b
  if isinstance(op,ast.NotEq):return a!=b
 raise Unsupported('expression '+type(n).__name__)
def mask_source(text):
 f=one(parse(text).body,ast.FunctionDef,'build_proved_2t_causal_mask')
 body=[n for n in f.body if not (isinstance(n,ast.Expr) and isinstance(n.value,ast.Constant))]
 need(len(body)==3 and isinstance(body[0],ast.Assign) and isinstance(body[1],ast.For) and isinstance(body[2],ast.Return),'mask function shape')
 need(un(body[0].targets[0])=='mask' and un(body[0].value).startswith('torch.full((2 * T, 2 * T), -1000000000.0,'),'mask initial fill')
 qloop=body[1];need(un(qloop.target)=='q' and un(qloop.iter)=='range(2 * T)' and len(qloop.body)==1,'q loop')
 kloop=qloop.body[0];need(isinstance(kloop,ast.For) and un(kloop.target)=='k' and un(kloop.iter)=='range(2 * T)' and len(kloop.body)==2,'k loop')
 branch,write=kloop.body
 need(isinstance(branch,ast.If) and isinstance(write,ast.If) and len(write.body)==1 and not write.orelse and un(write.test)=='ok' and un(write.body[0])=='mask[q, k] = 0.0','mask write')
 need(un(body[2].value)=='mask','mask return')
 def actual(T,q,k):
  env=dict(T=T,q=q,k=k)
  for a in branch.body if simple(branch.test,env) else branch.orelse:
   need(isinstance(a,ast.Assign) and len(a.targets)==1 and isinstance(a.targets[0],ast.Name) and a.targets[0].id in ('j','ok'),'mask branch')
   env[a.targets[0].id]=simple(a.value,env)
  need('ok' in env,'mask missing predicate');return bool(env['ok'])
 return actual
def expected(T,q,k):
 return (k<T and k<=q) if q<T else ((k<T and k<=q-T) or k==q)
def mask_audit(text):
 f=mask_source(text);checks=0;wrong=[]
 for T in (1,2,4,8,16,32,64,128):
  for q in range(2*T):
   for k in range(2*T):
    a=f(T,q,k);b=expected(T,q,k);checks+=1
    if a!=b and len(wrong)<12:wrong.append([T,q,k,a,b])
 return dict(passed=not wrong,checks=checks,wrong=wrong)
def codebook_metrics(rows,sd,prior_sha=None,optimizer_member=False,requires_grad=False,usage=None):
 need(type(rows) is list and 2<=len(rows)<=512 and all(type(x) is list for x in rows),'rows')
 n=len(rows);d=len(rows[0]);need(1<=d<=512 and all(len(x)==d for x in rows) and math.isfinite(sd) and sd>0,'shape/rms')
 finite=all(type(x) in (float,int) and math.isfinite(x) for row in rows for x in row)
 if not finite:return dict(hold=True,reasons=['nonfinite codebook'])
 digest=hashlib.sha256(json.dumps(rows,separators=(',',':'),allow_nan=False).encode()).hexdigest()
 rms=[math.sqrt(sum(v*v for v in row)/d) for row in rows];maxerr=max(abs(v/sd-1) for v in rms)
 md=min(sum((a-b)**2 for a,b in zip(rows[i],rows[j])) for i in range(n) for j in range(i))/ (d*sd*sd)
 center=[sum(r[i] for r in rows)/n for i in range(d)]
 variance=sum((x-center[j])**2 for r in rows for j,x in enumerate(r))/(n*d*sd*sd)
 # approximate numerical rank of centered matrix, not exact spectrum
 m=[[x-center[j] for j,x in enumerate(r)] for r in rows];rank=0;tol=1e-6*sd
 for j in range(d):
  if rank>=n:break
  pivot=max(range(rank,n),key=lambda i:abs(m[i][j]))
  if abs(m[pivot][j])<tol:continue
  m[rank],m[pivot]=m[pivot],m[rank];v=m[rank][j];m[rank]=[x/v for x in m[rank]]
  for i in range(rank+1,n):
   z=m[i][j]
   if abs(z)>tol:m[i]=[x-z*y for x,y in zip(m[i],m[rank])]
  rank+=1
 ent=None
 if usage is not None:
  need(len(usage)==n and all(type(x) is int and x>=0 for x in usage) and sum(usage)>0,'usage')
  tot=sum(usage);ent=-sum(x/tot*math.log(x/tot) for x in usage if x)/math.log(n)
 reasons=[]
 if maxerr>1e-3:reasons.append('RMS drift')
 if md<.01:reasons.append('near duplicate codes')
 if variance<.05:reasons.append('centered variance collapse')
 if rank<max(1,math.ceil(.25*min(d,n-1))):reasons.append('numerical rank collapse')
 if optimizer_member or requires_grad:reasons.append('trainable codebook')
 if prior_sha is not None and prior_sha!=digest:reasons.append('frozen bytes changed')
 if ent is not None and ent<.1:reasons.append('usage entropy collapse (diagnostic; dataset-dependent)')
 return dict(hold=bool(reasons),reasons=reasons,sha256=digest,n=n,d=d,max_relative_rms_error=maxerr,min_pair_distance_sq_over_d_sd_sq=md,centered_variance_ratio=variance,centered_numeric_rank=rank,normalized_usage_entropy=ent)
def noise_fraction(s,sd):
 need(math.isfinite(s) and math.isfinite(sd) and s>0 and sd>0,'sigma/scale')
 return s*s/(s*s+sd*sd)
def shortcut_bound(n,d,sd,s,min_pair_sq_normalized):
 w=noise_fraction(s,sd)
 return dict(skip_only_mse_per_dimension=sd*sd*w,raw_identity_mse=s*s,noise_weighted_ce=w,nearest_neighbor_error_upper=min(1.0,(n-1)*math.exp(-min_pair_sq_normalized*d*sd*sd/(8*s*s))))
def karras(lo,hi,K,rho=7):
 need(0<lo<hi and 2<=K<=512,'schedule')
 return [(hi**(1/rho)+(lo**(1/rho)-hi**(1/rho))*i/(K-1))**rho for i in range(K)]+[0.]
def cdf(x,mu,sd):return .5*math.erfc(-(math.log(x)-mu)/(sd*math.sqrt(2)))
def sigma_audit(lo,hi,sampler,draws,law='loguniform',mu=-1.2,logsd=1.2,hist=None,min_expected=20):
 need(0<lo<hi and type(draws) is int and draws>0 and len(sampler)>=2,'schedule input')
 need(all(math.isfinite(x) and x>0 for x in sampler[:-1]) and sampler[-1]==0 and all(a>=b for a,b in zip(sampler,sampler[1:])),'invalid descending schedule')
 outside=[x for x in sampler[:-1] if x<lo*(1-1e-7) or x>hi*(1+1e-7)]
 bins=[];z=cdf(hi,mu,logsd)-cdf(lo,mu,logsd)
 for i in range(8):
  a=lo*(hi/lo)**(i/8);b=lo*(hi/lo)**((i+1)/8)
  if law=='loguniform':pr=1/8
  elif law=='truncated_lognormal':pr=(cdf(b,mu,logsd)-cdf(a,mu,logsd))/z
  else:raise Unsupported('noise law')
  hits=sum(a<=s<b or (i==7 and math.isclose(s,b,rel_tol=1e-7)) for s in sampler[:-1])
  bins.append(dict(lo=a,hi=b,prob=pr,expected=draws*pr,inference_calls=hits,observed=None if hist is None else hist[i]))
 sparse=[i for i,b in enumerate(bins) if b['inference_calls'] and (b['expected']<min_expected or (hist is not None and b['observed']<min_expected))]
 return dict(strict_ood=outside,practical_sparse_bins=sparse,bins=bins,terminal_zero_not_denoiser=True,hold=bool(outside or sparse or hist is None),observed_hist_required=hist is None)
def break_even(K,p,steps_ref,steps_cand,time_ref,time_cand,block_cost_equal=False):
 need(type(K) is int and type(p) is int and 1<=p<=K,'pass count')
 if any(x is None for x in (steps_ref,steps_cand,time_ref,time_cand)):return dict(censored=True)
 need(min(steps_ref,steps_cand,time_ref,time_cand)>0,'metrics')
 m=steps_cand/steps_ref
 return dict(censored=False,m=m,p_times_m=p*m,ideal_block_only_beats=p*m<K,block_only_speedup=K/(p*m) if block_cost_equal else None,measured_wall_speedup=time_ref/time_cand,measured_wall_beats=time_cand<time_ref)
def monitor(obs,policy):
 required=('source_supported','mask_ok','targetfree_ok','codebook_ok','schedule_ok','finite_loss','finite_grad','finite_params','dev_bpb','best_dev_bpb','rollback_verified')
 need(all(x in obs for x in required),'missing runtime observations')
 hard=[x for x in required[:8] if obs[x] is not True]
 if not all(math.isfinite(obs[x]) for x in ('dev_bpb','best_dev_bpb')):hard.append('nonfinite dev')
 drift=obs['dev_bpb']-obs['best_dev_bpb']
 if hard:return dict(action='STOP_ROLLBACK' if obs['rollback_verified'] is True else 'STOP_QUARANTINE',reasons=hard)
 if drift>policy['max_dev_drift']:return dict(action='STOP_ROLLBACK' if obs['rollback_verified'] is True else 'STOP_QUARANTINE',reasons=['dev drift'])
 return dict(action='CONTINUE',reasons=[])

def dotted(f):return un(f)
def taint_audit(f,initial):
 """Conservative bounded SSA-like propagation over known inference functions.
    Any unrecognized call feeding a denoiser -> HOLD. No arbitrary eval."""
 sites=[];unknown=[]
 safe_calls={'self.encode_ctx','self.clean','self.denoise','self.denoise_from_ctx','self.coda_head','self.head','self.logits_from_emb','M.SASS_DRV.run_op','SASS_DRV.run_op','native.euler','native.blend','sass_axpby','M.sass_axpby','self.sample_logits','torch.softmax','F.log_softmax','torch.stack','torch.logsumexp','math.log','float','max','min','len','range','zip','torch.arange','torch.full','torch.tensor','torch.linspace','torch.cat','torch.empty','torch.ones','torch.ones_like','torch.nn.functional.cross_entropy','F.cross_entropy','F.nll_loss','native.scaled_log_softmax','native.mix_logprobs','self.eval','self.train'}
 def t(n,e):
  if n is None:return set()
  if isinstance(n,ast.Name):return e.get(n.id,{'UNKNOWN'} if n.id not in ('torch','math','M','F','self','native','SASS_DRV') else set())
  if isinstance(n,ast.Constant):return set()
  if isinstance(n,ast.Attribute):
   if n.attr in ('shape','device','dtype','numel'):return set()
   if un(n).startswith('self.'):return set()
   return t(n.value,e)
  if isinstance(n,ast.Call):
   name=dotted(n.func)
   if name in ('torch.zeros','torch.zeros_like','torch.empty_like','torch.randn','torch.randn_like','torch.rand','torch.randint'):return {'NOISE'} if 'rand' in name else set()
   a=set().union(*(t(x,e) for x in n.args),*(t(x.value,e) for x in n.keywords))
   if name in ('self.denoise','self.denoise_from_ctx','self.sample_logits'):
    sites.append(dict(line=n.lineno,call=name,taint=sorted(a)))
   if name in safe_calls:return a
   if isinstance(n.func,ast.Attribute) and n.func.attr in ('reshape','view','transpose','clone','detach','item','tolist','cuda','to','mean','log','clamp','sum','numel','argmin','unsqueeze','abs','max','min','contiguous','exp','bool'):
    return a|t(n.func.value,e)
   return a|{'UNKNOWN'}
  if isinstance(n,ast.ListComp):
   ee=dict(e)
   for gen in n.generators:
    setval(gen.target,t(gen.iter,ee),ee)
    for cond in gen.ifs:t(cond,ee)
   return t(n.elt,ee)
  if isinstance(n,ast.Subscript):return t(n.value,e)|t(n.slice,e)
  return set().union(*(t(c,e) for c in ast.iter_child_nodes(n) if isinstance(c,ast.expr)))
 def setval(n,v,e):
  if isinstance(n,ast.Name):e[n.id]=set(v)
  elif isinstance(n,(ast.Tuple,ast.List)):
   for child in n.elts:setval(child,v,e)
 def body(nodes,e):
  for n in nodes:
   if isinstance(n,ast.Assign):
    v=t(n.value,e)
    for k in n.targets:setval(k,v,e)
   elif isinstance(n,ast.AnnAssign):setval(n.target,t(n.value,e),e)
   elif isinstance(n,ast.AugAssign):setval(n.target,t(n.target,e)|t(n.value,e),e)
   elif isinstance(n,ast.If):
    a={**e};b={**e};body(n.body,a);body(n.orelse,b)
    for k in a.keys()|b.keys():e[k]=a.get(k,set())|b.get(k,set())
   elif isinstance(n,ast.For):
    if un(n.iter)=='batches' and un(n.target)=='(x, y)':e['x']={'PREFIX'};e['y']={'TARGET'}
    else:setval(n.target,t(n.iter,e),e)
    body(n.body,e);body(n.body,e)
   elif isinstance(n,ast.With):body(n.body,e)
   elif isinstance(n,ast.Return):t(n.value,e)
   elif isinstance(n,ast.Expr):t(n.value,e)
   elif isinstance(n,(ast.Pass,ast.Break,ast.Continue)):pass
   else:unknown.append((type(n).__name__,n.lineno))
  return e
 body(f.body,dict(initial))
 bad=[x for x in sites if 'TARGET' in x['taint'] or 'UNKNOWN' in x['taint']]
 return dict(sites=sites,violations=bad,unsupported=unknown,passed=bool(sites) and not bad and not unknown)
def calls(f,name):return [x for x in ast.walk(f) if isinstance(x,ast.Call) and dotted(x.func)==name]
def attrs(f,name):
 return [x.value for x in ast.walk(f) if isinstance(x,ast.Assign) and any(un(t)==name for t in x.targets)]
def literal(f,name):
 xs=attrs(f,name);need(len(xs)==1 and isinstance(xs[0],ast.Constant),'literal '+name);return xs[0].value
def direct_mask_connection(c,base_tree):
 f=member(c,'denoise' if any(isinstance(x,ast.FunctionDef) and x.name=='denoise' for x in c.body) else 'denoise_from_ctx')
 code=un(f)
 block=one(base_tree.body,ast.ClassDef,'RoPEBlock')
 fw=un(member(block,'forward'))
 # Require actual additive mask wired into attention and no cross-position normalization.
 return ('attn_mask=mask' in code and 'torch.cat([clean_h, noisy_in], dim=1)' in code and 'out_seq[:, T:, :]' in code and 'is_causal=True' in fw and 'attn_mask=attn_mask' in fw)
def profile(text,class_name,base,trainer=None):
 tree=parse(text);c=one(tree.body,ast.ClassDef,class_name);init=member(c,'__init__');out={'class':class_name,'source_sha':hashlib.sha256(text.encode()).hexdigest(),'warnings':[]}
 buffers=[x.args[0].value for x in calls(init,'self.register_buffer') if x.args and isinstance(x.args[0],ast.Constant)]
 out['fixed_buffer']=('cb' in buffers or 'codebook' in buffers)
 out['normalization_in_init']=bool(calls(init,'F.normalize'))
 if not out['fixed_buffer']:out['warnings'].append('TARGET_CODEBOOK_TRAINABLE')
 if class_name=='FaithfulSakanaDBlockLM':
  out.update(sigma_min=literal(init,'self.sigma_min'),sigma_max=literal(init,'self.sigma_max'),sigma_data=literal(init,'self.sigma_data'))
  f=member(c,'train_loss_1pass');out['objective']='MSE + unweighted noisy CE';out['warnings']+=['LOW_SIGMA_CE_SHORTCUT','NO_TARGETFREE_TRAIN_ANCHOR'] if calls(f,'F.cross_entropy') else []
  f2=member(c,'train_loss_2pass');out['detached_two_pass']=False
  out['warnings'].append('TWO_PASS_GRAPH_RETAINED')
  out['mask_connection']=direct_mask_connection(c,parse(base))
  out['inference']=[taint_audit(member(c,n),{'x_ctx':{'PREFIX'},'K':set(),'deterministic':set()}) for n in ('eval_logits_mmse','sample_k16_euler')]
 elif class_name in ('PureSakanaDBlockLM','PureSakanaDBlockLM_K32'):
  out.update(sigma_min=literal(init,'self.sigma_min'),sigma_max=literal(init,'self.sigma_max'),sigma_data=literal(init,'self.sigma_data'))
  out['mask_connection']=direct_mask_connection(c,parse(base))
  n='loss_1pass' if class_name=='PureSakanaDBlockLM' else 'step_1pass_mse'
  f=member(c,n);code=un(f)
  out['targetfree_anchor']='zeros_like(y0)' in code and 'F.cross_entropy' in code
  out['objective']='MSE + CE only on target-free zero anchor (1-pass MSE arm)'
  # Independently verify no CE in the noisy branch.
  ifs=[x for x in f.body if isinstance(x,ast.If)]
  need(len(ifs)==1,'branch profile')
  if any(calls(x,'F.cross_entropy') for x in ifs[0].orelse):out['warnings'].append('NOISY_CE_UNEXPECTED')
  f2=member(c,'loss_2pass' if class_name=='PureSakanaDBlockLM' else 'step_2pass_detached');s2=un(f2)
  out['detached_two_pass']=all(x in s2 for x in ('d1.detach()','z1.detach()','loss1.backward()','loss2.backward()','torch.no_grad()'))
  if not out['detached_two_pass']:out['warnings'].append('TWO_PASS_GRAPH_RETAINED')
  if class_name=='PureSakanaDBlockLM_K32':
   fw=member(c,'w_snr');need(un(fw.body[-1])=='return s2 / (s2 + sd2)','noise weight expression')
   out['snr_ce_arm']='noise fraction weighted noisy CE + MSE + zero anchor'
   out['inference']=[taint_audit(member(c,'eval_val_1step'),{'batches':set()}),taint_audit(member(c,'eval_test_full_k32'),{'batches':set(),'n_steps':set()})]
  else:out['inference']=[taint_audit(member(c,'eval_bpb_full'),{'batches':set(),'do_k16':set()})]
 elif class_name=='ModelV2':
  need(trainer is not None,'trainer source needed')
  tr=parse(trainer);f=one(tr.body,ast.FunctionDef,'sigma_draw');defaults=[x.value for x in f.args.defaults if isinstance(x,ast.Constant)]
  need(defaults==[.002,80.0],'unsupported draw support')
  out.update(sigma_min=defaults[0],sigma_max=defaults[1],sigma_data=.5)
  sf=member(c,'sample_logits');out['inference']=[taint_audit(sf,{'x':{'PREFIX'},'eps':{'NOISE'},'steps':set()}),taint_audit(member(c,'sample_mixture_logp'),{'x':{'PREFIX'},'ng':set(),'draws':set(),'tau':set()})]
  out['mask_connection']='self.db_mask' in un(member(c,'denoise')) and 'self.blocks[0](h, mask)' in un(member(c,'denoise'))
  out['mask_scope']='delegated native mask, runtime full matrix receipt required'
  out['targetfree_anchor']=False;out['objective']='executed snr_norm=True weighted noisy CE only; not MSE'
  need('snr_norm=True' in trainer,'actual executed noise weight unsupported')
  out['detached_two_pass']=all(x in un(member(c,'detached_twopass_step')) for x in ('z1.detach()','d1.detach()','loss1.backward()','loss2.backward()','torch.no_grad()'))
  out['warnings']+=['NO_TARGETFREE_TRAIN_ANCHOR','CE_ONLY_NOT_EDM_MSE','DEFAULT_LOW_NOISE_CE_BRANCH_UNSAFE_IF_ENABLED','RUNTIME_NATIVE_MASK_REQUIRED']
 else:raise Unsupported('unknown architecture')
 out['source_checks_only']=True
 out['warnings']+=['RUNTIME_MASK_OR_INFERENCE_REQUIRED'] if not out['mask_connection'] or any(not x['passed'] for x in out['inference']) else []
 out['launch_gate']='HOLD_PENDING_RUNTIME_AND_DEV'
 return out

def autofix_naive(text):
 """Only exact recognized original class, one-pass candidate. Never edit input.
    Explicitly disables unqualified two-pass entrypoint. Needs runtime/dev."""
 need(hashlib.sha256(text.encode()).hexdigest()=='5313d47acee17c3148e140d61ceab4a4fcb43eec65e31cf3aaa55c229413434a','autofix input hash unsupported')
 old='        self.tok_tgt = nn.Embedding(256, d)\n        nn.init.normal_(self.tok_tgt.weight, std=1.0)'
 new='        g_cb = torch.Generator().manual_seed(12345)\n        cb = F.normalize(torch.randn(256, d, generator=g_cb), dim=-1) * math.sqrt(d)\n        self.register_buffer("cb", cb)'
 need(text.count(old)==1,'codebook anchor');s=text.replace(old,new)
 old='        return F.normalize(self.tok_tgt.weight, dim=-1) * math.sqrt(self.d)'
 need(s.count(old)==1,'normalized codebook');s=s.replace(old,'        return self.cb')
 tree=parse(s);c=one(tree.body,ast.ClassDef,'FaithfulSakanaDBlockLM');f=member(c,'train_loss_1pass');g=member(c,'train_loss_2pass')
 repl1='''    def train_loss_1pass(self, x_ctx: torch.Tensor, y_tgt: torch.Tensor) -> torch.Tensor:
        y0 = self.normalized_codebook()[y_tgt]
        # 25% target-free high-noise anchor; 75% log-uniform noisy MSE + weighted CE.
        if float(torch.rand(1).item()) < 0.25:
            sigma = self.sigma_max
            z_noisy = torch.zeros_like(y0)
            d_hat = self.denoise(x_ctx, z_noisy, sigma)
            return F.mse_loss(d_hat, y0) + F.cross_entropy(self.logits_from_emb(d_hat).reshape(-1, 256), y_tgt.reshape(-1))
        u = float(torch.rand(1).item())
        sigma = self.sigma_min * ((self.sigma_max / self.sigma_min) ** u)
        z_noisy = sass_axpby(y0, torch.randn_like(y0), 1.0, sigma)
        d_hat = self.denoise(x_ctx, z_noisy, sigma)
        sd = self.sigma_data
        w_edm = min(10.0, (sigma*sigma + sd*sd) / (sigma*sigma*sd*sd))
        w_noise = sigma*sigma / (sigma*sigma + sd*sd)
        ce = F.cross_entropy(self.logits_from_emb(d_hat).reshape(-1, 256), y_tgt.reshape(-1))
        return 0.25 * w_edm * F.mse_loss(d_hat, y0) + w_noise * ce
'''
 repl2='''    def train_loss_2pass(self, x_ctx: torch.Tensor, y_tgt: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("unqualified 2-pass: requires separate detached backward/optimizer API")
'''
 lines=s.splitlines(True)
 for x,r in sorted([(f,repl1),(g,repl2)],key=lambda a:a[0].lineno,reverse=True):lines[x.lineno-1:x.end_lineno]=[r]
 s=''.join(lines);compile(s,'isolated_candidate.py','exec')
 return s

def runtime_review(record,policy):
 """A trainer adapter must supply observed, not predicted, tensors/counters.
    Returns decision; never mutates model, RNG, checkpoint or optimizer."""
 need(record.get('schema')=='dblock-runtime-observations.v1','runtime schema')
 n=record['T'];need(type(n) is int and 1<=n<=128,'T')
 mask=record['mask'];need(len(mask)==4*n*n and all(type(x) is bool for x in mask),'actual bool mask')
 maskok=all(x==expected(n,i//(2*n),i%(2*n)) for i,x in enumerate(mask))
 p=record['perturbations'];keys={'future_clean_maxabs','past_other_noisy_maxabs','future_other_noisy_maxabs','target_changed_same_prefix_rng_maxabs','own_noisy_positive_maxabs'}
 need(type(p) is dict and set(p)==keys and all(math.isfinite(p[k]) and p[k]>=0 for k in keys),'perturbation observations')
 tol=policy['perturbation_tolerance'];need(0<=tol<=1e-4,'approved numerical tolerance')
 targetfree=all(p[k]<=tol for k in keys-{'own_noisy_positive_maxabs'}) and p['own_noisy_positive_maxabs']>tol
 # Strict monitor: require actual usage, frozen-byte baseline and optimizer membership.
 cb=record['codebook'];need(cb.get('prior_sha') and cb.get('usage') is not None and type(cb.get('optimizer_member')) is bool and type(cb.get('requires_grad')) is bool,'codebook observations incomplete')
 metrics=codebook_metrics(cb['rows'],cb['sigma_data'],cb['prior_sha'],cb['optimizer_member'],cb['requires_grad'],cb['usage'])
 s=record['schedule'];need(type(s['hist']) is list and len(s['hist'])==8 and all(type(i) is int and i>=0 for i in s['hist']) and sum(s['hist'])==s['draws'],'actual histogram accounting')
 density=sigma_audit(s['lo'],s['hi'],s['inference_sigmas'],s['draws'],s['law'],s.get('mu',-1.2),s.get('logsd',1.2),s['hist'],policy['min_bin_observed'])
 obs={k:record[k] for k in ('source_supported','finite_loss','finite_grad','finite_params','dev_bpb','best_dev_bpb','rollback_verified')}
 obs.update(mask_ok=maskok,targetfree_ok=targetfree,codebook_ok=not metrics['hold'],schedule_ok=not density['hold'])
 dec=monitor(obs,policy)
 return dict(mask_ok=maskok,targetfree_ok=targetfree,codebook=metrics,sigma=density,decision=dec)

# Exact recognized source pins. Classification is not a proof that changed code
# preserves all dependencies. Candidate code remains HOLD until own qualification.
KNOWN_SOURCES={
 'FaithfulSakanaDBlockLM':'5313d47acee17c3148e140d61ceab4a4fcb43eec65e31cf3aaa55c229413434a',
 'PureSakanaDBlockLM':'fb3fa306b6e378acbd120a2171dc1080dd0cfb0e0df6026f085b06931882cb24',
 'PureSakanaDBlockLM_K32':'7d74d54c4450d2d98f1bae01e6bfb63fbf36b3b14599c090d86f4e0c606f9993',
 'ModelV2':'a0b84105ead2a0f1628355a4790b1888434c735d845b252429865bff1a2a1e96'
}
def bound_source_audit(text,name,base,trainer=None):
 out=profile(text,name,base,trainer)
 out['exact_recognized_source']=out['source_sha']==KNOWN_SOURCES.get(name)
 out['exact_mask_source']=hashlib.sha256(base.encode()).hexdigest()==KNOWN_SOURCES['FaithfulSakanaDBlockLM']
 out['exact_trainer_source']=(name!='ModelV2' or trainer is not None and hashlib.sha256(trainer.encode()).hexdigest()=='1165194909f291560d9cc40c8834fffd6b97fcd9b8fb0e18dc064103dfd2a52f')
 if not all(out[k] for k in ('exact_recognized_source','exact_mask_source','exact_trainer_source')):
  out['warnings'].append('UNQUALIFIED_SOURCE_MUTATION')
 out['source_supported']=all(out[k] for k in ('exact_recognized_source','exact_mask_source','exact_trainer_source','mask_connection')) and all(x['passed'] for x in out['inference'])
 out['launch_gate']='HOLD_PENDING_RUNTIME_AND_DEV'
 return out

def generate_frozen_sphere(n,d,sd,seed,attempts=8):
 """Isolated new-codebook proposal only; cannot retrofit trained weights.
    Uses bounded deterministic local PRNG and float32 serialization. Every
    candidate is checked; failure returns HOLD rather than weakening criteria."""
 import random,struct
 need(type(n) is int and 2<=n<=512 and type(d) is int and 2<=d<=512 and 0<sd<=2 and type(seed) is int and 1<=attempts<=8,'sphere proposal bounds')
 for k in range(attempts):
  rng=random.Random(seed+k);rows=[]
  for i in range(n):
   r=[rng.gauss(0,1) for _ in range(d)];norm=math.sqrt(sum(x*x for x in r)/d)
   need(norm>0,'zero norm')
   rows.append([struct.unpack('<f',struct.pack('<f',sd*x/norm))[0] for x in r])
  q=codebook_metrics(rows,sd)
  if not q['hold']:
   raw=b''.join(struct.pack('<f',x) for r in rows for x in r)
   return dict(action='ISOLATED_NEW_CODEBOOK_CANDIDATE',seed=seed+k,rows=rows,raw_sha256=hashlib.sha256(raw).hexdigest(),metrics=q)
 return dict(action='HOLD_NO_VALID_SPHERE')
def repair_recommendation(metrics,sigma):
 out=[]
 if metrics['hold']:
  out.append('ISOLATED_FREEZE_OR_REINITIALIZE_AND_RETRAIN_NOT_HOT_SWAP')
 else:out.append('PRESERVE_EXISTING_FROZEN_CODEBOOK')
 if sigma['strict_ood']:out.append('ALIGN_POSITIVE_TRAIN_AND_INFERENCE_SUPPORT')
 elif sigma['practical_sparse_bins']:out.append('MATCHED_STRATIFIED_DENSITY_PILOT')
 if sigma['observed_hist_required']:out.append('COLLECT_ACTUAL_SIGMA_HISTOGRAM')
 return out
