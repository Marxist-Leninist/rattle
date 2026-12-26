# SPDX-License-Identifier: Apache-2.0
"""Genuine deterministic CPU training on explicitly synthetic byte documents.
Two SGD LR arms; provenance setup fixture, not an architecture contest."""
import os,sys
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import numpy as np
import platform,math,time
from datetime import datetime,timezone
from pathlib import Path
from collector import canonical,sha,digest,write_once,checked_plan,receipt_payload,validate_run,aggregate
ROOT=Path(__file__).resolve().parent
CTX=4; E=4; H=16; VOCAB=256; NPARAM=VOCAB*E+CTX*E*H+H+H*VOCAB+VOCAB
SPLITS={'train':(125091,64),'dev':(125092,16),'test':(125093,16)}
SEEDS=[6201,6202,6203]
def data():
 out={};ids=set()
 alphabet=np.frombuffer(b'abcdefghijklmnop',dtype=np.uint8)
 for split,(seed,count) in SPLITS.items():
  rng=np.random.Generator(np.random.PCG64(seed));docs=[]
  for _ in range(count):
   q=list(rng.integers(0,len(alphabet),size=CTX))
   for j in range(256-CTX):
    # Synthetic context-dependent transition + bounded noise; no copied text.
    z=int((q[-1]+q[-3]+2*q[-4]+1)%16)
    if rng.random()<0.08:z=int(rng.integers(0,16))
    q.append(z)
   d=alphabet[np.array(q)].tobytes()
   assert sha(d) not in ids;ids.add(sha(d));docs.append(d)
  out[split]=docs
 return out
def dataset_manifest(d):
 return {k:{'split_seed':SPLITS[k][0],'documents':len(v),'bytes':sum(map(len,v)),'target_count':sum(len(x)-CTX for x in v),'sha256':sha(b''.join(len(x).to_bytes(4,'big')+x for x in v)),'format':'length-prefixed synthetic documents; context windows never cross document boundaries'} for k,v in d.items()}
def windows(ds):
 x=[];y=[]
 for doc in ds:
  b=np.frombuffer(doc,dtype=np.uint8)
  zz=np.lib.stride_tricks.sliding_window_view(b,CTX+1)
  x.append(zz[:,:CTX]);y.append(zz[:,CTX])
 return np.concatenate(x).astype(np.int64),np.concatenate(y).astype(np.int64)
def plan():
 d=dataset_manifest(data())
 p={'schema':'training-evidence-plan-v1','purpose':'synthetic setup fixture for actual receipt writer; no architecture winner or population generalization','generated_utc':datetime.now(timezone.utc).isoformat(),'budget_axis':'tokens','target_tokens_per_seed':16384,'batch_targets':64,'steps_per_seed':256,'warmup_steps':8,'dev_probe_steps':[0,64,128,192,256],'target_ladder_dev_bpb':[7.5,6.5,5.5,4.5],'train_only_deadline_s':1.0,'inclusive_deadline_s':2.0,'future_target_tokens':32768,'superseded_unrun_draft_sha256':[sha((ROOT/f).read_bytes()) for f in ['PLAN-DRAFT-unrun.json','PLAN-DRAFT-2-unrun.json']],'max_final_dev_bpb_per_seed':7.95,'parameters':NPARAM,'seeds':SEEDS,'dataset':d,'metric':{'id':'byte_next_token_heldout_cross_entropy_bits_per_byte','tokenizer':'identity_u8_256','split':'test','evaluation':'fixed full heldout target windows','loss':'mean negative log2 next-byte probability'},'arms':{'slow_sgd':{'lr':0.01,'optimizer':'SGD','model':'embedding-MLP-tanh','context':CTX,'embedding':E,'hidden':H,'dtype':'float64'},'fast_sgd':{'lr':0.15,'optimizer':'SGD','model':'embedding-MLP-tanh','context':CTX,'embedding':E,'hidden':H,'dtype':'float64'}},'timing_protocol':'target-token accounting per seed; train loop wall seconds descriptive, not GPU ticks','device':{'kind':'cpu_only','gpu_ticks_basis':'no_gpu_used_cpu_only','machine_arch':platform.machine(),'python_version':platform.python_version(),'numpy_version':np.__version__,'blas_threads':1},'source_files':{n:sha((ROOT/n).read_bytes()) for n in ['collector.py','train_fixture.py','integrated-policy.mjs','observed-policy.mjs','evaluate_gate.mjs']},'gate_plan':{'axis':'tokens','target':16384,'min_tokens':16384,'min_gpu_ticks':0,'min_params':NPARAM,'min_seeds':3,'min_tpp_milli':1000}}
 return p
def weights(seed):
 r=np.random.Generator(np.random.PCG64(seed))
 return [r.normal(0,.08,(VOCAB,E)),r.normal(0,.08,(CTX*E,H)),np.zeros(H),r.normal(0,.08,(H,VOCAB)),np.zeros(VOCAB)]
def weights_sha(w):
 return sha(b''.join(np.ascontiguousarray(a,dtype='<f8').tobytes() for a in w))
def forward(w,x):
 em,A,ab,B,bb=w
 z=em[x].reshape(len(x),CTX*E);h=np.tanh(z@A+ab);logits=h@B+bb
 logits-=logits.max(axis=1,keepdims=True);ex=np.exp(logits);p=ex/ex.sum(axis=1,keepdims=True)
 return z,h,p
def bpb(w,x,y):
 return float(sum(float(-np.log2(forward(w,x[i:i+256])[2][np.arange(len(y[i:i+256])),y[i:i+256]]).sum()) for i in range(0,len(y),256))/len(y))
def train_batch(w,x,y,lr):
 em,A,ab,B,bb=w
 z,h,p=forward(w,x);loss=float(-np.log2(p[np.arange(len(y)),y]).mean());p[np.arange(len(y)),y]-=1;p/=len(y)
 dB=h.T@p;dbb=p.sum(axis=0);dh=(p@B.T)*(1-h*h);dA=z.T@dh;dab=dh.sum(axis=0);de=(dh@A.T).reshape(len(x),CTX,E)
 dE=np.zeros_like(em);np.add.at(dE,x,de)
 for q,g in zip(w,[dE,dA,dab,dB,dbb]):q-=lr*g
 return loss
def train(plan_sha):
 p=checked_plan(ROOT/'PLAN.json',plan_sha)
 d=data();assert dataset_manifest(d)==p['dataset'];assert platform.machine()==p['device']['machine_arch'] and platform.python_version()==p['device']['python_version'] and np.__version__==p['device']['numpy_version']
 tr,dv,te=[windows(d[s]) for s in ['train','dev','test']]
 p['gate_plan'] # fixed, no adaptive changes
 for arm,cfg in p['arms'].items():
  for seed in p['seeds']:
   w=weights(seed);ini=weights_sha(w);assert sum(a.size for a in w)==NPARAM
   rng=np.random.Generator(np.random.PCG64(seed+100000));seen=set();schedule=[];start=datetime.now(timezone.utc).isoformat();tm=time.perf_counter();train_s=0
   last_update=tm; curve=[];step_clock=[];n=0;by_train=by_inclusive=0
   def probe(step):
    score=bpb(w,*dv);now=time.perf_counter()
    curve.append({'step':step,'targets':n,'dev_bpb':score,'train_only_seconds':train_s,'inclusive_seconds':now-tm,'checkpoint_step':step,'checkpoint_age_steps':0,'checkpoint_age_seconds_at_evaluation_completion':now-last_update,'checkpoint_weight_sha256':weights_sha(w)})
   probe(0)
   for step in range(1,p['steps_per_seed']+1):
    t=time.perf_counter();ix=rng.integers(0,len(tr[1]),size=p['batch_targets'],dtype=np.int64);schedule.append(ix.astype('<u4').tobytes());seen.update(map(int,ix))
    loss=train_batch(w,tr[0][ix],tr[1][ix],cfg['lr']*min(1,step/p['warmup_steps']));n+=len(ix);train_s+=time.perf_counter()-t
    last_update=time.perf_counter();step_clock.append({'targets':n,'train_only_seconds':train_s,'inclusive_seconds':last_update-tm})
    if train_s<=p['train_only_deadline_s']:by_train=n
    if last_update-tm<=p['inclusive_deadline_s']:by_inclusive=n
    if step in p['dev_probe_steps']:probe(step)
   hits={str(target):next((x for x in curve if x['dev_bpb']<=target),None) for target in p['target_ladder_dev_bpb']}
   test=bpb(w,*te);end=datetime.now(timezone.utc).isoformat();fin=weights_sha(w)
   run={'tokens':n,'steps':step,'warmup_steps_completed':p['warmup_steps'],'parameters':NPARAM,'gpu_ticks':0,'train_unique_target_positions':len(seen),'batch_schedule_sha256':sha(b''.join(schedule)),'initial_weight_sha256':ini,'final_weight_sha256':fin,'train_last_batch_bpb':loss,'dev_bpb':curve[-1]['dev_bpb'],'test_bpb':test,'dev_targets':len(dv[1]),'test_targets':len(te[1]),'curve':curve,'step_completion_clock':step_clock,'first_observed_target_hits':hits,'targets_completed_by_train_only_deadline':by_train,'targets_completed_by_inclusive_deadline':by_inclusive,'test_evaluations':1,'test_used_for_selection':False,'start_utc':start,'end_utc':end,'elapsed_train_seconds':train_s,'elapsed_inclusive_seconds':time.perf_counter()-tm}
   r=receipt_payload(p,plan_sha,arm,seed,run);validate_run(r,p,plan_sha,arm,seed)
   write_once(ROOT/'runs'/f'{arm}-{seed}.json',r)
 files={f.name:sha(f.read_bytes()) for f in sorted((ROOT/'runs').glob('*.json'))}
 msha=write_once(ROOT/'RUN-MANIFEST.json',{'plan_sha256':plan_sha,'files':files})
 result=aggregate(ROOT/'PLAN.json',plan_sha,ROOT/'runs',ROOT/'RUN-MANIFEST.json',msha)
 write_once(ROOT/'OBSERVED.json',result)
 print('plan',plan_sha,'receipt_manifest',msha,'test_bpb', {a:[r['test_bpb'] for r in rs] for a,rs in result['run_receipts'].items()})
if __name__=='__main__':
 if sys.argv[1]=='plan':print(write_once(ROOT/'PLAN.json',plan()))
 elif sys.argv[1]=='train':train(sys.argv[2])
 else:raise SystemExit('plan or train <externally pinned plan sha>')
