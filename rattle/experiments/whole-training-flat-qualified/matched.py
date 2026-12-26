import ctypes as C, numpy as np, base as b, os, sys, time, json, resource, hashlib, statistics as S
from pathlib import Path
P=C.POINTER(C.c_float); ptr=lambda x:x.ctypes.data_as(P); f=np.float32
ROOT=Path(__file__).resolve().parent
def load(path,symbol,nargs,nints):
    dll=C.CDLL(str(ROOT/path)); fn=getattr(dll,symbol); fn.argtypes=[P]*nargs+[C.c_uint64]*nints+[C.c_float]*7; fn.restype=C.c_uint64;return fn
FUN={'c':(load('c-factor.so','factor_c',6,2),load('c-adamw.so','adamw_c',4,1)), 'rattle':(load('rattle-factor.so','factor_update',6,2),load('rattle-adamw.so','rattle_adamw_fused',4,1))}
class Arm:
 def __init__(self,mode,seed):
  self.mode=mode;self.p=b.init(seed);self.m={k:np.zeros_like(x) for k,x in self.p.items()};self.v={};self.scratch={}
  for k,x in self.p.items():
   if x.ndim==2 and sum(x.shape)<x.size:
    self.v[k+'_row']=np.zeros(x.shape[0],f);self.v[k+'_col']=np.zeros(x.shape[1],f);self.scratch[k]=np.zeros(x.shape[1],f)
   else:self.v[k]=np.zeros_like(x)
  self.rng=np.random.default_rng(seed+414);self.step=0;self.timings=[]
 def state(self):return {**{'p_'+k:x for k,x in self.p.items()},**{'m_'+k:x for k,x in self.m.items()},**{'v_'+k:x for k,x in self.v.items()}}
 def digest(self):return hashlib.sha256(b''.join(x.tobytes() for x in self.state().values())).hexdigest()
 def run(self,lr):
  t=self.step+1; start=time.perf_counter_ns(); cpu=time.process_time_ns(); a=b.batch(self.rng); data=time.perf_counter_ns(); loss,g=b.forward(self.p,a,True); fw=time.perf_counter_ns(); cfw=time.process_time_ns()
  fact,dense=FUN[self.mode]
  for k,x in self.p.items():
   gg=np.ascontiguousarray(g[k],dtype=f);assert np.isfinite(gg).all() and np.isfinite(x).all()
   sc=[float(f(z)) for z in (lr,.01 if k!='bias' else 0,.9,.999,1-.9**t,1-.999**t,1e-8)]
   if k in self.scratch:
    r,c,s=self.v[k+'_row'],self.v[k+'_col'],self.scratch[k]
    assert all(np.isfinite(z).all() for z in (r,c,self.m[k])) and (r>=0).all() and (c>=0).all()
    assert fact(ptr(x),ptr(gg),ptr(self.m[k]),ptr(r),ptr(c),ptr(s),*x.shape,*sc)==x.size
   else:
    y=self.v[k];assert np.isfinite(y).all() and (y>=0).all()
    assert dense(ptr(x),ptr(gg),ptr(self.m[k]),ptr(y),x.size,*sc)==x.size
  end=time.perf_counter_ns();ce=time.process_time_ns();self.step=t
  assert np.isfinite(loss)
  self.timings.append((end-start,ce-cpu,end-fw,ce-cfw,fw-data,data-start))
  return loss,a
 def checkpoint(self,name):
  path=ROOT/name; saved=self.state()
  np.savez(path,**saved,rng=np.array(json.dumps(self.rng.bit_generator.state)))
  with np.load(path,allow_pickle=False) as z:
   assert all(np.array_equal(x,z[k]) for k,x in saved.items())
   for k,x in saved.items():x[:]=z[k]
   self.rng.bit_generator.state=json.loads(str(z['rng']))
  return hashlib.sha256(path.read_bytes()).hexdigest()
 def summary(self,ev):
  rows=np.array(self.timings[8:]);full=np.array(self.timings)
  return dict(steps=self.step,params=sum(x.size for x in self.p.values()),state_sha=self.digest(),loss=b.score(self.p,ev),total_wall_s=float(full[:,0].sum()/1e9),total_cpu_s=float(full[:,1].sum()/1e9),optimizer_wall_s=float(full[:,2].sum()/1e9),optimizer_cpu_s=float(full[:,3].sum()/1e9),median_step_wall_ns=float(np.median(rows[:,0])),median_step_cpu_ns=float(np.median(rows[:,1])),median_opt_wall_ns=float(np.median(rows[:,2])),median_opt_cpu_ns=float(np.median(rows[:,3])),median_forward_backward_ns=float(np.median(rows[:,4])),median_data_ns=float(np.median(rows[:,5])))
def campaign(B,T,steps,seed):
 b.B,b.T=B,T;b.MASK=np.triu(np.ones((T,T),bool),1)
 ev=b.evset('test'); a,c=Arm('c',seed),Arm('rattle',seed)
 checkpoint={}
 for step in range(steps):
  order=[a,c] if (step+seed)%2==0 else [c,a]
  v={q.mode:q.run(.003) for q in order}
  assert v['c'][0]==v['rattle'][0],(B,T,seed,step,v['c'][0],v['rattle'][0])
  assert np.array_equal(v['c'][1],v['rattle'][1])
  if step in (0,7,31,127,steps-1):assert a.digest()==c.digest(),(B,T,seed,step)
  if step==7:
   for q in (a,c):checkpoint[q.mode]=q.checkpoint(f'ckpt-{B}-{T}-{seed}-{q.mode}.npz')
  if step in (127,steps-1): print('progress',B,T,seed,step+1,flush=True)
 x,y=a.summary(ev),c.summary(ev);assert x['state_sha']==y['state_sha'] and x['loss']==y['loss']
 return dict(B=B,T=T,seed=seed,target_bytes=B*T*steps,C=x,Rattle=y,checkpoint=checkpoint,corpus_sha=b.sha(b.manifest_bytes),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,wall_speedup=x['total_wall_s']/y['total_wall_s'],cpu_speedup=x['total_cpu_s']/y['total_cpu_s'],optimizer_cpu_speedup=x['optimizer_cpu_s']/y['optimizer_cpu_s'])
if __name__=='__main__':
 configs=[(2,32,768),(8,64,384)]
 for B,T,steps in configs:
  for seed in [18601,18602,18603]:
   row=campaign(B,T,steps,seed)
   with open('results.ndjson','a') as fobj:fobj.write(json.dumps(row,sort_keys=True)+'\n')
   print(json.dumps(row),flush=True)
