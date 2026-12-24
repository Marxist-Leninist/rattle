import os, base as b, numpy as np, ctypes as C, sys,time,json,resource,hashlib
from pathlib import Path
P=C.POINTER(C.c_float);ptr=lambda x:x.ctypes.data_as(P);f=np.float32
root=Path(os.environ.get('RATTLE_FACTOR_DIR','.'));lib=b.lib('rattle')
assert hashlib.sha256((root/'librattle_factor.so').read_bytes()).hexdigest()==os.environ.get('RATTLE_FACTOR_SHA256','b1abab2915015acd3c6e3421bd13dd49026acc034ac913d81bca2b1074340324')
factor=C.CDLL(str(root/'librattle_factor.so')).factor_update;factor.argtypes=[P]*6+[C.c_uint64]*2+[C.c_float]*7;factor.restype=C.c_uint64
mode,seed,lr,steps,split=sys.argv[1:];seed=int(seed);lr=float(lr);steps=int(steps);assert mode in ('dense','factor') and split in ('dev','test')
p=b.init(seed);m={k:np.zeros_like(x) for k,x in p.items()};v={};scratch={}
for k,x in p.items():
 if mode=='factor' and x.ndim==2 and sum(x.shape)<x.size:
  v[k+'_row']=np.zeros(x.shape[0],f);v[k+'_col']=np.zeros(x.shape[1],f);scratch[k]=np.zeros(x.shape[1],f)
 else:v[k]=np.zeros_like(x)
rng=np.random.default_rng(seed+414);ev=b.evset(split);t=0;train=0.;opt=0.;snap={};peak=0
state_bytes=sum(x.nbytes for x in [*m.values(),*v.values()]);scratch_bytes=sum(x.nbytes for x in scratch.values())
def state():return {**{'p_'+k:x for k,x in p.items()},**{'m_'+k:x for k,x in m.items()},**{'v_'+k:x for k,x in v.items()}}
def digest():return hashlib.sha256(b''.join(x.tobytes() for x in state().values())).hexdigest()
while t<steps or (split=='test' and 'equal_time' not in snap):
 start=time.perf_counter();a=b.batch(rng);loss,g=b.forward(p,a,True);t+=1;st=time.perf_counter()
 for k,x in p.items():
  gg=np.ascontiguousarray(g[k],dtype=f);assert np.isfinite(gg).all() and np.isfinite(x).all();sc=[float(f(z)) for z in (lr,.01 if k!='bias' else 0,.9,.999,1-.9**t,1-.999**t,1e-8)]
  if k in scratch:
   r,c,s=v[k+'_row'],v[k+'_col'],scratch[k];assert all(np.isfinite(z).all() for z in (r,c,m[k])) and (r>=0).all() and (c>=0).all();assert factor(ptr(x),ptr(gg),ptr(m[k]),ptr(r),ptr(c),ptr(s),*x.shape,*sc)==x.size
  else:
   y=v[k];assert np.isfinite(y).all() and (y>=0).all();assert lib(ptr(x),ptr(gg),ptr(m[k]),ptr(y),x.size,*sc)==x.size
 end=time.perf_counter();train+=end-start;opt+=end-st;assert np.isfinite(loss) and t<100000
 if t==8:
  ck=Path(f'ckpt-{mode}-{seed}-{lr}.npz');np.savez(ck,**state(),rng=np.array(json.dumps(rng.bit_generator.state)))
  with np.load(ck,allow_pickle=False) as data:
   assert all(np.array_equal(x,data[k]) for k,x in state().items());rng.bit_generator.state=json.loads(str(data['rng']))
 if t==steps:snap['equal_tokens']={'steps':t,'target_bytes':t*b.B*b.T,'seconds':train,'optimizer_seconds':opt,'loss':b.score(p,ev),'state_sha':digest()}
 if split=='test' and train>=60 and 'equal_time' not in snap:snap['equal_time']={'steps':t,'target_bytes':t*b.B*b.T,'seconds':train,'optimizer_seconds':opt,'loss':b.score(p,ev),'state_sha':digest()}
print(json.dumps({'mode':mode,'seed':seed,'lr':lr,'split':split,'params':sum(x.size for x in p.values()),'persistent_bytes':state_bytes,'scratch_bytes':scratch_bytes,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'corpus_sha':b.sha(b.manifest_bytes),'snapshots':snap}),flush=True)
