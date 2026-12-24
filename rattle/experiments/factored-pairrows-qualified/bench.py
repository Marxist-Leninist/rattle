import os,ctypes as C,numpy as np,time,json,statistics,hashlib
from pathlib import Path
P=C.POINTER(C.c_float);f=np.float32;ptr=lambda a:a.ctypes.data_as(P)
old=Path(os.environ['BASELINE_LIBRARY']); new=Path('librattle_factor.so').resolve()
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(old)=='b1abab2915015acd3c6e3421bd13dd49026acc034ac913d81bca2b1074340324'
def load(p):
 u=C.CDLL(str(p)).factor_update;u.argtypes=[P]*6+[C.c_uint64]*2+[C.c_float]*7;u.restype=C.c_uint64;return u
funcs=[load(old),load(new)]
rows=[]
for nr,nc,reps in [(64,64,40),(256,256,30),(1024,1024,5)]:
 times=[[],[]];words=0
 for trial in range(7):
  rng=np.random.default_rng(29600+trial);p=rng.normal(0,.03,(nr,nc)).astype(f);g=rng.normal(0,.05,p.shape).astype(f)
  initial=[p,g,np.zeros_like(p),np.zeros(nr,f),np.zeros(nc,f),np.zeros(nc,f)]
  after={}
  for arm in ([0,1] if trial%2==0 else [1,0]):
   a=[x.copy() for x in initial];u=funcs[arm];args=[ptr(x) for x in a]
   for it in range(1,4):
    sc=[float(f(x)) for x in (.003,.01,.9,.999,1-.9**it,1-.999**it,1e-8)]
    assert u(*args,nr,nc,*sc)==nr*nc
   t=time.perf_counter()
   for it in range(4,reps+4):
    sc=[float(f(x)) for x in (.003,.01,.9,.999,1-.9**it,1-.999**it,1e-8)]
    assert u(*args,nr,nc,*sc)==nr*nc
   times[arm].append((time.perf_counter()-t)/reps)
   after[arm]=a
  for x,y in zip(after[0],after[1]):
   assert np.array_equal(x.view(np.uint32),y.view(np.uint32));words+=x.size
 rows.append(dict(rows=nr,cols=nc,reps=reps,cases=7,exact_words=words,baseline_seconds=times[0],candidate_seconds=times[1],median_speedup=statistics.median(a/b for a,b in zip(*times))))
print(json.dumps(dict(baseline_sha=sha(old),candidate_sha=sha(new),rows=rows)))
