import ctypes as C,numpy as np,json
from pathlib import Path
P=C.POINTER(C.c_float)
def load(p):
 u=C.CDLL(str(Path(p).resolve())).factor_update;u.argtypes=[P]*6+[C.c_uint64]*2+[C.c_float]*7;u.restype=C.c_uint64;return u
a=load(__import__('os').environ['RATTLE_ORIGINAL_SO']);b=load('librattle_factor.so')
ptr=lambda x:x.ctypes.data_as(P); f=np.float32; words=0
for nr,nc in [(1,1),(5,7),(64,64),(128,257)]:
 for scale in [0.,1e-23,1e-20,1e-10,0.05]:
  rng=np.random.default_rng(537);p=rng.normal(0,.1,(nr,nc)).astype(f);g=(rng.normal(0,1,p.shape)*scale).astype(f)
  init=[p,g,rng.normal(0,.01,p.shape).astype(f),np.zeros(nr,f),np.zeros(nc,f),np.zeros(nc,f)]
  out=[]
  for u in (a,b):
   k=[x.copy() for x in init]
   for it in range(1,7):
    sc=[float(f(x)) for x in (.003,.01,.9,.999,1-.9**it,1-.999**it,1e-8)]
    assert u(*[ptr(x) for x in k],nr,nc,*sc)==nr*nc
   out.append(k)
  for x,y in zip(*out):assert np.array_equal(x.view(np.uint32),y.view(np.uint32));words+=x.size
print(json.dumps(dict(exact_words=words,controls=20,scope='sequential FP32 exact bitwise baseline, zero and tiny gradients')))
