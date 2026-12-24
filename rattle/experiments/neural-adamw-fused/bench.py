import ctypes as C,numpy as np,time,statistics as S,json,resource,sys
from pathlib import Path
p=C.POINTER(C.c_float)
args=[p,p,p,p,C.c_uint64]+[C.c_float]*7
libs={}
for tag,file,sym in [('rattle','librattle_adamw.so','rattle_adamw_fused'),('c','libc_adamw.so','adamw_c')]:
 lib=C.CDLL(str(Path(file).resolve()));f=getattr(lib,sym);f.argtypes=args;f.restype=C.c_uint64;libs[tag]=f
P=lambda a:a.ctypes.data_as(p)
sc=np.float32([.006,.01,.9,.999,1-.9**8,1-.999**8,1e-8])
def native(name,arr):
 a,g,m,v=arr
 assert all(z.dtype==np.float32 and z.flags.c_contiguous and z.size==a.size for z in arr)
 assert libs[name](*[P(z) for z in arr],a.size,*map(float,sc))==a.size
def np_update(arr):
 a,g,m,v=arr;lr,decay,b1,b2,c1,c2,eps=sc
 w=np.float32(1)-lr*decay
 m[:]=b1*m+(np.float32(1)-b1)*g
 v[:]=b2*v+(np.float32(1)-b2)*(g*g)
 a[:]=a*w-lr*(m/c1)/(np.sqrt(v/c2)+eps)
def fixture(n,seed):
 r=np.random.default_rng(seed);return [r.standard_normal(n,dtype=np.float32),r.standard_normal(n,dtype=np.float32)*.1,r.standard_normal(n,dtype=np.float32)*.01,r.random(n,dtype=np.float32)*.001]
def equal(x,y):
 stats=[]
 for i in (0,2,3):
  a,b=x[i],y[i];e=np.abs(a.astype(np.float64)-b.astype(np.float64))
  stats.append({'array':i,'bit_exact':int(np.count_nonzero(a.view(np.uint32)==b.view(np.uint32))),'n':len(a),'max_abs':float(e.max()),'allclose':bool(np.allclose(a,b,rtol=2e-6,atol=1e-7))})
 return stats
def main():
 rows=[]
 for n in [1,17,4096,65536,1048576]:
  init=fixture(n,803+n);r=[x.copy() for x in init];c=[x.copy() for x in init];z=[x.copy() for x in init]
  for i in range(8):native('rattle',r);native('c',c);np_update(z)
  e=equal(r,c);ez=equal(r,z);assert all(i['allclose'] for i in e+ez),(e,ez)
  assert np.array_equal(r[1],init[1])
  bad=[z.copy() for z in init];snapshot=[x.copy() for x in bad]
  assert libs['rattle'](P(bad[0]),P(bad[0]),P(bad[2]),P(bad[3]),n,*map(float,sc))==0
  assert all(np.array_equal(x,y) for x,y in zip(bad,snapshot))
  timed={}
  if n>=4096:
   for mode in ['rattle','c','numpy']:timed[mode]=[]
   for rep in range(21):
    modes=['rattle','c','numpy'];modes=modes[rep%3:]+modes[:rep%3]
    for mode in modes:
     a=[x.copy() for x in init]
     t=time.perf_counter_ns()
     if mode=='numpy':np_update(a)
     else:native(mode,a)
     timed[mode].append(time.perf_counter_ns()-t)
  rows.append({'n':n,'rattle_c_8steps':e,'rattle_numpy_8steps':ez,'timing_ns':timed,'median_ns':{k:S.median(v) for k,v in timed.items()},'logical_bytes_per_step':28*n})
  print(json.dumps(rows[-1]),flush=True)
 Path('bench.json').write_text(json.dumps(rows,indent=2))
 print('BENCH_OK',flush=True)
if __name__=='__main__':main()
