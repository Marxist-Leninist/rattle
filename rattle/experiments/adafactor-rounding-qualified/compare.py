import numpy as np,math,json,resource
f=np.float32
# Independent ordered FP32 surrogate of pinned production torch expressions; NOT actual torch/CUDA.
def base(R,C,corr):
 rm=R.mean(dtype=f)
 return (f(1)/np.sqrt(np.maximum((R/rm)/f(corr),f(1e-30))),f(1)/np.sqrt(np.maximum(C/f(corr),f(1e-30))))
def reciprocal(R,C,corr):
 rm=R.mean(dtype=f);inv=f(1/corr)
 return (f(1)/np.sqrt(np.maximum((R/rm)*inv,f(1e-30))),f(1)/np.sqrt(np.maximum(C*inv,f(1e-30))))
def combine(R,C,corr):
 rm=R.mean(dtype=f)
 return (f(1)/np.sqrt(np.maximum(R/(rm*f(corr)),f(1e-30))),f(1)/np.sqrt(np.maximum(C/f(corr),f(1e-30))))
stats={k:{'exact_arrays':0,'mismatch_words':0,'cases':0,'nonfinite_disagreement':0,'max_rel_finite':0.} for k in ('reciprocal','combined')}
with np.errstate(over='ignore',under='ignore',invalid='ignore',divide='ignore'):
 for nr,nc in ((31,17),(128,256),(1024,8192),(8192,1024),(4096,4096)):
  for seed in range(8):
   rng=np.random.default_rng(34251+seed)
   for exponent in (2,8,15,30):
    R=np.exp(rng.uniform(-1,1,nr)*float(exponent)*math.log(10.)).astype(f);C=np.exp(rng.uniform(-1,1,nc)*float(exponent)*math.log(10.)).astype(f)
    if seed%2==0:R[0]=0;C[-1]=0
    for t in (1,2,8,64,1024,100000):
     corr=1.0-.999**t;a=base(R,C,corr)
     for name,fn in [('reciprocal',reciprocal),('combined',combine)]:
      b=fn(R,C,corr);s=stats[name];s['cases']+=1
      if all(np.array_equal(x.view(np.uint32),y.view(np.uint32)) for x,y in zip(a,b)):s['exact_arrays']+=1
      for x,y in zip(a,b):
       s['mismatch_words']+=int(np.count_nonzero(x.view(np.uint32)!=y.view(np.uint32)))
       s['nonfinite_disagreement']+=int(np.count_nonzero(np.isfinite(x)!=np.isfinite(y)))
       keep=np.isfinite(x)&np.isfinite(y)&(x!=0)
       if keep.any():s['max_rel_finite']=max(s['max_rel_finite'],float(np.max(np.abs(x[keep].astype(np.float64)-y[keep].astype(np.float64))/np.abs(x[keep].astype(np.float64)))))
    assert int(next(z.split()[1] for z in open('/proc/meminfo') if z.startswith('MemAvailable:')))>=8388608
    assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<990000
print(json.dumps({'scope':'independent ordered FP32 surrogate of pinned production factor-vector operations; synthetic factors; not torch/CUDA or live gradient','numpy':np.__version__,'stats':stats,'rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},indent=2))
