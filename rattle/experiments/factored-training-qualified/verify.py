import ctypes as C, numpy as np, hashlib,json,resource
from pathlib import Path
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha('librattle_factor.so')=='b1abab2915015acd3c6e3421bd13dd49026acc034ac913d81bca2b1074340324'
assert sha('libc_factor.so')=='81039b259beafc6c21955952adee3bba21d17b53fd9569a9f8d607328d5d9f5d'
P=C.POINTER(C.c_float)
def fn(path,sym):
 f=getattr(C.CDLL(str(Path(path).resolve())),sym);f.argtypes=[P]*6+[C.c_uint64]*2+[C.c_float]*7;f.restype=C.c_uint64;return f
r=fn('librattle_factor.so','factor_update');c=fn('libc_factor.so','factor_c')
f=np.float32
ptr=lambda x:x.ctypes.data_as(P)
params=0;comp=0;scalar_checks=0
for nr,nc in [(1,1),(2,3),(7,13),(31,17),(64,64),(256,256)]:
 for seed in (70,71,72):
  rng=np.random.default_rng(seed);w=rng.normal(0,.03,(nr,nc)).astype(f);state=[w,np.zeros_like(w),np.zeros(nr,f),np.zeros(nc,f),np.zeros(nc,f)];q=[v.copy() for v in state];s=[v.copy() for v in state]
  for t in range(1,9):
   g=np.zeros_like(w) if seed==70 and t==1 else rng.normal(0,.1,(nr,nc)).astype(f)
   scalars=[f(x) for x in (.006,.01,.9,.999,1-.9**t,1-.999**t,1e-8)]
   for k,fun in ((state,r),(q,c)):
    assert fun(ptr(k[0]),ptr(g),*[ptr(x) for x in k[1:]],nr,nc,*[float(x) for x in scalars])==nr*nc
   assert all(np.array_equal(a.view(np.uint32),b.view(np.uint32)) for a,b in zip(state,q)),(nr,nc,seed,t)
   comp+=sum(x.size for x in state);params+=nr*nc
   if nr*nc<=100:
    lr,decay,b1,b2,c1,c2,eps=scalars;wp,mp,rp,cp,sp=s;sp.fill(0);total=f(0)
    for i in range(nr):
     acc=f(0)
     for j in range(nc):
      z=f(g[i,j]*g[i,j]);acc=f(acc+z);sp[j]=f(sp[j]+z)
     rp[i]=f(f(b2*rp[i])+f(f(1-b2)*f(acc/f(nc))));total=f(total+rp[i])
    for j in range(nc):cp[j]=f(f(b2*cp[j])+f(f(1-b2)*f(sp[j]/f(nr))))
    avg=f(total/f(nr));wdec=f(1-f(lr*decay))
    for i in range(nr):
     for j in range(nc):
      mm=f(f(b1*mp[i,j])+f(f(1-b1)*g[i,j]));vv=f(f(rp[i]/avg)*cp[j]) if avg>0 else f(0);den=f(f(np.sqrt(f(vv/c2)))+eps);mp[i,j]=mm;wp[i,j]=f(f(wp[i,j]*wdec)-f(f(lr*f(mm/c1))/den))
    assert all(np.array_equal(a.view(np.uint32),b.view(np.uint32)) for a,b in zip(state,s)),(nr,nc,seed,t,'scalar');scalar_checks+=sum(x.size for x in state)
w=np.ones((4,4),f);g=w.copy();m=np.zeros_like(w);row=np.zeros(4,f);col=np.zeros(4,f);scratch=np.zeros(4,f);arrs=[w,g,m,row,col,scratch];before=[x.copy() for x in arrs];args=[ptr(x) for x in arrs];valid=[.006,.01,.9,.999,.1,.001,1e-8];bad=[(args,0,4,valid),(args,65536,4,valid),(args,4,4,[.006,.01,.9,.999,0,.001,1e-8]),([args[0],args[0],*args[2:]],4,4,valid),([*args[:4],args[3],args[5]],4,4,valid),([None,*args[1:]],4,4,valid)]
for a,nr,nc,sc in bad:
 assert r(*a,nr,nc,*sc)==0
 assert all(np.array_equal(x,y) for x,y in zip(arrs,before))
print(json.dumps(dict(c_exact_words=comp,scalar_exact_words=scalar_checks,updated_elements=params,malformed_rejected=len(bad),rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='sequential FP32 native reference checks, caller validates inputs, not convergence or whole proof')),flush=True)
