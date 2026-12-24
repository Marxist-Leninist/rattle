"""Matched actual native recur/cache/C and GMP, all same input/output. No timing until qualified."""
import ctypes as C,json,statistics,random,time,pathlib,resource
from benchmark import setup,ntt_native,dec,limbs,MPZ,init,clear,setstr,gmul,getstr,size
P=pathlib.Path(__file__).resolve().parent
L=C.CDLL(str(P/'libntt.so'));CC=C.CDLL(str(P/'libc_ntt.so'));U=C.c_uint64;Ptr=C.c_void_p
types=[Ptr,U,Ptr,U,Ptr,U,Ptr,Ptr,U,Ptr,U,U]
cf=CC.c_ntt_mul;cf.argtypes=types;cf.restype=U
nf=L.rattle_ntt_mul_cached;nf.argtypes=types[:-1]+[Ptr,U,U];nf.restype=U
def ptr(x):return C.addressof(x)
rng=random.Random(91820261224)
for m in (16,64,256,1024,4096,8192):
 a,b=[rng.randrange(10000) for _ in range(m)],[rng.randrange(10000) for _ in range(m)];a[-1]|=1;b[-1]|=1
 pack=setup(a,b);A,B,O,X,Y,R,n,conv,cap=pack;tc=max(1,n//8)
 assert 8*n+4*conv+4*tc+4*(len(a)+len(b)+cap)<=64*2**20
 T=(C.c_uint32*tc)()
 args=[ptr(A),len(a),ptr(B),len(b),ptr(O),cap,ptr(X),ptr(Y),n,ptr(R),conv]
 calls=[lambda:ntt_native(pack,a,b),lambda:nf(*args,ptr(T),tc,8*n+4*conv+4*tc),lambda:cf(*args,8*n+4*conv)]
 names=['rattle_recur','rattle_cache','c_recur','gmp']
 x,y,z=MPZ(),MPZ(),MPZ()
 for v in (x,y,z):init(C.byref(v))
 try:
  t=time.perf_counter();assert setstr(C.byref(x),dec(a).encode(),10)==0 and setstr(C.byref(y),dec(b).encode(),10)==0
  conversion=time.perf_counter()-t
  def gcall():gmul(C.byref(z),C.byref(x),C.byref(y));return 1
  gcall()
  def gout():
   buf=C.create_string_buffer(size(C.byref(z),10)+2);assert getstr(buf,10,C.byref(z));return limbs(buf.value.decode())
  ref=gout()
  for f in calls:
   used=f();assert used==len(ref) and list(O)[:used]==ref
  calls.append(gcall);times=[[] for _ in calls]
  for j in range(7):
   for i in list(range(j%4,4))+list(range(j%4)):
    t=time.perf_counter_ns();v=calls[i]();times[i].append((time.perf_counter_ns()-t)/1e9)
    if i<3:assert v==len(ref) and list(O)[:v]==ref
    else:assert v and gout()==ref
  print(json.dumps(dict(limbs=m,n=n,workspace_recur=8*n+4*conv,workspace_cached=8*n+4*conv+4*tc,median_seconds={k:statistics.median(v) for k,v in zip(names,times)},gmp_input_conversion_s=conversion,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,exact=True)),flush=True)
 finally:
  for v in (x,y,z):clear(C.byref(v))
