"""Separate fresh process total RSS measurement, same imports and same seed/limbs."""
import ctypes as C,resource,hashlib,struct,json,sys,random
from benchmark import setup,ntt_native,dec,limbs,MPZ,init,clear,setstr,gmul,getstr,size
mode=sys.argv[1];assert mode in ('rattle','gmp')
m=8192
rng=random.Random(12345);a=[rng.randrange(10000) for _ in range(m)];b=[rng.randrange(10000) for _ in range(m)]
a[-1]|=1;b[-1]|=1
rss0=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
if mode=='rattle':
 pack=setup(a,b);used=ntt_native(pack,a,b);assert used
 A,B,O,X,Y,R,n,conv,cap=pack
 out=list(O)[:used];workspace=8*n+4*conv;primary_input_output=4*(len(a)+len(b)+cap)
else:
 x,y,z=MPZ(),MPZ(),MPZ()
 for v in (x,y,z):init(C.byref(v))
 try:
    assert setstr(C.byref(x),dec(a).encode(),10)==0 and setstr(C.byref(y),dec(b).encode(),10)==0
    gmul(C.byref(z),C.byref(x),C.byref(y));buf=C.create_string_buffer(size(C.byref(z),10)+2);assert getstr(buf,10,C.byref(z));out=limbs(buf.value.decode())
 finally:
    for v in (x,y,z):clear(C.byref(v))
 workspace=None;primary_input_output=None
rss1=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
h=hashlib.sha256(b''.join(struct.pack('<I',v) for v in out)).hexdigest()
print(json.dumps(dict(mode=mode,limbs=m,peak_before_kib=rss0,peak_after_kib=rss1,peak_delta_kib=rss1-rss0,workspace_bytes=workspace,input_output_bytes=primary_input_output,canonical_output_limbs=len(out),output_sha256=h)))
