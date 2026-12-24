"""Matched independent GMP vs Rattle ntt; explicit conversions and phase timing."""
import ctypes as C,ctypes.util,pathlib,json,time,statistics,random,resource,sys
sys.set_int_max_str_digits(200000)
P=pathlib.Path(__file__).resolve().parent
l=C.CDLL(str(P/'libntt.so'));U=C.c_uint64;Ptr=C.c_void_p
def bind(name,args):
 f=getattr(l,name);f.argtypes=args;f.restype=U;return f
mul=bind('rattle_ntt_mul',[Ptr,U,Ptr,U,Ptr,U,Ptr,Ptr,U,Ptr,U,U])
transform=bind('rattle_ntt_transform',[Ptr,U,U,U])
pointwise=bind('rattle_ntt_pointwise',[Ptr,Ptr,U,U])
merge=bind('rattle_ntt_merge',[Ptr,Ptr,Ptr,Ptr,U,U,U])
class MPZ(C.Structure):
 _fields_=[('alloc',C.c_int),('size',C.c_int),('limbs',C.POINTER(C.c_ulong))]
g=C.CDLL(ctypes.util.find_library('gmp') or 'libgmp.so.10');Z=C.POINTER(MPZ)
def gs(name,args,rest=None):
 f=getattr(g,'__gmpz_'+name);f.argtypes=args;f.restype=rest;return f
init=gs('init',[Z]);clear=gs('clear',[Z]);setstr=gs('set_str',[Z,C.c_char_p,C.c_int],C.c_int);gmul=gs('mul',[Z,Z,Z]);getstr=gs('get_str',[Ptr,C.c_int,Z],Ptr);size=gs('sizeinbase',[Z,C.c_int],C.c_size_t)
def dec(a):return (str(a[-1])+''.join(f'{x:04d}' for x in reversed(a[:-1]))).lstrip('0') or '0'
def limbs(s):return [int(s[max(0,i-4):i]) for i in range(len(s),0,-4)] or [0]
def arr(v):return (C.c_uint32*len(v))(*v)
def ptr(a):return C.addressof(a)
def timefn(f):
 t=time.perf_counter_ns();v=f();return v,(time.perf_counter_ns()-t)/1e9
rng=random.Random(91820261224)
def data(m):return [rng.randrange(10000) for _ in range(m)]
def setup(a,b):
 la,lb=len(a),len(b);assert 1<=la<=33554432 and 1<=lb<=33554432
 conv=la+lb-1;n=1<<(conv-1).bit_length();cap=la+lb
 assert n<=67108864 and 8*n+4*conv+4*(la+lb+cap)<=64*2**20
 return arr(a),arr(b),(C.c_uint32*cap)(),(C.c_uint32*n)(),(C.c_uint32*n)(),(C.c_uint32*conv)(),n,conv,cap
def ntt_native(pack,a,b):
 A,B,O,X,Y,R,n,conv,cap=pack
 return mul(ptr(A),len(a),ptr(B),len(b),ptr(O),cap,ptr(X),ptr(Y),n,ptr(R),conv,8*n+4*conv)
def phases(pack,a,b):
 A,B,O,X,Y,R,n,conv,cap=pack
 ts={}
 for k in (0,1):
  def stage():
   C.memset(ptr(X),0,4*n);C.memset(ptr(Y),0,4*n);C.memmove(ptr(X),ptr(A),4*len(a));C.memmove(ptr(Y),ptr(B),4*len(b))
  _,ts[f'prime{k}_load_zero']=timefn(stage)
  for label,f in [('fwd_x',lambda:transform(ptr(X),n,k,0)),('fwd_y',lambda:transform(ptr(Y),n,k,0)),('pointwise',lambda:pointwise(ptr(X),ptr(Y),n,k)),('inverse',lambda:transform(ptr(X),n,k,1))]:
   v,ts[f'prime{k}_{label}']=timefn(f);assert v==n
  if k==0:_,ts['save_p0']=timefn(lambda:C.memmove(ptr(R),ptr(X),4*conv))
 used,ts['crt_carry_publish']=timefn(lambda:merge(ptr(R),ptr(X),ptr(Y),ptr(O),len(a),len(b),cap));assert used
 return used,ts
def one(m,rep=7):
 a,b=data(m),data(m);a[-1]|=1;b[-1]|=1
 # Avoid forcing leading digit to 10000: OR1 of 9999 remains9999.
 rss0=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
 pack,r_setup=timefn(lambda:setup(a,b));A,B,O,X,Y,R,n,conv,cap=pack
 gvars=[MPZ(),MPZ(),MPZ()]
 for v in gvars:init(C.byref(v))
 x,y,z=gvars
 try:
  def gconv():
   assert setstr(C.byref(x),dec(a).encode(),10)==0
   assert setstr(C.byref(y),dec(b).encode(),10)==0
  _,g_setup=timefn(gconv)
  used=ntt_native(pack,a,b);assert used
  gmul(C.byref(z),C.byref(x),C.byref(y))
  def gout():
   buf=C.create_string_buffer(size(C.byref(z),10)+2);assert getstr(buf,10,C.byref(z));return limbs(buf.value.decode())
  ref,g_out=timefn(gout)
  actual,r_out=timefn(lambda:list(O)[:used]);assert actual==ref
  rt=[];gt=[]
  for j in range(rep):
   for arm in ([0,1] if j%2==0 else [1,0]):
    if arm==0:
     u,t=timefn(lambda:ntt_native(pack,a,b));assert u==used;rt.append(t)
    else:
     _,t=timefn(lambda:gmul(C.byref(z),C.byref(x),C.byref(y)));gt.append(t)
  assert list(O)[:used]==gout()
  phased,pt=phases(pack,a,b);assert phased==used and list(O)[:used]==ref
  rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
  return dict(limbs_per_operand=m,n=n,conv=conv,workspace_bytes=8*n+4*conv,input_output_bytes=4*(len(a)+len(b)+cap),rattle_native_median_s=statistics.median(rt),gmp_native_median_s=statistics.median(gt),rattle_setup_s=r_setup,gmp_decimal_conversion_s=g_setup,rattle_output_materialization_s=r_out,gmp_decimal_output_conversion_s=g_out,phase_s=pt,process_peak_before_kib=rss0,process_peak_after_kib=rss,exact=True)
 finally:
  for v in gvars:clear(C.byref(v))
if __name__=='__main__':
 for m in (16,64,256,1024,4096,8192):
  print(json.dumps(one(m)),flush=True)
