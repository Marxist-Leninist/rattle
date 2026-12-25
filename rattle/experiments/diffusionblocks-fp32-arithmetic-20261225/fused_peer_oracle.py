"""Independent exact FP32 fused sequence oracle for distinct peer sm75 bodies.
The source order is supplied by the independently inspected SASS receipt,
not transferred from the unfused v2 PTX matrix dot loops.
"""
from fractions import Fraction as Q
import ctypes as C,ctypes.util,random,json,math
import numpy as np
lib=C.CDLL(ctypes.util.find_library('m'))
fmaf=lib.fmaf; fmaf.argtypes=[C.c_float,C.c_float,C.c_float];fmaf.restype=C.c_float
rng=random.Random(166075)
def p2(e):return Q(1<<e) if e>=0 else Q(1,1<<(-e))
def fv(x):
 e=(x>>23)&255;f=x&0x7fffff;sg=-1 if x>>31 else 1;assert e!=255
 return sg*Q(f)*p2(-149) if e==0 else sg*Q((1<<23)+f)*p2(e-150)
def nearest(x):
 q,r=divmod(x.numerator,x.denominator);t=2*r
 return q+int(t>x.denominator or (t==x.denominator and q%2==1))
def bits(x,zero=0):
 if x==0:return zero<<31
 sign=int(x<0);x=abs(x);e=x.numerator.bit_length()-x.denominator.bit_length()
 if x<p2(e):e-=1
 if e<-126:return sign<<31|nearest(x*p2(149))
 if e>127:return sign<<31|0x7f800000
 m=nearest(x*p2(23-e))
 if m==1<<24:m>>=1;e+=1
 if e>127:return sign<<31|0x7f800000
 return sign<<31|((e+127)<<23)|(m-(1<<23))
def mul(a,b):return bits(fv(a)*fv(b),(a>>31)^(b>>31))
def add(a,b):return bits(fv(a)+fv(b),int(a==b==0x80000000))
def fma(a,b,c):
 z=fv(a)*fv(b)+fv(c);sz=int(z==0 and (a&0x7fffffff==0 or b&0x7fffffff==0) and ((a>>31)^(b>>31))==1 and c==0x80000000)
 return bits(z,sz)
def fl(x):return np.array([x],np.uint32).view(np.float32)[0]
def nb(x):return int(np.array([x],np.float32).view(np.uint32)[0])
def hostmul(a,b):return nb(np.float32(fl(a)*fl(b)))
def hostadd(a,b):return nb(np.float32(fl(a)+fl(b)))
def hostfma(a,b,c):return nb(fmaf(float(fl(a)),float(fl(b)),float(fl(c))))
def finite(x):return (x>>23)&255!=255
N=12000;mutants={k:0 for k in ['axpby_unfused','axpby_reversed_fma','muladd_unfused','relu_unfused','sqdiff_unfused']};zero_excluded=0
for _ in range(N):
 x,z,a,b=[(rng.randrange(2)<<31)|(rng.randrange(115,140)<<23)|rng.randrange(1<<23) for _ in range(4)]
 # exact SASS order supplied by independent disassembly agent
 ax=fma(z,b,mul(x,a));axhost=hostfma(z,b,hostmul(x,a));assert ax==axhost
 rev=fma(x,a,mul(z,b));un=ax if False else add(mul(x,a),mul(z,b))
 mutants['axpby_unfused']+=un!=ax;mutants['axpby_reversed_fma']+=rev!=ax
 ma=mul(fma(x,z,b),a);assert ma==hostmul(hostfma(x,z,b),a);mutants['muladd_unfused']+=mul(add(mul(x,z),b),a)!=ma
 # For finite nonzero x, FMNMX max(0,x) agrees mathematically.
 # Exceptional NaN/-0 behavior is explicitly outside this scope.
 if ax&0x7fffffff:
  rel=0 if fv(ax)<0 else ax;relhost=0 if fl(axhost)<0 else axhost;assert rel==relhost
  wrong=0 if fv(un)<0 else un;mutants['relu_unfused']+=wrong!=rel
 else:zero_excluded+=1
 d=add(x,z^0x80000000);sq=mul(d,d);sd=fma(sq,a,b);hostd=hostadd(x,z^0x80000000);assert sd==hostfma(hostmul(hostd,hostd),a,b)
 mutants['sqdiff_unfused']+=add(mul(sq,a),b)!=sd
 assert all(finite(t) for t in (ax,ma,sd))
assert all(v>0 for v in mutants.values())
print(json.dumps({'finite_random_tuples':N,'fused_sequences':'axpby fma(z,b,rn(x*a)); muladd rn(fma(x,z,b)*a); relu finite max(0,axpby); sqdiff d=rn(x+(-z)), sq=rn(d*d), fma(sq,a,b)','reference':'Fraction exact RNE vs standard CPU libm.fmaf and FP32 separate operations','zero_relu_excluded':zero_excluded,'wrong_sequence_mutant_counterexamples':mutants,'gpu_executed':False},sort_keys=True,indent=2))
