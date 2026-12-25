import ctypes as C,ctypes.util,random,struct,json
from fractions import Fraction as Q
lib=C.CDLL(ctypes.util.find_library('m')); fmaf=lib.fmaf;fmaf.argtypes=[C.c_float,C.c_float,C.c_float];fmaf.restype=C.c_float
def f(x):return struct.unpack('<f',struct.pack('<I',x))[0]
def bits(x):return struct.unpack('<I',struct.pack('<f',x))[0]
def enc(s,e,m):return (s<<31)|(e<<23)|(m-(1<<23))
def rne(s,k):
 q,r=divmod(s,1<<k);h=1<<(k-1);return q+int(r>h or (r==h and q%2==1))
def direct(s,ec,a,b,c):
 raw=a*b+(c<<23);k=24 if raw<1<<48 else 25
 q=rne(raw,k);e=ec+k-23
 if q==1<<24:q=1<<23;e+=1
 return enc(s,e,q)
rng=random.Random(251225);n=0;bad=0;first=None;shifts=[0,0]
for _ in range(30000):
 ea=rng.randint(1,254);eb=rng.randint(1,254);ec=ea+eb-127
 if not 1<=ec<=251:continue
 a,b,c=(rng.randrange(1<<23,1<<24) for _ in range(3));sa=rng.randrange(2);sb=rng.randrange(2);sign=sa^sb
 A,B,C0=enc(sa,ea,a),enc(sb,eb,b),enc(sign,ec,c)
 out=direct(sign,ec,a,b,c);ref=bits(fmaf(f(A),f(B),f(C0)))
 assert out==ref
 unfused=bits(f(bits(f(A)*f(B)))+f(C0))
 if unfused!=out:
  bad+=1
  if first is None:first=dict(a=hex(A),b=hex(B),c=hex(C0),correct=hex(out),unfused=hex(unfused))
 n+=1;shifts[int(a*b+(c<<23)>=1<<48)]+=1
assert bad>0
print(json.dumps({'aligned_normal_same_sign_cases':n,'single_round_matches_libm_fmaf':n,'unfused_wrong':bad,'shift24_shift25':shifts,'first_counterexample':first,'scope':'same-sign aligned exponent only; not universal FMA or GPU semantics'},indent=2))
