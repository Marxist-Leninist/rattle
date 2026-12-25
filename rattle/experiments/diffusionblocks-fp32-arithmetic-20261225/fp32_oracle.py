"""Independent exact Fraction/IEEE binary32 oracle and finite normal integer path.
NumPy compares separate hardware FP32 operations; actual CUDA lowering/driver
not inferred. Exact pinned PTX textual sequence audited for fwd/dx/dw.
"""
from fractions import Fraction as Q
import struct,random,json,hashlib,re,pathlib,math
import numpy as np
rng=random.Random(90620261225)
MASK=(1<<23)-1
def pow2(e):return Q(1<<e) if e>=0 else Q(1,1<<(-e))
def fval(bits):
 e=(bits>>23)&255;m=bits&MASK;s=-1 if bits>>31 else 1
 assert e!=255
 return s*Q(m)*pow2(-149) if e==0 else s*Q((1<<23)+m)*pow2(e-150)
def round_even(q):
 i,r=divmod(q.numerator,q.denominator);twice=2*r
 return i+int(twice>q.denominator or (twice==q.denominator and i%2==1))
def fbits(q,zero_sign=0):
 if q==0:return zero_sign<<31
 sign=int(q<0);q=abs(q);e=q.numerator.bit_length()-q.denominator.bit_length()
 if q<pow2(e):e-=1
 if e<-126:
  m=round_even(q*pow2(149));assert m<=1<<23
  return (sign<<31)|m
 if e>127:return (sign<<31)|0x7f800000
 m=round_even(q*pow2(23-e))
 if m==1<<24:m>>=1;e+=1
 if e>127:return (sign<<31)|0x7f800000
 assert 1<<23<=m<1<<24
 return (sign<<31)|((e+127)<<23)|(m-(1<<23))
def mul(a,b):return fbits(fval(a)*fval(b),(a>>31)^(b>>31))
def add(a,b):return fbits(fval(a)+fval(b),int(a==0x80000000 and b==0x80000000))
def nfloat(a):return np.array([a],dtype=np.uint32).view(np.float32)[0]
def nbits(a):return int(np.array([a],dtype=np.float32).view(np.uint32)[0])
def finite(a):return ((a>>23)&255)!=255
def norm_int_mul(a,b):
 sa,sb=a>>31,b>>31;ea,eb=(a>>23)&255,(b>>23)&255;ma,mb=(1<<23)+(a&MASK),(1<<23)+(b&MASK)
 assert 1<=ea<=254 and 1<=eb<=254 and 128<=ea+eb<=379
 p=ma*mb;bump=int(p>=1<<47);shift=23+bump;d=1<<shift;q,r=divmod(p,d);half=d//2
 rounded=q+int(r>half or (r==half and q%2==1));e=ea+eb-127+bump
 if rounded==1<<24:rounded>>=1;e+=1
 assert 1<=e<=254 and 1<<23<=rounded<1<<24
 return ((sa^sb)<<31)|(e<<23)|(rounded-(1<<23)),(q,r,half)
def same_sign_add(a,b):
 sa=a>>31;ea=(a>>23)&255;assert sa==b>>31 and ea==(b>>23)&255 and 1<=ea<=253
 ma=(1<<23)+(a&MASK);mb=(1<<23)+(b&MASK);q,r=divmod(ma+mb,2);q+=int(r==1 and q%2==1);assert q<1<<24
 return (sa<<31)|((ea+1)<<23)|(q-(1<<23))
# Parse actual source bytes: all three matrix kernels explicitly round mul
# and then add. No FMA substitution on this path.
ptx=pathlib.Path(__file__).with_name('pinned_db_kernels_v2.ptx').read_bytes();assert hashlib.sha256(ptx).hexdigest()=='491f5bf165b86fc026f16b411d1105de2f4134842ea1ba19a03cb5a5d78ef839'
text=ptx.decode();anchors={}
for k in ('db_gpu_fwd','db_gpu_dx','db_gpu_dw'):
 body=text.split('.visible .entry '+k+'(',1)[1].split('}',1)[0]
 assert body.count('mul.rn.f32 %f3,%f1,%f2; add.rn.f32 %f0,%f0,%f3;')==1 and 'fma.' not in body
 anchors[k]=hashlib.sha256(body.encode()).hexdigest()
# Exact Fraction reference vs host FP32 across broad finite bits, including
# subnormals, signed zeros, overflow, and cancellation.
edges=[0,0x80000000,1,0x80000001,0x007fffff,0x00800000,0x3f800000,0xbf800000,0x7f7fffff,0xff7fffff,0x3f000001,0x3f000000]
pairs=[(a,b) for a in edges for b in edges]
while len(pairs)<20000:
 a,b=rng.getrandbits(32),rng.getrandbits(32)
 if finite(a) and finite(b):pairs.append((a,b))
over=under=zero=0
with np.errstate(over='ignore',under='ignore',invalid='ignore'):
 for a,b in pairs:
  am=mul(a,b);aa=add(a,b)
  assert am==nbits(np.float32(nfloat(a)*nfloat(b))),(hex(a),hex(b),hex(am),hex(nbits(np.float32(nfloat(a)*nfloat(b)))))
  assert aa==nbits(np.float32(nfloat(a)+nfloat(b))),(hex(a),hex(b),hex(aa),hex(nbits(np.float32(nfloat(a)+nfloat(b)))))
  over+=not finite(am);under+=((am>>23)&255)==0 and (am&MASK)!=0;zero+=((am&0x7fffffff)==0)
# Scoped integer normal path and actual exact RNE checks.
scoped=ties=trunc=0
for i in range(12000):
 ea=rng.randrange(1,255);eb=rng.randrange(max(1,128-ea),min(254,379-ea)+1)
 a=(rng.randrange(2)<<31)|(ea<<23)|rng.randrange(1<<23);b=(rng.randrange(2)<<31)|(eb<<23)|rng.randrange(1<<23)
 got,(q,rr,half)=norm_int_mul(a,b);assert got==mul(a,b)
 scoped+=1;ties+=rr==half;trunc+=rr>half or (rr==half and q%2==1)
for ea,eb in ((1,127),(127,1),(127,127),(125,254),(254,125)):
 for ma in (0,1,1<<22,MASK-1,MASK):
  for mb in (0,1,1<<22,MASK-1,MASK):
   a=ea<<23|ma;b=eb<<23|mb;got,_=norm_int_mul(a,b);assert got==mul(a,b);scoped+=1
same=0
for i in range(6000):
 e=rng.randrange(1,254);sign=rng.randrange(2);a=(sign<<31)|(e<<23)|rng.randrange(1<<23);b=(sign<<31)|(e<<23)|rng.randrange(1<<23)
 assert same_sign_add(a,b)==add(a,b);same+=1
# Deliberate exact RNE ties distinguish ties-even from ties-away.
tie_mut=0
for q in (8388608,8388609,16777214,16777215):
 for half in (1,4194304,8388608):
  got=round_even(Q(q)+Q(1,2));assert got==q+(q%2)
  tie_mut+=got!=q+1
assert tie_mut>0 and trunc>0
# Actual PTX arithmetic order: sequential RN multiplication, then RN add,
# versus exact Fraction FMA mutant (round only once).
dot_rows=0;separate_ops=0;fma_mismatch=0;first_counterexample=None
for n in (1,2,8,32,128,256):
 for _ in range(20):
  acc=0;npacc=np.float32(0);fused=0
  for i in range(n):
   a=(rng.randrange(2)<<31)|(rng.randrange(115,140)<<23)|rng.randrange(1<<23)
   b=(rng.randrange(2)<<31)|(rng.randrange(115,140)<<23)|rng.randrange(1<<23)
   p=mul(a,b);prev=acc;acc=add(acc,p)
   npacc=np.float32(npacc+np.float32(nfloat(a)*nfloat(b)))
   assert acc==nbits(npacc)
   one_round=fbits(fval(prev)+fval(a)*fval(b))
   if one_round!=acc:
    fma_mismatch+=1
    if first_counterexample is None:first_counterexample={k:hex(v) for k,v in {'acc_before':prev,'a':a,'b':b,'rounded_product':p,'separate_result':acc,'fused_result':one_round}.items()}
   fused=fbits(fval(fused)+fval(a)*fval(b));separate_ops+=1
  dot_rows+=1
assert fma_mismatch>0
print(json.dumps({'ptx_source_sha256':hashlib.sha256(ptx).hexdigest(),'op_sequence_body_sha256':anchors,'exact_fraction_mul_add_pair_count':len(pairs),'normal_integer_multiply_cases':scoped,'normal_integer_same_sign_same_exp_add_cases':same,'mul_overflow_cases':over,'mul_subnormal_nonzero_cases':under,'mul_signed_or_positive_zero_cases':zero,'normal_truncation_mutant_counterexamples':trunc,'explicit_ties_away_mutant_counterexamples':tie_mut,'dot_rows':dot_rows,'separate_mul_add_steps':separate_ops,'one_round_fma_mutant_counterexamples':fma_mismatch,'first_fma_counterexample':first_counterexample},sort_keys=True,indent=2))
