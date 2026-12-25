from collections import defaultdict
from itertools import product
from fractions import Fraction
from pathlib import Path
import hashlib,json,random,math
from functools import reduce
import sympy as S
# Bespoke exact sparse polynomial normalizer, integer coefficients and arbitrary
# exponent vectors. Independent SymPy expanded polynomial verification.
names=('F','G','s','t','u','v','a','b','z','c','r','m','n','i','d','ap','an','bp','bn','sp','sn','up','un')
N=len(names);zero=(0,)*N
class Ring:
 def __init__(self,d):self.d={k:v for k,v in d.items() if v}
 def __add__(self,o):
  o=cast(o);r=defaultdict(int,self.d)
  for k,v in o.d.items():r[k]+=v
  return Ring(r)
 __radd__=__add__
 def __neg__(self):return Ring({k:-v for k,v in self.d.items()})
 def __sub__(self,o):return self+-cast(o)
 def __rsub__(self,o):return cast(o)+-self
 def __mul__(self,o):
  o=cast(o);r=defaultdict(int)
  for k,c in self.d.items():
   for q,b in o.d.items():r[tuple(x+y for x,y in zip(k,q))]+=c*b
  return Ring(r)
 __rmul__=__mul__
def cast(x):return x if isinstance(x,Ring) else Ring({zero:x})
syms=S.symbols(' '.join(names));variables=[Ring({tuple(int(k==j) for k in range(N)):1}) for j in range(N)]
def sy(x):
 return sum(v*math.prod(s**p for s,p in zip(syms,k)) for k,v in x.d.items())
def check(label,L,R):
 delta=L-R
 assert not delta.d and S.Poly(S.expand(sy(L)-sy(R)),*syms).is_zero,label
 return {'identity':label,'lhs_monomials':len(L.d),'rhs_monomials':len(R.d),'normalized_monomials':len(delta.d)}
F,G,s,t,u,v,a,b,z,c,r,m,n,i,d,ap,an,bp,bn,sp,sn,up,un=variables
A=s*F+t*G;B=u*F+v*G
R=b*A-a*z*B;S1=b*s-a*z*u;T1=b*t-a*z*v
claims=[
 ('bezout_recurrence',R,S1*F+T1*G),
 ('reverse_ideal_inclusion',R+a*z*B,b*A),
 ('determinant_of_scaled_euclid_transform',0*(-a*z)-1*b,-b),
 ('coefficient_shift_degree_at_aligned_lead',m-(m-n),n),
 ('leading_cancellation',b*a-a*b,cast(0)),
 ('coefficient_signed_pair_substitution',(b*ap+a*bn)+(b*sn+a*up)-(b*an+a*bp)-(b*sp+a*un),b*(ap+sn-an-sp)-a*(bp+un-bn-up)),
 ('normalization_reverse_ideal',c*r+a*z*B,(c*r)+a*z*B)]
# Last normalized identity is only an explicit substitution premise, not independent proof.
claims=claims[:-1]
# For normalized remainder R'=R/c, cross-multiplied witness:
# c*S'=S1, c*T'=T1; equivalence checked using exact symbolic division under c!=0.
results=[check(label,cast(L),cast(R)) for label,L,R in claims]
# Field inverse and normalized witness checked symbolically as rational expressions:
f,g,ss,tt,uu,vv,aa,bb,zz,cc=syms[:10]
AS=ss*f+tt*g;BS=uu*f+vv*g;RS=(bb*AS-aa*zz*BS)/cc
rational=[
 ('normalized_bezout',RS,((bb*ss-aa*zz*uu)/cc)*f+((bb*tt-aa*zz*vv)/cc)*g),
 ('normalized_inverse',(cc*RS+aa*zz*BS)/bb,AS)]
for label,lhs,rhs in rational:
 numerator,den=S.fraction(S.cancel(lhs-rhs));assert numerator==0;results.append({'identity':label,'numerator':'0','assumptions':'b,c nonzero'})
# Nonzero mutants must retain actual symbolic terms and exhibit concrete witness.
bad=[('wrong_bezout_sign',R-(b*s+a*z*u)*F-T1*G),('wrong_alignment',m-(m-n+1)-n),('wrong_leading_cancel',b*a-a*b+1),('wrong_inverse',R-a*z*B-b*A)]
mut=[]
for label,delta in bad:
 assert delta.d and not S.Poly(sy(delta),*syms).is_zero
 witness=next((k for k in range(1,8) if sy(delta).subs(dict.fromkeys(syms,k))!=0),None)
 assert witness is not None
 mut.append({'mutant':label,'nonzero_terms':len(delta.d),'witness_all_variables':witness,'witness_value':str(sy(delta).subs(dict.fromkeys(syms,witness)))})
# Exact polynomial/vector recurrence uses actual arbitrary precision, no bound
# in the algorithm. Finite diagnostic fixtures are secondary, not the proof.
Q=Fraction
def tr(x):
 a=list(x)
 while a and not a[-1]:a.pop()
 return tuple(a)
def plus(x,y):return tr((x[j] if j<len(x) else 0)+(y[j] if j<len(y) else 0) for j in range(max(len(x),len(y))))
def scale(x,c):return tr(v*c for v in x)
def mul(x,y):
 if not x or not y:return ()
 z=[0]*(len(x)+len(y)-1)
 for j,a in enumerate(x):
  for k,b in enumerate(y):z[j+k]+=a*b
 return tr(z)
def shift(x,d):return (0,)*d+x if x else ()
def witness(p,s,t,F,G):return p==plus(mul(s,F),mul(t,G))
def prim(x):
 if not x:return (),1
 g=reduce(math.gcd,map(abs,x));g=g if x[-1]>0 else -g
 return tuple(v//g for v in x),g
def norm(p,s,t):
 r,c=prim(p);return r,scale(s,Q(1,c)),scale(t,Q(1,c))
def verify_divides(a,b):
 a=tr(map(Q,a));b=tr(map(Q,b))
 if not b:return not a
 while a and len(a)>=len(b):a=plus(a,scale(shift(b,len(a)-len(b)),-a[-1]/b[-1]))
 return not a
def gcd_cert(F,G):
 A,s,t=norm(F,(Q(1),),());B,u,v=norm(G,(),(Q(1),));steps=0
 assert witness(A,s,t,F,G) and witness(B,u,v,F,G)
 while B:
  if len(A)<len(B):A,B,s,u,t,v=B,A,u,s,v,t
  if not B:break
  oldrank=len(A)
  while len(A)>=len(B):
   a,b=A[-1],B[-1];d=len(A)-len(B)
   Rp=plus(scale(A,b),scale(shift(B,d),-a))
   S1=plus(scale(s,b),scale(shift(u,d),-a));T1=plus(scale(t,b),scale(shift(v,d),-a))
   assert len(Rp)<len(A) and witness(Rp,S1,T1,F,G)
   assert plus(Rp,scale(shift(B,d),a))==scale(A,b)
   assert not witness(plus(Rp,(1,)),S1,T1,F,G)
   A,s,t=norm(Rp,S1,T1);steps+=1
   assert witness(A,s,t,F,G)
  assert len(A)<len(B)<=oldrank
  A,B,s,u,t,v=B,A,u,s,v,t
 if not A:return (),(),(),steps
 g=scale(A,Q(1,A[-1]));s=scale(s,Q(1,A[-1]));t=scale(t,Q(1,A[-1]))
 assert witness(g,s,t,F,G) and verify_divides(F,g) and verify_divides(G,g)
 return g,s,t,steps
rng=random.Random(614251);ncase=steps=0;max_degree=0
fixtures=[((),()),((1,),()),((),(2,)),((1,0,1),(1,0,1)),((0,0,3),(0,6))]
for j in range(100):
 def randpoly(n):return tr(rng.randrange(-3,4) for _ in range(n+1))
 a,b=randpoly(rng.randrange(3,17)),randpoly(rng.randrange(3,17))
 if j%3==0:
  c=randpoly(rng.randrange(1,5));a,b=mul(a,c),mul(b,c)
 fixtures.append((a,b))
for a,b in fixtures:
 g,s,t,k=gcd_cert(a,b);ncase+=1;steps+=k;max_degree=max(max_degree,len(a)-1,len(b)-1)
print(json.dumps({'symbolic_identities':results,'symbolic_mutants':mut,'finite_driver_diagnostic':{'cases':ncase,'steps_and_bad_witness_rejections':steps,'max_degree':max_degree},'scope':'exact symbolic ring identities universal in indeterminates, mathematical induction separate; not a formal machine-wide GCD driver theorem'},indent=2))
