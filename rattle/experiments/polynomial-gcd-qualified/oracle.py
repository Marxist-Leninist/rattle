from fractions import Fraction as F
from random import Random
import json
def trim(p):
 p=list(map(F,p))
 while p and not p[-1]:p.pop()
 return p
def mul(a,b):
 if not a or not b:return []
 c=[F(0)]*(len(a)+len(b)-1)
 for i,x in enumerate(a):
  for j,y in enumerate(b):c[i+j]+=x*y
 return trim(c)
def divrem(a,b):
 a=trim(a);b=trim(b);assert b
 q=[F(0)]*max(0,len(a)-len(b)+1)
 while a and len(a)>=len(b):
  k=len(a)-len(b);c=a[-1]/b[-1];q[k]=c
  for j,y in enumerate(b):a[k+j]-=c*y
  a=trim(a)
 return trim(q),a
def gcd(a,b):
 while b:a,b=b,divrem(a,b)[1]
 if not a:return []
 return [x/a[-1] for x in a]
def evaluate(p,x):
 y=F(0)
 for c in reversed(p):y=y*x+c
 return y
rng=Random(238197);cases=holes=valid=mutants=0
for i in range(3000):
 # Independently built shared linear/quadratic factors and signed rational residuals.
 r=rng.randint(-8,8); f=[-r,1]
 if i%3==0:f=mul(f,[-rng.randint(-8,8),1])
 a=trim([F(rng.randint(-8,8),rng.randint(1,4)) for _ in range(rng.randint(1,6))])
 b=trim([F(rng.randint(-8,8),rng.randint(1,4)) for _ in range(rng.randint(1,6))])
 if not b:continue
 P=mul(f,a);Q=mul(f,b);G=gcd(P,Q);assert G
 A,ar=divrem(P,G);B,br=divrem(Q,G)
 assert not ar and not br and mul(A,G)==P and mul(B,G)==Q and gcd(A,B)==[F(1)]
 assert mul(P,B)==mul(A,Q)
 altered=A.copy() or [F(0)];altered[0]+=1
 assert mul(P,B)!=mul(altered,Q);mutants+=1
 for x in range(-9,10):
  den=evaluate(Q,x)
  if den==0:
   holes+=1
   continue
  assert evaluate(B,x)!=0 and evaluate(P,x)/den==evaluate(A,x)/evaluate(B,x);valid+=1
 cases+=1
print(json.dumps(dict(gcd_cases=cases,rejected_altered_cross_products=mutants,exact_values=valid,original_domain_holes=holes),sort_keys=True))
