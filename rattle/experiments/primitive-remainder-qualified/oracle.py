from fractions import Fraction as F
from math import gcd
from functools import reduce
import random,json
def trim(a):
 a=list(a)
 while a and not a[-1]:a.pop()
 return tuple(a)
def plus(a,b):return trim((a[i] if i<len(a) else 0)+(b[i] if i<len(b) else 0) for i in range(max(len(a),len(b))))
def sc(a,s):return trim(x*s for x in a)
def mul(a,b):
 if not a or not b:return ()
 p=[0]*(len(a)+len(b)-1)
 for i,x in enumerate(a):
  for j,y in enumerate(b):p[i+j]+=x*y
 return trim(p)
def primitive(a):
 a=trim(a)
 if not a:return (),1
 g=reduce(gcd,map(abs,a));g=g if a[-1]>0 else -g
 ans=tuple(x//g for x in a)
 assert sc(ans,g)==a and ans[-1]>0 and reduce(gcd,map(abs,ans))==1
 return ans,g
def val(a,x):
 v=0
 for c in reversed(a):v=v*x+c
 return v
def divrem(a,b):
 a=trim(map(F,a));b=trim(map(F,b));assert b
 qq=[F(0)]*max(0,len(a)-len(b)+1)
 while len(a)>=len(b):
  k=len(a)-len(b);t=a[-1]/b[-1];qq[k]=t
  a=plus(a,sc((0,)*k+b,-t))
 return trim(qq),a
def xgcd(a,b):
 r0,r1=trim(map(F,a)),trim(map(F,b));s0,s1=(F(1),),();t0,t1=(),(F(1),)
 while r1:
  q,r=divrem(r0,r1);r0,r1=r1,r
  s0,s1=s1,plus(s0,sc(mul(q,s1),-1));t0,t1=t1,plus(t0,sc(mul(q,t1),-1))
 if not r0:return (),(),()
 z=1/r0[-1];return sc(r0,z),sc(s0,z),sc(t0,z)
def verify_step(a,b,r):
 k=len(a)-len(b); assert k>=0
 expected=plus(sc(a,b[-1]),sc((0,)*k+b,-a[-1]))
 return r==expected and len(r)<len(a)
def pgcd(a,b):
 a,_=primitive(a);b,_=primitive(b);steps=0;checks=0;mutants=0
 while b:
  if len(a)<len(b):a,b=b,a
  if not b:break
  while len(a)>=len(b):
   k=len(a)-len(b);r=plus(sc(a,b[-1]),sc((0,)*k+b,-a[-1]))
   assert verify_step(a,b,r);steps+=1
   for x in [-5,-2,-1,0,1,2,5]:
    assert val(r,x)==b[-1]*val(a,x)-a[-1]*x**k*val(b,x);checks+=1
   bad=plus(r,(1,));assert not verify_step(a,b,bad);mutants+=1
   # Check native bounded encoding on every in-range coefficient independently.
   if 1<=a[-1]<=32 and 1<=b[-1]<=32:
    for j in range(len(a)):
     p=a[j] if j<len(a) else 0;q=b[j-k] if 0<=j-k<len(b) else 0
     if -64<=p<=64 and -64<=q<=64:
      z=b[-1]*(p+64)+64*a[-1]+4096-a[-1]*(q+64)-64*b[-1]
      assert 0<=z<=8192 and z-4096==(r[j] if j<len(r) else 0)
   a,_=primitive(r)
  a,b=b,a
 return sc(a,F(1,a[-1])) if a else (),steps,checks,mutants
rng=random.Random(20261225);counts=[0,0,0,0];maxdeg=0;bezout=0;alter=0
def poly(n):return trim(rng.randrange(-12,13) for _ in range(n+1))
for i in range(1800):
 a,b=poly(rng.randrange(9)),poly(rng.randrange(9))
 if i%4==0:
  g=poly(rng.randrange(1,4));a,b=mul(a,g),mul(b,g)
 p,s,c,m=pgcd(a,b);q,u,v=xgcd(a,b)
 assert p==q
 assert plus(mul(u,a),mul(v,b))==q;bezout+=1
 if q:
  assert divrem(a,q)[1]==divrem(b,q)[1]==()
  bad=plus(q,(1,));assert plus(mul(u,a),mul(v,b))!=bad;alter+=1
 counts[0]+=1;counts[1]+=s;counts[2]+=c;counts[3]+=m;maxdeg=max(maxdeg,len(a)-1,len(b)-1)
print(json.dumps(dict(cases=counts[0],pseudo_steps=counts[1],point_identities=counts[2],mutant_steps_rejected=counts[3],bezout_certificates=bezout,altered_bezout_rejected=alter,max_degree=maxdeg,full_driver_formally_proved=False)))
