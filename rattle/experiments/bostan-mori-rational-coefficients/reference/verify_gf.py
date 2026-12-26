import json, random, math
from fractions import Fraction as F
from coefficient import gf, coefficient, run
def gcd_ext(a,b):
 if not b:return a,1,0
 g,x,y=gcd_ext(b,a%b);return g,y,x-a//b*y
def lift(x,m):
 x=F(x);g,u,_=gcd_ext(x.denominator,m);assert g==1
 return x.numerator*u%m
def direct(c,init,n,m):
 if n<len(init):return init[n]
 a=init[:]
 for i in range(len(init),n+1):
  a.append(sum(c[j]*a[i-j-1] for j in range(len(c)))%m)
 return a[n]
def mult(a,b,m):
 return [[sum(row[k]*b[k][j] for k in range(len(a)))%m for j in range(len(a))] for row in a]
def huge(c,init,n,m):
 k=len(c)
 if n<k:return init[n]
 a=[c[:]]+[[int(j==i-1) for j in range(k)] for i in range(1,k)]
 x=[[int(i==j) for j in range(k)] for i in range(k)]
 t=n-k+1
 while t:
  if t&1:x=mult(x,a,m)
  a=mult(a,a,m);t//=2
 return sum(x[0][j]*init[k-j-1] for j in range(k))%m
rng=random.Random(790123); near=far=0
for i in range(500):
 m=rng.choice([2,4,9,16,27,100,65536,1000000007]);k=rng.randint(1,8)
 den=[j for j in range(1,17) if math.gcd(j,m)==1]
 make=lambda:F(rng.randrange(-20,21),rng.choice(den))
 c=[make() for _ in range(k)]; init=[make() for _ in range(k)]
 x,y=list(map(lambda z:lift(z,m),c)),list(map(lambda z:lift(z,m),init))
 p,q=gf(c,init,m)
 assert len(p)==k and len(q)==k+1 and q[0]==1
 assert all(type(v)==int and 0<=v<m for v in p+q)
 for n in (0,k-1,k,rng.randrange(k,80)):
  assert coefficient(p,q,n,m)==direct(x,y,n,m);near+=1
 if i<100:
  n=rng.randrange(10**9,10**12);assert coefficient(p,q,n,m)==huge(x,y,n,m);far+=1
bad=[([],[],None),([1],[1,2],None),([1,2],[1],7),([True],[1],7),([1],[False],None),([F(1,2)],[1],4),([1],[F(1,3)],9),([1],[1],0),([1],[1],1),([1],[1],True),([0.1],[1],None),([1],['1/2'],7)]
for args in bad:
 try:gf(*args)
 except ValueError:pass
 else:raise AssertionError(args)
p1,q1=gf([F(1,2)],[F(1,2)],7)
assert type(p1[0])==int and p1==[4] and q1==[1,3]
# Nonunit coefficients must be rejected before GF construction.
try:gf([F(1,2)],[1],4)
except ValueError:pass
else:raise AssertionError
result=dict(near_queries=near,huge_index_queries=far,invalid_rejected=len(bad),prior_regression=run(),correct_canonical_witness=str((p1,q1)),native_rattle=False)
print(json.dumps(result,sort_keys=True))
