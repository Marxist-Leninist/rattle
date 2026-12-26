"""Coefficient extraction in O(log n) polynomial multiplications.
Exact rationals or modular integer ring (Q(0) invertible).
"""
from fractions import Fraction as F
import random,json,math
def mul(a,b,mod=None):
 c=[0]*(len(a)+len(b)-1)
 for i,x in enumerate(a):
  for j,y in enumerate(b):
   c[i+j]+=x*y
   if mod:c[i+j]%=mod
 return c
def exact_input(x):
 if type(x) not in (int,F):raise ValueError('exact rational input required')
 return F(x)
def mod_rational(x,m):
 x=exact_input(x)
 if math.gcd(x.denominator,m)!=1:raise ValueError('denominator nonunit')
 return (x.numerator*pow(x.denominator,-1,m))%m
def coefficient(p,q,n,mod=None,mut=None):
 if type(n)!=int or n<0 or not q or q[0]==0 or not p:raise ValueError('domain')
 if mod is not None:
  if type(mod)!=int or mod<2:raise ValueError('modulus')
  p=[mod_rational(v,mod) for v in p];q=[mod_rational(v,mod) for v in q]
  if __import__('math').gcd(q[0],mod)!=1:raise ValueError('constant not a unit')
 else:p=list(map(exact_input,p));q=list(map(exact_input,q))
 while n:
  qneg=[x*(-1 if j%2 else 1) for j,x in enumerate(q)] if mut!='sign' else q[:]
  u=mul(p,qneg,mod);v=mul(q,qneg,mod)
  parity=n%2 if mut!='parity' else 1-n%2
  p=u[parity::2] or [0];q=v[::2]
  if mut!='sign':assert not any(v[1::2])
  n//=2
 if mod:return p[0]*pow(q[0],-1,mod)%mod
 return p[0]/q[0]
def gf(c,init,mod=None):
 if not c or len(c)!=len(init):raise ValueError('recurrence order and initial length')
 if mod is not None:
  if type(mod)!=int or mod<2:raise ValueError('modulus')
  c=[mod_rational(v,mod) for v in c];init=[mod_rational(v,mod) for v in init]
  q=[1]+[(-x)%mod for x in c]
 else:
  c=list(map(exact_input,c));init=list(map(exact_input,init))
  q=[F(1)]+[-x for x in c]
 p=mul(init,q,mod)[:len(c)]
 return p,q
def linear(c,init,n):
 seq=list(init)
 while len(seq)<=n:seq.append(sum(x*seq[-j-1] for j,x in enumerate(c)))
 return seq[n]
# Independent modular companion-matrix exponent, no generating functions.
def matrix_mul(a,b,m):
 return [[sum(x*y for x,y in zip(row,col))%m for col in zip(*b)] for row in a]
def matrix(c,init,n,m):
 k=len(c)
 if n<k:return init[n]%m
 a=[list(c)]+[[int(j==i-1) for j in range(k)] for i in range(1,k)]
 b=[[int(i==j) for j in range(k)] for i in range(k)]; e=n-k+1
 while e:
  if e&1:b=matrix_mul(b,a,m)
  a=matrix_mul(a,a,m);e//=2
 return sum(x*y for x,y in zip(b[0],reversed(init)))%m
def run():
 rng=random.Random(321601); exact=modular=bad_par=bad_sign=0
 for i in range(160):
  k=rng.randrange(1,9);c=[F(rng.randrange(-3,4),rng.randrange(1,5)) for _ in range(k)]
  init=[F(rng.randrange(-5,6),rng.randrange(1,5)) for _ in range(k)]
  p,q=gf(c,init)
  for n in (0,k-1,k,k+1,rng.randrange(k,80)):
   a=linear(c,init,n);assert coefficient(p,q,n)==a;exact+=1
   if n:bad_par+=coefficient(p,q,n,mut='parity')!=a;bad_sign+=coefficient(p,q,n,mut='sign')!=a
 for i in range(80):
  m=1000000007 if i%2 else 65536;k=rng.randrange(1,8);c=[rng.randrange(-5,6) for _ in range(k)];init=[rng.randrange(-20,21) for _ in range(k)]
  p,q=gf(c,init,m);n=rng.randrange(10**9,10**12)
  assert coefficient(p,q,n,m)==matrix(c,init,n,m);modular+=1
 for p,q,n,m in [([1],[0,1],2,None),([1],[2,1],3,4),([1],[1,1],-1,None)]:
  try:coefficient(p,q,n,m);raise AssertionError('bad admitted')
  except ValueError:pass
 assert bad_par>0 and bad_sign>0
 return dict(exact_rational_queries=exact,huge_index_modular_queries=modular,parity_mutations_detected=bad_par,sign_mutations_detected=bad_sign,invalid_domain_controls=3,scope='exact Python arithmetic, independent direct recurrence and companion matrix; no checked Rattle verdict')
if __name__=='__main__':print(json.dumps(run(),sort_keys=True))

