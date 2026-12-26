import math,random,json
from fractions import Fraction as F
from forcing import build,get
from coefficient import coefficient
def poly(a,n):return sum(v*n**j for j,v in enumerate(a))
def ref(c,init,f,n,m=None):
 s=list(init)
 while len(s)<=n:
  x=sum(c[j]*s[-j-1] for j in range(len(c)))+poly(f,len(s))
  s.append(x%m if m else x)
 return s[n]
def matmul(a,b,m):return [[sum(x*y for x,y in zip(row,col))%m for col in zip(*b)] for row in a]
def huge(c,init,f,n,m):
 k=len(c);d=len(f)-1
 if n<k:return init[n]%m
 values=[poly(f,k+j)%m for j in range(d+1)];delta=[]
 while values:
  delta.append(values[0]);values=[(b-a)%m for a,b in zip(values,values[1:])]
 N=k+d+1
 a=[[0]*N for _ in range(N)];a[0][:k]=c;a[0][k]=1
 for j in range(1,k):a[j][j-1]=1
 for j in range(d+1):
  a[k+j][k+j]=1
  if j<d:a[k+j][k+j+1]=1
 b=[[int(i==j) for j in range(N)] for i in range(N)];e=n-k+1
 while e:
  if e&1:b=matmul(b,a,m)
  a=matmul(a,a,m);e//=2
 return sum(x*y for x,y in zip(b[0],list(reversed(init))+delta))%m
r=random.Random(93817); exact=modular=far=wrong=0
for i in range(250):
 k=r.randint(1,5);d=r.randint(0,4)
 v=lambda:F(r.randint(-4,4),r.randint(1,6))
 c=[v() for _ in range(k)];init=[v() for _ in range(k)];f=[v() for _ in range(d+1)]
 p,q=build(c,init,f)
 for n in (0,k-1,k,k+1,r.randrange(k,50)):
  assert coefficient(p,q,n)==ref(c,init,f,n);exact+=1
  if n>=k:wrong+=get(c,init,[0],n)!=ref(c,init,f,n)
for i in range(150):
 m=r.choice([4,9,16,27,100,65536,1000000007]);k=r.randint(1,5);d=r.randint(0,4)
 den=[j for j in range(1,10) if math.gcd(j,m)==1]
 v=lambda:F(r.randint(-4,4),r.choice(den))
 c=[v() for _ in range(k)];init=[v() for _ in range(k)];f=[v() for _ in range(d+1)]
 lift=lambda a:[(x.numerator*pow(x.denominator,-1,m))%m for x in a]
 a,b,z=map(lift,(c,init,f))
 for n in (k-1,k,r.randrange(k,80)):
  assert get(c,init,f,n,m)==ref(a,b,z,n,m);modular+=1
 if i<80:
  n=r.randrange(10**9,10**12)
  assert get(c,init,f,n,m)==huge(a,b,z,n,m);far+=1
bad=[([1],[1],[],4),([1],[1],[F(1,2)],4),([1],[1],[True],None),([1],[1],[1],1)]
for x in bad:
 try:build(*x)
 except ValueError:pass
 else:raise AssertionError(x)
# Resonant finite sum: a_n=a_(n-1)+n, a_0=0.
assert get([1],[0],[0,1],23)==276
print(json.dumps(dict(exact=exact,modular=modular,huge_modular=far,omitting_forcing_detected=wrong,invalid_rejected=len(bad),resonant_sum=True,native_rattle=False),sort_keys=True))
