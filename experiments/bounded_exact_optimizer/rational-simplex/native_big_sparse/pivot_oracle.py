"""Independent algebraic reference: arbitrary Fraction matrix operations.
No native executable or benchmark fixture labels read.
"""
from fractions import Fraction as F
from random import Random
from copy import deepcopy
def dense(a,b,t,active,i,j):
 d=a[i][j];assert d
 a[i]=[z/d for z in a[i]];b[i]/=d;t[i]=[z/d for z in t[i]]
 for r in range(len(a)):
  if not active[r] or r==i:continue
  f=a[r][j]
  a[r]=[x-f*y for x,y in zip(a[r],a[i])];b[r]-=f*b[i]
  t[r]=[x-f*y for x,y in zip(t[r],t[i])]
def sparse(a,b,active,i,j,mut=0):
 d=a[i][j];assert d;nz=[]
 for k,z in enumerate(a[i]):
  if k==j:a[i][k]=F(1)
  elif z:a[i][k]=z/d;nz.append(k)
 b[i]/=d
 for r in range(len(a)):
  if not active[r] or r==i:continue
  f=a[r][j]
  if not f:continue
  for k in nz[1:] if mut==1 else nz:a[r][k]-=f*a[i][k]
  if mut!=2:a[r][j]=F(0)
  b[r]-=f*b[i]
def main():
 rng=Random(125313);cases=0;pivots=0;mut_rejected=[0]*3
 for case in range(1600):
  n=rng.randrange(2,13);k=rng.randrange(2,14)
  s=[rng.choice((-1,1)) for _ in range(n)]
  a=[[F(rng.randrange(-9,10),rng.randrange(1,8)) if rng.randrange(3) else F(0) for _ in range(k)]+[F(s[i] if i==j else 0) for j in range(n)] for i in range(n)]
  b=[F(rng.randrange(-8,9),rng.randrange(1,7)) for _ in range(n)]
  ta=deepcopy(a);tb=b[:];t=[[F(i==j) for j in range(n)] for i in range(n)];active=[True]*n
  for step in range(12):
   legal=[(i,j) for i in range(n) if active[i] for j in range(k+n) if a[i][j]]
   if not legal:break
   i,j=rng.choice(legal)
   for mut in (1,2):
    aa=deepcopy(a);bb=b[:];sparse(aa,bb,active,i,j,mut)
    da=deepcopy(ta);db=tb[:];dt=deepcopy(t);dense(da,db,dt,active,i,j)
    if aa!=da or bb!=db:mut_rejected[mut-1]+=1
   sparse(a,b,active,i,j);dense(ta,tb,t,active,i,j)
   assert a==ta and b==tb
   assert all(a[r][k+j]==t[r][j]*s[j] for r in range(n) for j in range(n))
   c=[F(rng.randrange(-9,10),rng.randrange(1,5)) if active[r] else F(0) for r in range(n)]
   y=[sum(c[r]*a[r][k+j] for r in range(n)) for j in range(n)]
   ref=[s[j]*sum(c[r]*t[r][j] for r in range(n)) for j in range(n)]
   assert y==ref
   if [s[j]*z for j,z in enumerate(y)]!=ref:mut_rejected[2]+=1
   pivots+=1
   if rng.randrange(7)==0 and sum(active)>1:active[i]=False
  cases+=1
 assert all(mut_rejected)
 print(dict(cases=cases,pivots=pivots,mut_rejected=mut_rejected))
if __name__=='__main__':main()
