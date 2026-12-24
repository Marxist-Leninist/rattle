import json,random
from fractions import Fraction as F
R=random.Random(1359); z=rank1=nonexact=0;checks=mutchecks=0;worst=F(0)
for i in range(600):
 m,n=R.randrange(1,9),R.randrange(1,9)
 if i%3==0:
  a=[R.randrange(9) for _ in range(m)];b=[R.randrange(9) for _ in range(n)]
  V=[[x*y for y in b] for x in a]
 elif i%3==1:V=[[R.randrange(10) for _ in range(n)] for _ in range(m)]
 else:V=[[int(j==k)*R.randrange(1,10) for k in range(n)] for j in range(m)]
 r=[sum(x) for x in V];c=[sum(x) for x in zip(*V)];s=sum(r)
 if s==0:z+=1;continue
 direct=sum((F(V[j][k])-F(r[j]*c[k],s))**2 for j in range(m) for k in range(n))
 v2=sum(v*v for row in V for v in row)
 cross=sum(V[j][k]*r[j]*c[k] for j in range(m) for k in range(n))
 num=s*s*v2-2*s*cross+sum(t*t for t in r)*sum(t*t for t in c)
 assert num>=0 and direct==F(num,s*s)
 rank1+=num==0;nonexact+=num!=0;worst=max(worst,F(num,s*s*v2))
 for j in range(m):
  for k in range(n):
   x=s*V[j][k];y=r[j]*c[k];g=abs(x-y)
   assert F(g,s)==abs(F(V[j][k])-F(y,s))
   assert (g*7<=3*s)==(F(g,s)<=F(3,7));checks+=1
   mutchecks+=x<y
print(json.dumps(dict(matrices=600,zero=z,exact_rank_one=rank1,nonexact=nonexact,cell_checks=checks,negative_side_mutant_detected=mutchecks,max_squared_relative_error=str(worst),scope='exact factor reconstruction residual, not proof of optimizer convergence or physical memory; Rattle bounded per-cell contract staged')))
