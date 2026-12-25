"""New disjoint qualification, never import prior fixtures or solver outputs."""
from fractions import Fraction as F
import random,json,pathlib
r=random.Random(7261919)
rows=[]
for n in (40,50,60):
 for rep in range(3):
  x=[r.choice([F(-3),F(6),F(1,3),F(7,4),F(-1,2),F(0)]) for _ in range(n)]
  A=[];b=[];y=[]
  for j in range(n+rep+1):
   row=[0]*n
   for k in r.sample(range(n),r.randrange(2,8)):row[k]=r.choice([-5,-3,-2,1,3,5])
   act=r.randrange(3)!=0
   y.append(F(r.randrange(1,7),r.randrange(1,5)) if act else F(0))
   A.append(row);b.append(sum(z*v for z,v in zip(row,x))+(0 if act else r.randrange(1,5)))
  up=[F(r.randrange(1,5)) if v==6 else F(0) for v in x]
  lo=[F(r.randrange(1,5)) if v==-3 else F(0) for v in x]
  c=[sum(y[j]*A[j][i] for j in range(len(A)))+up[i]-lo[i] for i in range(n)]
  rows.append(dict(family=f'fresh_KKT_{n}_{rep}',kind='known_lp',c=c,A=A,b=b,bounds=[[-3,6]]*n,integer=[False]*n,known_x=x,known_dual=y+up+lo,known_objective=sum(a*v for a,v in zip(c,x))))
 for rep in range(1):
  row=[0]*n
  for j in r.sample(range(n),n//2):row[j]=r.choice([-4,-2,1,3])
  A=[row,[-z for z in row]];v=r.randrange(-8,8);b=[v,-v-1]
  for _ in range(n//2):
   row=[0]*n
   for j in r.sample(range(n),4):row[j]=r.randrange(1,5)
   A.append(row);b.append(30)
  rows.append(dict(family=f'fresh_infeasible_{n}_{rep}',kind='known_infeasible',c=[r.randrange(-6,7) for _ in range(n)],A=A,b=b,bounds=[[-3,6]]*n,integer=[False]*n,known_farkas=[1,1]+[0]*(len(A)-2+2*n)))
pathlib.Path('native_big_sparse/FRESH_FIXTURES.json').write_text(json.dumps(rows,default=str,indent=2))
