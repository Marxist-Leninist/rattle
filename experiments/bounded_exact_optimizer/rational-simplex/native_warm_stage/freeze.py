from fractions import Fraction as F
import random,json,pathlib
r=random.Random(125320);rows=[]
for n in (40,60,90):
 for rep in range(4):
  x=[r.choice([F(-4),F(7),F(2,5),F(-3,7),F(0),F(3,2)]) for _ in range(n)]
  A=[];b=[];y=[]
  for j in range(n+rep+3):
   a=[0]*n
   for k in r.sample(range(n),r.randrange(2,min(9,n))):a[k]=r.choice([-7,-3,-2,1,4,6])
   active=r.randrange(4)!=0
   y.append(F(r.randrange(1,8),r.randrange(1,6)) if active else F(0))
   A.append(a);b.append(sum(v*z for v,z in zip(a,x))+(0 if active else (F(1,10**7) if rep==3 else r.randrange(1,5))))
  up=[F(r.randrange(1,5)) if z==7 else F(0) for z in x];lo=[F(r.randrange(1,5)) if z==-4 else F(0) for z in x]
  c=[sum(y[i]*A[i][j] for i in range(len(A)))+up[j]-lo[j] for j in range(n)]
  rows.append(dict(family=f'native_warm_KKT_{n}_{rep}',kind='known_lp',c=c,A=A,b=b,bounds=[[-4,7]]*n,integer=[False]*n,known_x=x,known_dual=y+up+lo,known_objective=sum(v*z for v,z in zip(c,x))))
 # Contradictory LP: hint-only must abstain, never label infeasible as certified.
 a=[0]*n
 for k in r.sample(range(n),n//3):a[k]=r.choice([-3,-1,1,3])
 v=r.randrange(-5,6)
 rows.append(dict(family=f'native_warm_infeasible_{n}',kind='known_infeasible',c=[r.randrange(-3,4) for _ in range(n)],A=[a,[-z for z in a]],b=[v,-v-1],bounds=[[-4,7]]*n,integer=[False]*n,known_farkas=[1,1]+[0]*(2*n)))
pathlib.Path('native_warm_stage/FRESH.json').write_text(json.dumps(rows,default=str,indent=2))
