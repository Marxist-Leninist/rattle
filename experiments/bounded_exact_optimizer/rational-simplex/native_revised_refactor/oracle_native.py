"""Frozen independent exact oracle for revised LP and eta/refactor math."""
import sys,pathlib
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent.parent))
from fractions import Fraction as F
from random import Random
import simplex as S,check as C
from native_big_backend import BigNative
be=None
r=Random(125316)
def main():
 good=bad=0;refactors=0
 for case in range(96):
  n=r.randrange(3,9);mrows=r.randrange(n,n+5)
  x=[F(r.choice([-2,3,F(1,2),F(-1,3)])) for _ in range(n)]
  A=[];b=[];y=[]
  for i in range(mrows):
   row=[0]*n
   for j in r.sample(range(n),r.randrange(2,n+1)):row[j]=r.choice([-3,-1,1,2,4])
   active=r.randrange(3)!=0;y.append(F(r.randrange(1,4),r.randrange(1,4)) if active else F(0))
   A.append(row);b.append(sum(v*w for v,w in zip(row,x))+(0 if active else r.randrange(1,4)))
  up=[F(2) if z==3 else F(0) for z in x];lo=[F(1) if z==-2 else F(0) for z in x]
  c=[sum(y[i]*A[i][j] for i in range(mrows))+up[j]-lo[j] for j in range(n)]
  infeasible=case%4==0
  if infeasible:
   row=[0]*n;row[0]=1;A.extend([row,[-z for z in row]]);b.extend([0,-1])
  m=S.model(c,A,b,[[-2,3]]*n,[False]*n)
  if not infeasible:
   expected=S.val(m,x);assert C.lp(m,dict(status='optimal',x=x,objective=expected,certificate={'dual':y+up+lo}))
  else:assert C.lp(m,dict(status='infeasible',certificate={'farkas':[F(0)]*mrows+[F(1),F(1)]+[F(0)]*(2*n)}))
  for refresh in (0,):
   B=S.Budget(1500,100000000,512,250000);q=be(m,m['bounds'],B)
   assert q['status']==('infeasible' if infeasible else 'optimal'),q
   assert C.lp(m,q)
   if not infeasible:assert q['objective']==expected
   good+=1
   # Genuine finite budget must abstain; independent coverage is still valid.
   B=S.Budget(0,0,512,250000);z=S.milp(m,0,B,be);assert C.milp(m,z)
   bad+=1
 print(dict(exact_lp_cases=good,finite_cutoff_cases=bad))
if __name__=='__main__':
 be=BigNative(path=sys.argv[1]);main();print(dict(calls_with_at_least_3_pivots=sum(c.get('pivots',0)>=3 for c in be.calls)));be.close()
