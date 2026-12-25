"""Independent exact oracle uses verified known vertices as row-id hints.
Not a realistic numerical hint performance benchmark; exact arithmetic gate.
"""
import sys,pathlib,random,struct
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent.parent))
from fractions import Fraction as F
import simplex as S,check as C
from backend import WarmNative
r=random.Random(125319)
def one(m,ids,be):
 B=S.Budget(1500,100000000,512,250000)
 q=be(m,m['bounds'],B,ids);assert C.lp(m,q);return q
be=WarmNative();good=wrong=mut=0
for n in (2,3,5,8,12,20):
 for rep in range(16):
  # Random sparse nonsingular triangular active basis, planted interior vertex.
  x=[F(r.randrange(-9,10),r.randrange(1,8)) for _ in range(n)]
  A=[];b=[];y=[]
  for i in range(n):
   row=[0]*n;row[i]=r.choice([-4,-2,1,3])
   for j in range(i):
    if r.randrange(3)==0:row[j]=r.choice([-3,-1,2,4])
   A.append(row);b.append(sum(a*z for a,z in zip(row,x)));y.append(F(r.randrange(1,5),r.randrange(1,4)))
  for j in range(n//2):
   row=[0]*n
   for i in r.sample(range(n),min(n,3)):row[i]=r.choice([-3,1,4])
   A.append(row);b.append(sum(a*z for a,z in zip(row,x))+1);y.append(F(0))
  c=[sum(y[i]*A[i][j] for i in range(len(A))) for j in range(n)]
  m=S.model(c,A,b,[[-20,20]]*n,[False]*n)
  truth=S.val(m,x);assert C.lp(m,dict(status='optimal',x=x,objective=truth,certificate={'dual':y+[F(0)]*(2*n)}))
  ids=list(range(n));r.shuffle(ids);q=one(m,ids,be);assert q['status']=='optimal' and q['objective']==truth;good+=1
  # Missing one required rank row: must abstain, never label optimal.
  q=one(m,ids[:-1],be);assert q['status']=='unknown';wrong+=1
  # Basis of upper bound rows cannot verify primal/dual exact optimum. 
  q=one(m,list(range(len(A),len(A)+n)),be);assert q['status']=='unknown';wrong+=1
be.close();print(dict(exact_planted_vertex_cases=good,missing_or_wrong_candidate_abstentions=wrong,raw_native_calls=len(be.calls)))
