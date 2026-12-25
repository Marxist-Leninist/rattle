"""Independent exact certificate verification for the sparse native general solver.
No LP search, no optimizer dependency; exact Fraction arithmetic and coverage.
"""
from fractions import Fraction as F
import struct
class Rejected(ValueError):pass
def need(ok,msg):
 if not ok:raise Rejected(msg)
class Read:
 def __init__(self,b):self.b=b;self.i=0
 def get(self,fmt):
  k=struct.calcsize(fmt);need(self.i+k<=len(self.b),'truncated certificate');z=struct.unpack_from(fmt,self.b,self.i);self.i+=k;return z[0] if len(z)==1 else z
 def tail(self,n):need(0<=n<=len(self.b)-self.i,'length');b=self.b[self.i:self.i+n];self.i+=n;return b
def matrix(m,box):
 n=len(m['c']);A=[r[:] for r in m['A']];b=m['b'][:]
 for j,(lo,hi) in enumerate(box):
  r=[0]*n;r[j]=1;A.extend((r,[-v for v in r]));b.extend((hi,-lo))
 return A,b
def obj(m,x):return sum(a*b for a,b in zip(m['c'],x))
def primal(m,x):
 need(len(x)==len(m['c']),'dimension')
 for i,(lo,hi) in enumerate(m['bounds']):need(lo<=x[i]<=hi and (not m['integer'][i] or x[i].denominator==1),'primal bound/integrality')
 for r,b in zip(m['A'],m['b']):need(sum(a*z for a,z in zip(r,x))<=b,'primal row')
 return obj(m,x)
def checked(m,data,budget):
 r=Read(data);need(r.get('<B')==0,'not a result');status,n,has=r.get('<BBB');need(status<=3 and n==len(m['c']) and has<=1,'header')
 expanded,bases,nodes=r.get('<QQQ');need(expanded<=budget<=20000 and bases<=2000000 and 1<=nodes<=2*budget+1,'limits')
 val,den,ub,ud=r.get('<qqqq');nums=[r.get('<q') for i in range(n)]
 if has:
  need(0<den<=125829120,'primal denominator');x=[F(z,den) for z in nums];L=F(val,den);need(primal(m,x)==L,'primal objective')
 else:
  need(den==0 and val==0 and all(z==0 for z in nums),'missing incumbent header');x=None;L=None
 ln=r.get('<I');proof=Read(r.tail(ln));need(r.i==len(data),'trailing result')
 count=0;expand=0;frontiers=[]
 def walk(box):
  nonlocal count,expand
  count+=1;need(count<=nodes,'extra/missing coverage');tag=proof.get('<B')
  if tag in (0,1):
   expand+=1;size=proof.get('<B');d=proof.get('<q');need(1<=size<=n+1 and 0<d<=754974720,'certificate denominator/support')
   A,b=matrix(m,box);y=[F(0)]*len(A);seen=set()
   for j in range(size):
    i=proof.get('<B');v=proof.get('<q');need(i<len(A) and i not in seen and 0<=v<=754974720,'dual multiplier');seen.add(i);y[i]=F(v,d)
   z=[sum(y[i]*A[i][j] for i in range(len(A))) for j in range(n)];v=sum(a*b for a,b in zip(y,b))
   if tag==0:need(z==[0]*n and v<0,'Farkas contradiction')
   else:need(z==m['c'] and L is not None and v<=L,'dual bound')
  elif tag==2:
   expand+=1;i=proof.get('<B');k=proof.get('<b');need(i<n and m['integer'][i],'noninteger split')
   lo,hi=box[i];need(lo<=k<hi,'improper split');a=box[:];b=box[:];a[i]=[lo,k];b[i]=[k+1,hi];walk(a);walk(b)
  elif tag in (3,4):
   if tag==4:expand+=1
   frontiers.append(F(sum(c*(hi if c>=0 else lo) for c,(lo,hi) in zip(m['c'],box))))
  else:need(False,'unknown proof tag')
 walk([x[:] for x in m['bounds']]);need(proof.i==len(proof.b) and count==nodes and expand==expanded,'proof coverage or budget mismatch')
 U=max([L]+frontiers) if L is not None else max(frontiers) if frontiers else None
 open_gap=bool(frontiers) and (L is None or U>L)
 s=(1 if L is not None else 0) if open_gap else (2 if L is not None else 3)
 need(s==status,'false certified status')
 need((ud==0 and U is None and ub==0) or (ud>0 and U is not None and F(ub,ud)==U),'false upper bound')
 gap=U-L if L is not None else None
 relative=gap/max(F(1),abs(L)) if gap is not None else None
 scale=m['objective_scale'];direction=-1 if m['sense']=='min' else 1
 # Native maximizes normalized objective; expose original minimization interval ordered.
 original=(None,None) if U is None else ((-U/scale,-L/scale if L is not None else None) if direction<0 else (L/scale if L is not None else None,U/scale))
 return dict(status=['unknown','feasible_unproven','optimal_certified','infeasible_certified'][status],x=x,lower=L,upper=U,absolute_gap=gap,relative_gap=relative,original_bounds=original,expanded=expanded,bases=bases,nodes=nodes,proof_bytes=len(data),open_count=len(frontiers))
