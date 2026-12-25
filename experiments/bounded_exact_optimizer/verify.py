"""Independent exact certificate checker. Never calls optimizer solve routines."""
from fractions import Fraction as F
from itertools import product,combinations
import numpy as np
class Rejected(ValueError):pass
def need(x,msg):
 if not x:raise Rejected(msg)
def pr(m,x):
 n=len(m['c']);need(len(x)==n,"dimension")
 need(m['kind']=='lp' or all(type(v)==int for v in x),"integer primal")
 for i,(l,u) in enumerate(m['bounds']):need(l<=x[i]<=u,"bound")
 for r,b in zip(m['A'],m['b']):need(sum(r[i]*x[i] for i in range(n))<=b,"row")
 return sum(m['c'][i]*x[i] for i in range(n))+sum(c*x[i]*x[j] for i,j,c in m['q'])
def dp_check(m,r):
 # Independent dense axis-indexed transition, not a dictionary recurrence.
 need(m['kind']=='binary' and all(x==(0,1) for x in m['bounds']) and 1<=len(m['A'])<=3 and all(x>=0 for row in m['A'] for x in row),"DP domain")
 need(all(0<=x<=10000 for x in m['b']),"DP capacity")
 shape=tuple(x+1 for x in m['b']);need(np.prod(shape,dtype=np.int64)<=1000000,"DP shape")
 inf=-10**15;D=np.full(shape,inf,dtype=np.int64);D[(0,)*len(shape)]=0;counts=[1]
 for i,c in enumerate(m['c']):
  w=[row[i] for row in m['A']]
  E=D.copy()
  if all(a<d for a,d in zip(w,shape)):
   src=tuple(slice(0,d-a) for a,d in zip(w,shape));dst=tuple(slice(a,d) for a,d in zip(w,shape))
   shifted=D[src];trial=np.where(shifted==inf,inf,shifted+c);E[dst]=np.maximum(E[dst],trial)
  D=E;counts.append(int(np.count_nonzero(D!=inf)))
 need(counts==r['certificate']['layer_state_counts'],"DP state counts")
 need(int(D.max())==r['objective'],"DP optimum")
def verify(m,r,edges=None,ones=None,fix0=True,maxnodes=500000):
 status=r.get('status');need(status in ('optimal','infeasible'),"status")
 best=r.get('objective')
 if status=='optimal':need(pr(m,r['x'])==best,"primal objective")
 else:need(best is None and 'x' not in r,"infeasible witness")
 c=r['certificate'];n=len(m['c'])
 if 'dual' in c or 'farkas' in c:
  need(m['kind']=='lp',"dual type")
  A=m['A'][:];B=m['b'][:]
  for j,(l,u) in enumerate(m['bounds']):
   v=[F(0)]*n;v[j]=F(1);A.extend((v,[-x for x in v]));B.extend((u,-l))
  y=c.get('dual',c.get('farkas'));need(len(y)==len(A) and all(v>=0 for v in y),"multiplier sign/shape")
  z=[sum(y[i]*A[i][j] for i in range(len(A))) for j in range(n)];val=sum(a*b for a,b in zip(y,B))
  if 'dual' in c:need(status=='optimal' and z==m['c'] and val==best,"duality")
  else:need(status=='infeasible' and z==[0]*n and val<0,"Farkas")
  return True
 if c.get('recurrence')=='binary-resource-dp':
  need(status=='optimal',"DP status");dp_check(m,r);return True
 if 'balanced_enumeration' in c:
  need(status=='optimal' and edges is not None and ones is not None and m['kind']=='qubo',"cut context")
  # Exact int arrays, independent representation: bool assignment matrix times linear/quadratic objective.
  pool=list(range(int(fix0),n));expected=0;high=None;batch=[]
  def consume(batch):
   X=np.zeros((len(batch),n),dtype=np.int64)
   for i,S in enumerate(batch):X[i,list(S)]=1
   # independent objective: edge XOR via squared difference, not bitmask evaluation
   a=np.asarray([i for i,j,w in edges],dtype=np.int64);b=np.asarray([j for i,j,w in edges],dtype=np.int64);w=np.asarray([w for i,j,w in edges],dtype=np.int64)
   v=((X[:,a]-X[:,b])**2)@w
   return int(v.max())
  for S in combinations(pool,ones):
   expected+=1;batch.append(S)
   if len(batch)==1024:
    z=consume(batch);high=z if high is None else max(high,z);batch=[]
  if batch:
   z=consume(batch);high=z if high is None else max(high,z)
  need(c['balanced_enumeration']==expected and high==best,"cut complete enumeration")
  return True
 need('tree' in c,"unknown certificate")
 count=0
 def walk(t,box):
  nonlocal count
  count+=1;need(count<=maxnodes,"proof size")
  need(isinstance(t,list) and len(t)>0,"tree record")
  match t[0]:
   case 'split':
    need(len(t)==5 and type(t[1])==type(t[2])==int and 0<=t[1]<n,"split indexes")
    i,k=t[1:3];l,u=box[i];need(l<=k<u,"proper split")
    a=box[:];a[i]=(l,k);b=box[:];b[i]=(k+1,u);walk(t[3],a);walk(t[4],b)
   case 'infeasible':
    need(len(t)==2 and type(t[1])==int and 0<=t[1]<len(m['A']),"row index")
    r=m['A'][t[1]];minimum=sum(r[i]*(box[i][0] if r[i]>=0 else box[i][1]) for i in range(n));need(minimum>m['b'][t[1]],"infeasible bound")
   case 'bound':
    need(len(t)==2 and best is not None,"objective prune type")
    upper=sum(m['c'][i]*(box[i][1] if m['c'][i]>=0 else box[i][0]) for i in range(n))
    for i,j,w in m['q']:
     # binary domain; max over corners independent of linear bound implementation
     term=[w*x*y for x in set(box[i]) for y in set(box[j])]
     upper+=max(term)
    need(upper==t[1] and upper<=best,"wrong prune bound")
   case 'leaf':
    need(len(t)==2 and best is not None and all(l==u for l,u in box),"leaf coverage")
    x=[l for l,u in box];need(pr(m,x)==t[1] and t[1]<=best,"wrong leaf")
   case _:raise Rejected("unknown leaf")
 walk(c['tree'],m['bounds'][:]);need(count==r['nodes'],"proof node count")
 return True
