"""Independent bounded exact optimization (no proprietary solver code).
Canonical maximization, Ax<=b, explicit finite integer/rational variable bounds.
"""
from fractions import Fraction as F
from itertools import combinations,product
from math import comb
import json, re, time, hashlib
MAX_COEF=1000000
class ModelError(ValueError):pass
class LimitError(RuntimeError):pass
def exact(x):
 if isinstance(x,bool) or not isinstance(x,(int,str)):raise ModelError("not exact integer/rational")
 try:f=F(x)
 except (ValueError,ZeroDivisionError):raise ModelError("invalid rational")
 if abs(f.numerator)>MAX_COEF or f.denominator>MAX_COEF:raise ModelError("coefficient bound")
 return f
def model(c,A,b,bounds,kind="integer",q=None,names=None):
 if kind not in ('integer','lp','binary','qubo'):raise ModelError("kind")
 if not isinstance(c,list) or not isinstance(A,list) or not isinstance(b,list) or not isinstance(bounds,list):raise ModelError("shape")
 n=len(c)
 if not 1<=n<=40 or len(A)!=len(b) or len(A)>80 or len(bounds)!=n:raise ModelError("dimension")
 if any(not isinstance(r,list) or len(r)!=n for r in A) or any(not isinstance(r,list) or len(r)!=2 for r in bounds):raise ModelError("shape")
 c=list(map(exact,c));A=[list(map(exact,r)) for r in A];b=list(map(exact,b));bounds=[tuple(map(exact,r)) for r in bounds]
 if any(l>u for l,u in bounds):raise ModelError("reversed bounds")
 if kind!='lp':
  if any(x.denominator!=1 for x in c+b+[x for r in A for x in r]+[x for r in bounds for x in r]):raise ModelError("noninteger")
  c=list(map(int,c));A=[list(map(int,r)) for r in A];b=list(map(int,b));bounds=[tuple(map(int,r)) for r in bounds]
  if any(u-l>32 for l,u in bounds):raise ModelError("domain width")
 if kind in ('binary','qubo') and any(l<0 or u>1 for l,u in bounds):raise ModelError("nonbinary bounds")
 Q=[]
 if q:
  if kind!='qubo':raise ModelError("quadratic nonqubo")
  seen=set()
  for i,j,v in q:
   if not type(i)==type(j)==int or not 0<=i<j<n or (i,j) in seen:raise ModelError("quadratic index")
   z=exact(v)
   if z.denominator!=1:raise ModelError("quadratic integer required")
   Q.append((i,j,int(z)));seen.add((i,j))
 if names is None:names=[f'x{i+1:02d}' for i in range(n)]
 if len(names)!=n or len(set(names))!=n:raise ModelError("names")
 return dict(c=c,A=A,b=b,bounds=bounds,kind=kind,q=Q,names=names)
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def obj(m,x):return dot(m['c'],x)+sum(v*x[i]*x[j] for i,j,v in m['q'])
def feasible(m,x):
 if len(x)!=len(m['c']):return False
 if m['kind']!='lp' and any(type(t)!=int for t in x):return False
 return all(l<=z<=u for z,(l,u) in zip(x,m['bounds'])) and all(dot(a,x)<=b for a,b in zip(m['A'],m['b']))
def expr(text):
 # strict explicit integer coefficients, optional +/-; no implicit multiplication or nonlinear syntax.
 pat=re.compile(r'\s*([+-]?)\s*(\d+)\s+([A-Za-z_][A-Za-z0-9_]*)')
 out={};i=0
 while i<len(text):
  match=pat.match(text,i)
  if not match or (i and not match[1]):raise ModelError("unsupported expression")
  sign,num,var=match.groups()
  if var in out:raise ModelError("duplicate term")
  out[var]=(-1 if sign=='-' else 1)*int(num);i=match.end()
 return out
def parse_binary_lp(text):
 if len(text)>50000:raise ModelError("input length")
 lines=[x.strip() for x in text.splitlines() if x.strip()]
 if not lines or lines[0].lower()!='maximize' or lines[-1].lower()!='end':raise ModelError("LP header/end")
 try:i=lines.index('Subject To');j=lines.index('Binary')
 except ValueError:raise ModelError("LP sections")
 if i!=2 or not i<j<len(lines)-1:raise ModelError("section order")
 def named(x):
  p=x.split(':')
  if len(p)!=2 or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*',p[0].strip()):raise ModelError("label")
  return p[0].strip(),p[1].strip()
 _,ce=named(lines[1]);c=expr(ce);names=' '.join(lines[j+1:-1]).split()
 if not names or len(set(names))!=len(names) or any(not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*',x) for x in names):raise ModelError("binary variable")
 if set(c)-set(names):raise ModelError("undeclared objective variable")
 A=[];b=[];labels=set()
 for line in lines[i+1:j]:
  label,s=named(line)
  if label in labels:raise ModelError("duplicate row")
  labels.add(label)
  p=s.split('<=')
  if len(p)!=2 or not re.fullmatch(r'[+-]?\d+',p[1].strip()):raise ModelError("only <= integer")
  a=expr(p[0].strip())
  if set(a)-set(names):raise ModelError("undeclared constraint variable")
  A.append([a.get(x,0) for x in names]);b.append(int(p[1]))
 return model([c.get(x,0) for x in names],A,b,[[0,1] for x in names],'binary',names=names)
def solve_linear(A,b):
 n=len(b);M=[list(map(F,r))+[F(t)] for r,t in zip(A,b)]
 for j in range(n):
  k=next((k for k in range(j,n) if M[k][j]),None)
  if k is None:return None
  M[j],M[k]=M[k],M[j];v=M[j][j];M[j]=[x/v for x in M[j]]
  for k in range(n):
   if k!=j:
    v=M[k][j];M[k]=[x-v*y for x,y in zip(M[k],M[j])]
 return [r[-1] for r in M]
def all_rows(m):
 A=[r[:] for r in m['A']];b=m['b'][:];n=len(m['c'])
 for j,(l,u) in enumerate(m['bounds']):
  row=[F(0)]*n;row[j]=F(1);A.append(row);b.append(u);A.append([-v for v in row]);b.append(-l)
 return A,b
def lp(m):
 assert m['kind']=='lp';A,b=all_rows(m);n=len(m['c']);nb=comb(len(A),n)
 if n>5 or nb>150000:raise LimitError("basis cap")
 best=None;bestx=None;duals=None;visited=0
 for ids in combinations(range(len(A)),n):
  visited+=1;B=[A[i] for i in ids];t=[b[i] for i in ids];x=solve_linear(B,t)
  if x is None or any(dot(r,x)>v for r,v in zip(A,b)):continue
  val=obj(m,x)
  if best is None or val>best:
   best=val;bestx=x;duals=None
  if val==best:
   d=solve_linear([list(r) for r in zip(*B)],m['c'])
   if d is not None and min(d)>=0:
    y=[F(0)]*len(A)
    for i,v in zip(ids,d):y[i]=v
    duals=y
    # exact primal-dual equality proves global optimum immediately
    assert dot(y,b)==best
    return dict(status='optimal',x=bestx,objective=best,certificate={'dual':duals},bases=visited)
 if best is None:
  if comb(len(A),n+1)>150000:raise LimitError("Farkas basis cap")
  for ids in combinations(range(len(A)),n+1):
   mat=[[A[i][j] for i in ids] for j in range(n)]+[[F(1)]*(n+1)]
   d=solve_linear(mat,[F(0)]*n+[F(1)])
   if d is None or min(d)<0:continue
   y=[F(0)]*len(A)
   for i,v in zip(ids,d):y[i]=v
   if dot(y,b)<0:return dict(status='infeasible',certificate={'farkas':y},bases=visited)
  raise AssertionError("missing Farkas witness")
 raise AssertionError("finite bounded LP lacked dual certificate")
def dp(m,max_states=500000):
 # Exact resource DP, binary nonnegative bounded rows only, full item order.
 n=len(m['c']);k=len(m['A'])
 if m['kind']!='binary' or not 1<=k<=3 or any(l!=0 or u!=1 for l,u in m['bounds']) or any(v<0 for r in m['A'] for v in r) or any(v<0 for v in m['b']):raise ModelError("DP domain")
 states={(0,)*k:(0,0)};counts=[1]
 for i in range(n):
  old=states;states=old.copy();w=tuple(r[i] for r in m['A'])
  for z,(v,mask) in old.items():
   dest=tuple(a+b for a,b in zip(z,w))
   if any(a>b for a,b in zip(dest,m['b'])):continue
   p=v+m['c'][i]
   if dest not in states or p>states[dest][0]:states[dest]=(p,mask|(1<<i))
  if len(states)>max_states:raise LimitError("DP states")
  counts.append(len(states))
 best,mask=max(states.values(),key=lambda z:(z[0],-z[1]));x=[int((mask>>i)&1) for i in range(n)]
 return dict(status='optimal',x=x,objective=best,certificate={'recurrence':'binary-resource-dp','layer_state_counts':counts},states=len(states))
def intervals(m,box):
 lo=[sum(min(a*l,a*u) for a,(l,u) in zip(r,box)) for r in m['A']]
 up=sum(max(c*l,c*u) for c,(l,u) in zip(m['c'],box))
 for i,j,q in m['q']:
  a,b=box[i];c,d=box[j];up+=max(q*a*c,q*a*d,q*b*c,q*b*d)
 return lo,up
def bb(m,max_nodes=500000):
 # Branch-and-bound proof tree; all branches cover explicit integer boxes.
 if m['kind']=='lp':raise ModelError("integer only")
 best=None;bestx=None;nodes=0
 degree=[sum(abs(r[i]) for r in m['A'])+abs(m['c'][i])+sum(abs(q) for j,k,q in m['q'] if i in (j,k)) for i in range(len(m['c']))]
 def walk(box):
  nonlocal nodes,best,bestx
  nodes+=1
  if nodes>max_nodes:raise LimitError("node cap")
  lo,up=intervals(m,box)
  for i,(a,b) in enumerate(zip(lo,m['b'])):
   if a>b:return ['infeasible',i]
  if best is not None and up<=best:return ['bound',up]
  choices=[i for i,(l,u) in enumerate(box) if l<u]
  if not choices:
   x=[l for l,u in box];v=obj(m,x)
   if best is None or v>best:best=v;bestx=x
   return ['leaf',v]
  i=max(choices,key=lambda i:(degree[i],box[i][1]-box[i][0],-i));l,u=box[i];mid=(l+u)//2
  a=box[:];b=box[:];a[i]=(l,mid);b[i]=(mid+1,u)
  # prioritize positive objective coefficient, but both exact partitions visited
  if m['c'][i]>=0: right=walk(b);left=walk(a)
  else:left=walk(a);right=walk(b)
  return ['split',i,mid,left,right]
 tree=walk(m['bounds'][:])
 if best is None:return dict(status='infeasible',certificate={'tree':tree},nodes=nodes)
 assert feasible(m,bestx)
 return dict(status='optimal',x=bestx,objective=best,certificate={'tree':tree},nodes=nodes)
def balanced_cut(n,edges,ones,fix0=True):
 if not 2<=n<=24 or not 0<=ones<=n-int(fix0):raise ModelError("cut geometry")
 w=[0]*n;Q=[];seen=set()
 for i,j,v in edges:
  if not type(v)==int or v<0 or not 0<=i<j<n or (i,j) in seen:raise ModelError("cut edge")
  w[i]+=v;w[j]+=v;Q.append((i,j,-2*v));seen.add((i,j))
 return model(w,[[1]*n,[-1]*n],[ones,-ones],[[0,0] if fix0 and i==0 else [0,1] for i in range(n)],'qubo',q=Q)
def cut_exact(n,edges,ones,fix0=True):
 m=balanced_cut(n,edges,ones,fix0)
 pool=range(1 if fix0 else 0,n)
 if comb(len(pool),ones)>1000000:raise LimitError("cut subset cap")
 E=[((1<<i),(1<<j),w) for i,j,w in edges]
 best=-1;bm=0;cnt=0
 for ids in combinations(pool,ones):
  mask=sum(1<<i for i in ids)
  v=sum(w for a,b,w in E if bool(mask&a)!=bool(mask&b));cnt+=1
  if v>best:best=v;bm=mask
 x=[int(bool(bm&(1<<i))) for i in range(n)]
 assert feasible(m,x) and obj(m,x)==best
 return dict(status='optimal',x=x,objective=best,certificate={'balanced_enumeration':cnt},subsets=cnt)
