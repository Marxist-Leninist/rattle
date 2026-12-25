"""Exact sparse two-phase simplex + finite mixed-integer branch-and-bound.
No vertex enumeration. Arbitrary Python rational arithmetic under explicit resource limits.
"""
from fractions import Fraction as F
from math import floor,ceil
from dataclasses import dataclass
from simplex import Limit as SharedLimit
class Invalid(ValueError):pass
class Limit(RuntimeError):pass
def frac(x):
 if isinstance(x,bool) or not isinstance(x,(int,str,F)):raise Invalid('exact input only')
 try:v=F(x)
 except Exception as e:raise Invalid('invalid rational') from e
 if max(abs(v.numerator).bit_length(),v.denominator.bit_length())>64:raise Invalid('input bit cap')
 return v
def model(c,A,b,bounds,integer=None):
 n=len(c)
 if not 1<=n<=4096 or len(A)!=len(b) or n+len(A)>4096 or len(bounds)!=n:raise Invalid('dimension')
 rows=[]
 for row in A:
  if isinstance(row,dict):
   d={}
   for k,z in row.items():
    if type(k)!=int or not 0<=k<n:raise Invalid('sparse column')
    x=frac(z)
    if x:d[k]=x
  elif isinstance(row,list) and len(row)==n:d={k:frac(z) for k,z in enumerate(row) if frac(z)}
  else:raise Invalid('row shape')
  rows.append(d)
 if sum(map(len,rows))>100000:raise Invalid('input nnz cap')
 bounds=[tuple(map(frac,x)) for x in bounds]
 if any(len(x)!=2 or x[0]>x[1] for x in bounds):raise Invalid('finite bounds')
 integer=[False]*n if integer is None else integer
 if len(integer)!=n or any(type(x)!=bool for x in integer):raise Invalid('integer flags')
 if any(integer[i] and (lo.denominator!=1 or hi.denominator!=1) for i,(lo,hi) in enumerate(bounds)):raise Invalid('integer bound')
 return dict(c=list(map(frac,c)),A=rows,b=list(map(frac,b)),bounds=bounds,integer=integer)
def val(m,x):return sum((c*z for c,z in zip(m['c'],x)),F(0))
def good(m,x,box=None,integer=True):
 if x is None or len(x)!=len(m['c']):return False
 return (all(l<=z<=u and (not integer or not i or z.denominator==1) for z,(l,u),i in zip(x,box or m['bounds'],m['integer'])) and all(sum(a*x[j] for j,a in r.items())<=b for r,b in zip(m['A'],m['b'])))
@dataclass
class Budget:
 pivots:int=20000
 ops:int=10000000
 bits:int=512
 fill:int=300000
 used_pivots:int=0
 used_ops:int=0
 max_bits:int=0
 max_fill:int=0
 def number(self,x):
  k=max(abs(x.numerator).bit_length(),x.denominator.bit_length());self.max_bits=max(self.max_bits,k)
  if k>self.bits:raise Limit('rational bit limit')
  return x
 def charge(self,k):
  if self.used_ops+k>self.ops:raise Limit('arithmetic operation limit')
  self.used_ops+=k
 def pivot(self):
  if self.used_pivots>=self.pivots:raise Limit('pivot limit')
  self.used_pivots+=1
 def checkfill(self,rows,trans):
  size=sum(map(len,rows))+sum(map(len,trans));self.max_fill=max(self.max_fill,size)
  if size>self.fill:raise Limit('tableau fill limit')
class Tableau:
 def __init__(self,m,box,B):
  self.m=m;self.box=box;self.B=B;self.n=len(m['c']);n=self.n
  ar=[r.copy() for r in m['A']]+[{i:F(1)} for i in range(n)]
  B.charge(2*sum(map(len,m['A']))+n)
  br=[B.number(b-sum(a*box[j][0] for j,a in r.items())) for r,b in zip(m['A'],m['b'])]+[B.number(u-l) for l,u in box]
  for r,b in zip(ar,br):
   B.number(b)
   for v in r.values():B.number(v)
  self.ar=ar;self.br=br;self.nr=len(ar);self.real=n+self.nr;self.total=self.real
  self.rows=[];self.trans=[];self.rhs=[];self.basis=[];self.sign=[];self.art=[]
  for i,(r,b) in enumerate(zip(ar,br)):
   s=1 if b>=0 else -1;self.sign.append(s);a={j:x*s for j,x in r.items()};a[n+i]=F(s);self.rhs.append(abs(b))
   if s==1:self.basis.append(n+i)
   else:self.basis.append(self.total);a[self.total]=F(1);self.art.append(self.total);self.total+=1
   self.rows.append(a);self.trans.append({i:F(1)})
  B.checkfill(self.rows,self.trans)
 def axpy(self,old,row,f):
  if not f:return old
  out=old.copy();self.B.charge(len(row)*2)
  for j,v in row.items():
   p=self.B.number(out.get(j,F(0))-f*v)
   if p:out[j]=p
   else:out.pop(j,None)
  return out
 def normalize(self,r,d):
  self.B.charge(len(r));return {j:self.B.number(v/d) for j,v in r.items()}
 def pivot(self,i,j):
  B=self.B;B.pivot();d=self.rows[i][j]
  if not d:raise AssertionError('zero pivot')
  r=self.normalize(self.rows[i],d);t=self.normalize(self.trans[i],d);b=B.number(self.rhs[i]/d)
  rows=[];trans=[];rhs=[]
  for k in range(len(self.rows)):
   if k==i:rows.append(r);trans.append(t);rhs.append(b);continue
   f=self.rows[k].get(j,F(0));rows.append(self.axpy(self.rows[k],r,f));trans.append(self.axpy(self.trans[k],t,f));rhs.append(B.number(self.rhs[k]-f*b))
  B.checkfill(rows,trans)
  if any(v<0 for v in rhs):raise AssertionError('primal basic feasibility')
  self.rows=rows;self.trans=trans;self.rhs=rhs;self.basis[i]=j
 def reduced(self,c):
  red=c.copy()
  for i,k in enumerate(self.basis):
   if c.get(k,F(0)):red=self.axpy(red,self.rows[i],c[k])
  return red
 def optimize(self,c,allowed):
  seen=set();bland=False
  while True:
   basis=tuple(self.basis)
   if basis in seen:bland=True
   seen.add(basis)
   red=self.reduced(c);eligible=[j for j,v in red.items() if j<allowed and v>0]
   enter=(min(eligible) if bland else max(eligible,key=lambda j:(red[j],-j))) if eligible else None
   if enter is None:
    self.B.charge(2*len(self.basis));return self.B.number(sum(c.get(k,F(0))*v for k,v in zip(self.basis,self.rhs)))
   ratios=[]
   for i,r in enumerate(self.rows):
    if r.get(enter,F(0))>0:
     self.B.charge(1);ratios.append((self.B.number(self.rhs[i]/r[enter]),self.basis[i],i))
   if not ratios:raise Limit('unexpected unbounded relaxation')
   i=min(ratios)[2];self.pivot(i,enter)
 def clean_art(self):
  i=0
  while i<len(self.basis):
   if self.basis[i]<self.real:i+=1;continue
   if self.rhs[i]!=0:raise AssertionError('phase I artificial remains')
   nonbasic=[j for j,v in self.rows[i].items() if j<self.real and v and j not in self.basis]
   if nonbasic:self.pivot(i,min(nonbasic));i+=1
   else:
    assert not any(j<self.real and v for j,v in self.rows[i].items())
    del self.rows[i];del self.trans[i];del self.rhs[i];del self.basis[i]
  self.rows=[{j:v for j,v in r.items() if j<self.real} for r in self.rows]
 def multipliers(self,c,original_goal):
  y=[F(0)]*self.nr
  for i,k in enumerate(self.basis):
   cb=c.get(k,F(0))
   for j,v in self.trans[i].items():
    self.B.charge(2);y[j]=self.B.number(y[j]+cb*v)
  y=[v*s for v,s in zip(y,self.sign)];lo=[-z for z in original_goal]
  for idx,r in enumerate(self.ar):
   for j,a in r.items():
    self.B.charge(2);lo[j]=self.B.number(lo[j]+y[idx]*a)
  if min(y+lo)<0:raise AssertionError('dual positivity')
  return y+lo
 def primal(self):
  z=[F(0)]*self.n
  for k,b in zip(self.basis,self.rhs):
   if k<self.n:z[k]=b
  return [l+x for (l,u),x in zip(self.box,z)]
def lp(m,box=None,B=None):
 box=m['bounds'] if box is None else box;B=Budget() if B is None else B
 T=None;phase2=False
 try:
  T=Tableau(m,box,B)
  if T.art:
   c1={j:F(-1) for j in T.art};v=T.optimize(c1,T.total)
   if v<0:
    y=T.multipliers(c1,[F(0)]*len(m['c']))
    return dict(status='infeasible',certificate={'farkas':y})
   if v!=0:raise AssertionError('phase I positive')
   T.clean_art()
  phase2=True;c={i:z for i,z in enumerate(m['c']) if z};T.optimize(c,T.real)
  x=T.primal();assert good(m,x,box,integer=False)
  return dict(status='optimal',x=x,objective=val(m,x),certificate={'dual':T.multipliers(c,m['c'])})
 except (Limit,SharedLimit) as e:
  x=T.primal() if T is not None and phase2 else None
  if not good(m,x,box,integer=False):x=None
  return dict(status='unknown',reason=str(e),x=x)
def box_upper(m,box):return sum((c*(u if c>=0 else l) for c,(l,u) in zip(m['c'],box)),F(0))
def milp(m,node_budget=300,B=None,lp_producer=None):
 if type(node_budget)!=int or not 0<=node_budget<=100000:raise Invalid('node budget')
 B=Budget() if B is None else B;box=m['bounds'][:];best=None;bx=None;expanded=0
 for x in ([l for l,u in box],[u for l,u in box]):
  if good(m,x,box) and (best is None or val(m,x)>best):best=val(m,x);bx=x
 producer=lp if lp_producer is None else lp_producer
 def walk(box):
  nonlocal best,bx,expanded
  if expanded>=node_budget or B.used_pivots>=B.pivots or B.used_ops>=B.ops:return ['open',box_upper(m,box)]
  expanded+=1;r=producer(m,box,B)
  if r['status']=='infeasible':return ['farkas',r['certificate']['farkas']]
  if r['status']!='optimal':
   x=r.get('x')
   if good(m,x,box) and (best is None or val(m,x)>best):best=val(m,x);bx=x
   return ['attempted_open',box_upper(m,box),r.get('reason','native resource cap')]
  y=r['certificate']['dual'];v=r['objective'];x=r['x']
  if best is not None and v<=best:return ['dual',y]
  ii=[i for i,flag in enumerate(m['integer']) if flag and x[i].denominator!=1]
  if not ii:
   assert good(m,x,box);best=v;bx=x
   return ['dual',y]
  i=max(ii,key=lambda j:(min(x[j]-floor(x[j]),ceil(x[j])-x[j]),-j));k=floor(x[i]);l,u=box[i]
  assert l<=k<u
  a=box[:];a[i]=(l,F(k));b=box[:];b[i]=(F(k+1),u)
  return ['split',i,k,walk(a),walk(b)]
 tree=walk(box);front=[]
 def scan(t):
  if t[0]=='split':scan(t[3]);scan(t[4])
  elif t[0] in ('open','attempted_open'):front.append(t[1])
 scan(tree)
 up=max([best]+front) if best is not None else max(front) if front else None
 unresolved=bool(front) and (best is None or up>best)
 status=('feasible_unproven' if best is not None else 'unknown') if unresolved else ('optimal_certified' if best is not None else 'infeasible_certified')
 gap=up-best if best is not None else None
 return dict(status=status,x=bx,lower=best,upper=up,absolute_gap=gap,relative_gap=gap/max(F(1),abs(best)) if gap is not None else None,expanded=expanded,node_budget=node_budget,frontier_count=len(front),proof=tree,arithmetic={'pivots':B.used_pivots,'ops':B.used_ops,'max_bits':B.max_bits,'max_fill':B.max_fill})
