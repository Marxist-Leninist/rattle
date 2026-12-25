"""Source-stage exact two-phase revised simplex, sparse original columns and eta updates.
Python reference producer; no native claim. Explicit operation, bit, pivot, fill caps.
"""
from fractions import Fraction as F
from math import lcm
import simplex as S
Z=F(0);O=F(1)
def nz(a):return {j:v for j,v in enumerate(a) if v}
class Revised:
 def __init__(self,m,box,B,refresh=32):
  self.m=m;self.box=box;self.B=B;self.n=len(m['c']);n=self.n
  self.ar=[dict(r) for r in m['A']]+[{i:O} for i in range(n)]
  self.nr=len(self.ar);self.real=n+self.nr
  self.cols=[{} for _ in range(self.real)];self.b=[];self.sign=[];self.basis=[];self.art=[]
  for i,(r,b) in enumerate(zip(self.ar,list(m['b'])+[u for l,u in box])):
   for j,a in r.items():b=self.sub(b,self.mul(a,box[j][0]))
   s=1 if b>=0 else -1
   self.sign.append(s);self.b.append(abs(b))
   for j,a in r.items():self.cols[j][i]=a*s
   self.cols[n+i][i]=F(s)
   if s==1:self.basis.append(n+i)
   else:self.basis.append(len(self.cols));self.art.append(len(self.cols));self.cols.append({i:O})
  self.base_inv=None;self.eta=[];self.refresh=refresh;self.refactors=0;self.integer_peak=0
  self.x=self.b[:];self.checkfill()
 def mul(self,a,b):
  if not a or not b:return Z
  self.B.charge(1);return self.B.number(a*b)
 def sub(self,a,b):
  if not b:return a
  self.B.charge(1);return self.B.number(a-b)
 def add(self,a,b):return self.sub(a,-b)
 def div(self,a,b):
  assert b
  if not a:return Z
  self.B.charge(1);return self.B.number(a/b)
 def checkfill(self):
  fill=sum(map(len,self.cols))+sum(len(d) for i,d in self.eta)+(sum(map(len,self.base_inv)) if self.base_inv is not None else 0)
  self.B.max_fill=max(self.B.max_fill,fill)
  if fill>self.B.fill:raise S.Limit('revised storage fill cap')
 def matvec(self,rows,x,transpose=False):
  y=[Z]*self.nr
  if transpose:
   for i,r in enumerate(rows):
    if x[i]:
     for j,v in r.items():y[j]=self.add(y[j],self.mul(v,x[i]))
  else:
   for i,r in enumerate(rows):
    for j,v in r.items():y[i]=self.add(y[i],self.mul(v,x[j]))
  return y
 def forward(self,v):
  z=v[:] if self.base_inv is None else self.matvec(self.base_inv,v)
  for i,d in self.eta:
   r=self.div(z[i],d[i]);z[i]=r
   if r:
    for j,a in d.items():
     if j!=i:z[j]=self.sub(z[j],self.mul(a,r))
  return z
 def transpose(self,v):
  z=v[:]
  for i,d in reversed(self.eta):
   r=z[i]
   for j,a in d.items():
    if j!=i:r=self.sub(r,self.mul(a,z[j]))
   z[i]=self.div(r,d[i])
  return z if self.base_inv is None else self.matvec(self.base_inv,z,True)
 def direction(self,j):
  v=[Z]*self.nr
  for i,a in self.cols[j].items():v[i]=a
  return self.forward(v)
 def checked_int(self,x):
  k=abs(x).bit_length();self.integer_peak=max(self.integer_peak,k)
  # Temporary integer determinant/intermediate bound, distinct from normalized rational bit cap.
  if k>2*self.B.bits+64:raise S.Limit('revised fraction-free integer cap')
  return x
 def refactor(self):
  n=self.nr
  if n*n*2>self.B.fill:raise S.Limit('refactor workspace cap')
  # Solve B*X=I with row-denominator clearing and exact Bareiss elimination.
  rows=[{} for _ in range(n)]
  for j,k in enumerate(self.basis):
   for i,v in self.cols[k].items():rows[i][j]=v
  M=[]
  for i,r in enumerate(rows):
   scale=1
   for v in r.values():
    self.B.charge(1);scale=self.checked_int(lcm(scale,v.denominator))
   q={j:self.checked_int(v.numerator*(scale//v.denominator)) for j,v in r.items()}
   self.B.charge(2*len(r));q[n+i]=scale;M.append(q)
  prev=1
  for k in range(n-1):
   p=next((i for i in range(k,n) if M[i].get(k,0)),None)
   if p is None:raise AssertionError('basis singular')
   M[k],M[p]=M[p],M[k];d=M[k][k];cols={j for j in M[k] if j>k}
   for i in range(k+1,n):
    f=M[i].get(k,0);out={}
    for j in (set(M[i])|cols if f else set(M[i])):
     if j<=k:continue
     self.B.charge(4);v=self.checked_int(self.checked_int(d*M[i].get(j,0))-self.checked_int(f*M[k].get(j,0)))
     a,r=divmod(v,prev);assert not r
     if a:out[j]=self.checked_int(a)
    M[i]=out
   prev=d
  out=[{} for _ in range(n)]
  for i in range(n-1,-1,-1):
   d=M[i].get(i,0);assert d
   for j in range(n):
    r=F(M[i].get(n+j,0))
    for k,v in M[i].items():
     if i<k<n and j in out[k]:r=self.sub(r,self.mul(F(v),out[k][j]))
    q=self.div(r,F(d))
    if q:out[i][j]=q
  # Independent exact residual verification of refreshed inverse before adoption.
  for j,k in enumerate(self.basis):
   for i,r in enumerate(out):
    v=Z
    for k0,a in self.cols[k].items():
     if k0 in r:v=self.add(v,self.mul(r[k0],a))
    assert v==F(i==j)
  prior=self.x;self.base_inv=out;self.eta=[];self.refactors+=1;self.checkfill()
  assert self.forward(self.b)==prior
 def pivot(self,i,j,d):
  assert d[i];self.B.pivot();v=self.div(self.x[i],d[i]);z=self.x[:];z[i]=v
  if v:
   for k,a in enumerate(d):
    if k!=i and a:z[k]=self.sub(z[k],self.mul(a,v))
  if min(z)<0:raise AssertionError('primal basic feasibility')
  self.x=z;self.basis[i]=j;self.eta.append((i,nz(d)));self.checkfill()
  if self.refresh and len(self.eta)>=self.refresh:self.refactor()
 def optimize(self,c,allowed):
  seen=set();bland=False
  while True:
   key=tuple(self.basis)
   if key in seen or len(seen)>=256:bland=True
   if not bland:seen.add(key)
   y=self.transpose([c.get(k,Z) for k in self.basis]);basic=set(self.basis)
   enter=None;best=Z
   for j in range(allowed):
    if j in basic:continue
    r=c.get(j,Z)
    for i,a in self.cols[j].items():r=self.sub(r,self.mul(a,y[i]))
    if r>0 and (enter is None or r>best):
     enter=j;best=r
     if bland:break
   if enter is None:
    v=Z
    for k,z in zip(self.basis,self.x):v=self.add(v,self.mul(c.get(k,Z),z))
    return v
   d=self.direction(enter);ratio=None;leave=None
   for i,a in enumerate(d):
    if a>0:
     q=(self.div(self.x[i],a),self.basis[i],i)
     if ratio is None or q<ratio:ratio=q;leave=i
   if leave is None:raise AssertionError('finite relaxation unbounded')
   self.pivot(leave,enter,d)
 def clean(self):
  for i,k in enumerate(self.basis):
   if k<self.real:continue
   assert self.x[i]==0
   # Original signed slack columns make rank full, so a real nonbasic direction exists.
   basic=set(self.basis)
   for j in range(self.real):
    if j in basic:continue
    d=self.direction(j)
    if d[i]:self.pivot(i,j,d);break
   else:raise AssertionError('real full-rank basis unavailable')
 def multiplier(self,c,goal):
  y=[s*v for s,v in zip(self.sign,self.transpose([c.get(k,Z) for k in self.basis]))]
  lo=[-v for v in goal]
  for i,r in enumerate(self.ar):
   for j,a in r.items():lo[j]=self.add(lo[j],self.mul(a,y[i]))
  assert min(y+lo)>=0
  return y+lo
 def primal(self):
  z=[lo for lo,hi in self.box]
  for j,v in zip(self.basis,self.x):
   if j<self.n:z[j]+=v
  return z
def lp(m,box,B,refresh=32):
 T=None;phase2=False
 try:
  T=Revised(m,box,B,refresh)
  if T.art:
   c={j:-O for j in T.art};v=T.optimize(c,len(T.cols))
   if v<0:return dict(status='infeasible',certificate={'farkas':T.multiplier(c,[Z]*T.n)})
   assert v==0;T.clean()
  phase2=True;c=nz(m['c']);T.optimize(c,T.real)
  x=T.primal();assert S.good(m,x,box,integer=False)
  return dict(status='optimal',x=x,objective=S.val(m,x),certificate={'dual':T.multiplier(c,m['c'])})
 except S.Limit as e:
  x=T.primal() if T is not None and phase2 else None
  if not S.good(m,x,box,integer=False):x=None
  return dict(status='unknown',reason=str(e),x=x)
