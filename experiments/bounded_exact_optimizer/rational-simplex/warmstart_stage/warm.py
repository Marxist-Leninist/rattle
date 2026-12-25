"""Exact certificate-producing numerical hint hybrid. HiGHS is only a heuristic.
Never trust its status, residual, objective or float multipliers as proof.
"""
from fractions import Fraction as F
from math import lcm,isfinite
import time
import numpy as np
from scipy.optimize import linprog
import simplex as S,check as C
Z=F(0)
def rows(m,box):
 n=len(m['c'])
 return m['A']+[{j:F(1)} for j in range(n)]+[{j:F(-1)} for j in range(n)],m['b']+[u for l,u in box]+[-l for l,u in box]
def bounded_num(B,x):
 return B.number(x)
def add(B,a,b):
 if not b:return a
 B.charge(1);return B.number(a+b)
def mul(B,a,b):
 if not a or not b:return Z
 B.charge(1);return B.number(a*b)
def div(B,a,b):
 assert b
 if not a:return Z
 B.charge(1);return B.number(a/b)
def rank_select(A,ordered,n,B):
 # Independent exact sparse rank selection. No numerical rank decisions.
 basis={};ids=[]
 for i in ordered:
  r=A[i].copy()
  for j,rr in sorted(basis.items()):
   if j not in r:continue
   f=r[j]
   for k,v in rr.items():
    q=add(B,r.get(k,Z),-mul(B,f,v))
    if q:r[k]=q
    else:r.pop(k,None)
  if not r:continue
  j=min(r);d=r[j];rr={k:div(B,v,d) for k,v in r.items()}
  basis[j]=rr;ids.append(i)
  fill=sum(map(len,basis.values()));B.max_fill=max(B.max_fill,fill)
  if fill>B.fill:raise S.Limit('rank workspace')
  if len(ids)==n:return ids
 return None
def exact_square(A,b,B):
 """Fraction-free sparse row Bareiss solve, exact division and true residual.
 A is a list of square row dicts. Integer and rational charge units documented.
 """
 n=len(A)
 if n*n*2+3*n>B.fill:raise S.Limit('basis workspace')
 B.max_fill=max(B.max_fill,n*n*2+3*n)
 def I(v):
  if abs(v).bit_length()>2*B.bits+64:raise S.Limit('basis temporary integer bit cap')
  return v
 M=[]
 for row,rhs in zip(A,b):
  q=dict(row);q[n]=rhs;s=1
  for v in q.values():B.charge(1);s=I(lcm(s,v.denominator))
  out={}
  for j,v in q.items():
   B.charge(2);x=I(v.numerator*(s//v.denominator))
   if x:out[j]=x
  M.append(out)
 prev=1
 for k in range(n-1):
  p=next((i for i in range(k,n) if M[i].get(k,0)),None)
  if p is None:return None
  M[k],M[p]=M[p],M[k];d=M[k][k];cols={j for j in M[k] if j>k}
  for i in range(k+1,n):
   f=M[i].get(k,0);out={}
   for j in (set(M[i])|cols if f else set(M[i])):
    if j<=k:continue
    B.charge(4);t=I(I(d*M[i].get(j,0))-I(f*M[k].get(j,0)))
    x,r=divmod(t,prev);assert not r
    if x:out[j]=I(x)
   M[i]=out
  prev=d
 if not M[-1].get(n-1,0):return None
 x=[Z]*n
 for i in range(n-1,-1,-1):
  d=F(M[i][i]);v=div(B,F(M[i].get(n,0)),d)
  for j,a in M[i].items():
   if i<j<n:v=add(B,v,-mul(B,div(B,F(a),d),x[j]))
  x[i]=v
 for row,rhs in zip(A,b):
  v=Z
  for j,a in row.items():v=add(B,v,mul(B,a,x[j]))
  assert v==rhs
 return x
def cert_from_hint(m,box,B,hint_x,hint_y):
 A,b=rows(m,box);n=len(m['c'])
 if len(hint_x)!=n or len(hint_y)!=len(A) or not all(isfinite(v) for v in hint_x+hint_y):return None
 # Frozen deterministic tolerances only select candidate active-set rows.
 # All rows are later checked exactly; incomplete or wrong hint abstains.
 resid=[abs(float(rhs)-sum(float(a)*hint_x[j] for j,a in row.items()))/(1+abs(float(rhs))) for row,rhs in zip(A,b)]
 eligible=[i for i,v in enumerate(resid) if v<=1e-6]
 # Positive approximate dual support first. No numerical quantity enters the exact certificate.
 eligible.sort(key=lambda i:(0 if hint_y[i]>1e-8 else 1,-hint_y[i] if hint_y[i]>1e-8 else resid[i],i))
 ids=rank_select(A,eligible,n,B)
 if ids is None:return None
 a=[A[i] for i in ids];x=exact_square(a,[b[i] for i in ids],B)
 if x is None:return None
 t=[{} for _ in range(n)]
 for i,row in enumerate(a):
  for j,v in row.items():t[j][i]=v
 yy=exact_square(t,m['c'],B)
 if yy is None or min(yy)<0:return None
 y=[Z]*len(A)
 for i,v in zip(ids,yy):y[i]=v
 result=dict(status='optimal',x=x,objective=S.val(m,x),certificate={'dual':y})
 # Independent exact primal/dual equality and feasibility check.
 try:C.lp(m,result,box)
 except C.Rejected:return None
 return result
def lp(m,box,B,telemetry=None):
 A,b=rows(m,box);n=len(m['c'])
 # Bounded numerical hint allocation; no assumption of successful hint status.
 if n*len(A)>B.fill:return dict(status='unknown',reason='hint dense workspace cap')
 hstart=time.monotonic()
 aa=np.zeros((len(A),n))
 for i,row in enumerate(A):
  for j,v in row.items():aa[i,j]=float(v)
 hh=linprog(-np.array([float(z) for z in m['c']]),A_ub=aa,b_ub=np.array([float(v) for v in b]),bounds=[(None,None)]*n,method='highs',options={'time_limit':2})
 htime=time.monotonic()-hstart
 if telemetry is not None:telemetry.append(dict(hint_status=int(hh.status),hint_seconds=htime))
 # A floating infeasible status is not an infeasibility certificate.
 if hh.status!=0:return dict(status='unknown',reason='hint did not return primal/dual candidate')
 try:
  q=cert_from_hint(m,box,B,list(hh.x),list(-hh.ineqlin.marginals))
 except S.Limit as e:return dict(status='unknown',reason=str(e))
 return q if q is not None else dict(status='unknown',reason='hint exact certificate rejected')
