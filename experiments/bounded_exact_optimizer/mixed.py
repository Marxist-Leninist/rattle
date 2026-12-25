"""Exact bounded mixed-integer LP by integer-domain exhaustion + rational LP certificates.
This is complete for the admitted finite small domain, not an industrial MILP engine.
"""
from fractions import Fraction as F
from itertools import product
from math import prod
import optimizer as o
import verify as v
def make(c,A,b,bounds,integer):
 m=o.model(c,A,b,bounds,'lp')
 if not isinstance(integer,list) or len(integer)!=len(c) or any(type(x)!=bool for x in integer):raise o.ModelError("integrality flags")
 I=[i for i,x in enumerate(integer) if x];C=[i for i,x in enumerate(integer) if not x]
 if not I or not C or len(C)>4 or len(c)>7:raise o.ModelError("mixed dimension")
 for i in I:
  l,u=m['bounds'][i]
  if l.denominator!=1 or u.denominator!=1 or u-l>16:raise o.ModelError("integer bounds")
 if prod(int(m['bounds'][i][1]-m['bounds'][i][0])+1 for i in I)>4096:raise o.LimitError("integer assignments")
 m['integer']=integer;return m
def sub(m,assignment):
 I=[i for i,x in enumerate(m['integer']) if x];C=[i for i,x in enumerate(m['integer']) if not x]
 # Construct directly from existing exact bounded coefficients; RHS shift may
 # have a larger numerator than parser inputs, but bounded assignment proof is exact.
 A=[[r[j] for j in C] for r in m['A']];b=[b-sum(r[i]*x for i,x in zip(I,assignment)) for r,b in zip(m['A'],m['b'])]
 c=[m['c'][i] for i in C];bounds=[m['bounds'][i] for i in C]
 sm=dict(c=c,A=A,b=b,bounds=bounds,kind='lp',q=[],names=[m['names'][i] for i in C])
 offset=sum(m['c'][i]*x for i,x in zip(I,assignment))
 return sm,offset
def solve(m):
 I=[i for i,x in enumerate(m['integer']) if x];C=[i for i,x in enumerate(m['integer']) if not x]
 axes=[range(int(m['bounds'][i][0]),int(m['bounds'][i][1])+1) for i in I]
 best=None;bx=None;proof=[]
 for a in product(*axes):
  s,offset=sub(m,a);r=o.lp(s);proof.append({'assignment':list(a),'lp':r})
  if r['status']=='optimal':
   score=r['objective']+offset
   if best is None or score>best:
    best=score;out=[None]*len(m['c'])
    for i,x in zip(I,a):out[i]=F(x)
    for i,x in zip(C,r['x']):out[i]=x
    bx=out
 if best is None:return dict(status='infeasible',proof=proof)
 return dict(status='optimal',objective=best,x=bx,proof=proof)
def verify(m,r):
 # Independent enumeration and RHS calculation, exact per-assignment LP certificates.
 I=[i for i,x in enumerate(m['integer']) if x];C=[i for i,x in enumerate(m['integer']) if not x]
 expected=set(product(*(range(int(m['bounds'][i][0]),int(m['bounds'][i][1])+1) for i in I)))
 seen=set();best=None
 for row in r['proof']:
  a=tuple(row['assignment']);v.need(a in expected and a not in seen,"mixed assignment coverage");seen.add(a)
  xdict=dict(zip(I,a));A=[];b=[]
  for coeff,rhs in zip(m['A'],m['b']):
   rhs=rhs-sum(coeff[j]*xdict[j] for j in I);A.append([coeff[j] for j in C]);b.append(rhs)
  sm=dict(c=[m['c'][j] for j in C],A=A,b=b,bounds=[m['bounds'][j] for j in C],kind='lp',q=[],names=[m['names'][j] for j in C])
  v.verify(sm,row['lp'])
  if row['lp']['status']=='optimal':
   z=row['lp']['objective']+sum(m['c'][j]*xdict[j] for j in I);best=z if best is None else max(best,z)
 v.need(seen==expected,"missing integer assignment")
 if best is None:v.need(r['status']=='infeasible',"mixed status")
 else:
  v.need(r['status']=='optimal' and v.pr(m,r['x'])==r['objective']==best,"mixed optimality")
  v.need(all(r['x'][j].denominator==1 for j in I),"mixed integrality")
 return True
