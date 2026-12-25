"""Independent exact resolution of floating-point reference discrepancy.
Frozen solver, parser, certificate checker and problem set unchanged.
"""
import sys,json,pathlib,copy,time,math,struct
sys.path.insert(0,'..')
import optimizer as O,verify, mixed
from fractions import Fraction as F
from itertools import product
import run_native as R
from scipy.optimize import milp
D=pathlib.Path('.')
def exact(m):
 if all(m['integer']):
  q=O.model(m['c'],m['A'],m['b'],m['bounds'],'integer')
  best=None;bx=None
  for x in product(*[range(lo,hi+1) for lo,hi in m['bounds']]):
   if O.feasible(q,x):
    y=O.obj(q,x)
    if best is None or y>best:best=y;bx=x
  return best,bx,'enumerate_integer'
 if not any(m['integer']):
  q=O.model(m['c'],m['A'],m['b'],m['bounds'],'lp');r=O.lp(q);assert verify.verify(q,r)
  return r.get('objective'),r.get('x'),'independent_rational_lp'
 q=mixed.make(m['c'],m['A'],m['b'],m['bounds'],m['integer']);r=mixed.solve(q);assert mixed.verify(q,r)
 return r.get('objective'),r.get('x'),'independent_integer_partition_rational_lp'
def check(r,truth):
 if truth is None:assert r['lower'] is None and r['status'] in ('unknown','infeasible_certified')
 else:
  assert r['upper'] is not None and r['upper']>=truth
  if r['lower'] is not None:assert r['lower']<=truth
  if r['status']=='optimal_certified':assert r['lower']==truth==r['upper']
def main():
 s=R.Native();rows=[];negative=0;highs_discrepancies=[];cases=R.FIX[28:]
 for f in cases:
  m=f['model'];t=time.monotonic();truth,x,method=exact(m);rt=time.monotonic()-t
  res_hi=[]
  c,i,b,co=R.problem(m)
  for presolve in (True,False):
   t=time.monotonic();h=milp(c,integrality=i,bounds=b,constraints=co,options={'time_limit':5,'mip_rel_gap':0,'presolve':presolve});dt=time.monotonic()-t
   value=-h.fun if h.status==0 else None
   diff=(value-float(truth)) if truth is not None and value is not None else None
   if diff is not None and abs(diff)>1e-8:highs_discrepancies.append(dict(case=f['family'],presolve=presolve,delta=diff))
   res_hi.append(dict(presolve=presolve,status=int(h.status),objective=value,witness=h.x.tolist() if h.x is not None else None,delta_from_exact=diff,seconds=dt))
  rr=[]
  for budget in (0,1,300):
   raw,r,sol,ver,total=R.native_call(s,m,budget);check(r,truth)
   for off,fmt,value in [(1,'<B',3 if raw[1]!=3 else 2),(4,'<Q',r['expanded']+1),(44,'<q',int.from_bytes(raw[44:52],'little',signed=True)+1000)]:
    b=bytearray(raw);struct.pack_into(fmt,b,off,value)
    try:R.V.checked(m,b,budget);raise RuntimeError('forged field accepted')
    except R.V.Rejected:negative+=1
   try:R.V.checked(m,raw[:-1],budget);raise RuntimeError('truncated tree accepted')
   except R.V.Rejected:negative+=1
   rr.append(dict(budget=budget,solve_s=sol,verify_s=ver,total_s=total,certificate_hex=raw.hex(),**r))
  rows.append(dict(family=f['family'],truth_exact=truth,exact_x=x,reference_method=method,reference_seconds=rt,highs_diagnostics=res_hi,results=rr));print(f['family'],rr[-1]['status'],truth,rt,flush=True)
 s.close()
 summary=dict(cases=len(rows),certified=sum(r['results'][-1]['status'] in ('optimal_certified','infeasible_certified') for r in rows),negative_controls=negative,highs_discrepancies=highs_discrepancies,results=rows)
 D.joinpath('HELDOUT_EXACT_RESULTS.json').write_text(json.dumps(summary,default=str,indent=2));print({k:v for k,v in summary.items() if k!='results'},flush=True)
if __name__=='__main__':main()
