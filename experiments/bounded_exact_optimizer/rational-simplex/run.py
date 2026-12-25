"""Qualified larger exact LP/MIP benchmark. Frozen known primal/dual truth and heldout families."""
import simplex as S,check as C,native_backend as N
from fractions import Fraction as F
from scipy.optimize import milp,linprog,Bounds,LinearConstraint
import os,pathlib,json,statistics,math,time,sys,copy,hashlib,resource
import numpy as np
P=pathlib.Path('.');FIX=json.loads((P/'FIXTURES.json').read_text())
PILOT=set([f'KKT_sparse_{n}_{i}' for n in (10,20,30,50) for i in (0,1)]+[f'infeasible_sparse_{n}_0' for n in (10,20,30,50)]+['fixed_charge_10','assignment_16','set_cover_10','signed_mixed_12'])
def jsonify(x):
 if isinstance(x,F):return str(x)
 raise TypeError(type(x))
def highs(m):
 n=len(m['c']);A=np.zeros((len(m['A']),n))
 for i,r in enumerate(m['A']):
  for j,z in r.items():A[i,j]=float(z)
 c=-np.asarray(m['c'],dtype=float);b=np.asarray(m['b'],dtype=float);bounds=np.asarray(m['bounds'],dtype=float);tt=time.monotonic()
 if any(m['integer']):r=milp(c,integrality=np.asarray(m['integer'],dtype=int),bounds=Bounds(*bounds.T),constraints=LinearConstraint(A,-np.inf,b) if len(A) else None,options={'time_limit':5,'mip_rel_gap':0})
 else:r=linprog(c,A_ub=A if len(A) else None,b_ub=b if len(A) else None,bounds=bounds,method='highs',options={'time_limit':5})
 return dict(status=int(r.status),objective=-r.fun if r.status==0 else None,seconds=time.monotonic()-tt)
def known(m,f):
 if f['kind']=='known_lp':
  x=list(map(F,f['known_x']));y=list(map(F,f['known_dual']));v=F(f['known_objective']);assert C.lp(m,dict(status='optimal',x=x,objective=v,certificate={'dual':y}));return v
 if f['kind']=='known_infeasible':
  assert C.lp(m,dict(status='infeasible',certificate={'farkas':list(map(F,f['known_farkas']))}));return None
 if 'known_feasible' in f:assert S.good(m,list(map(F,f['known_feasible'])))
 return 'unknown'
def truth_check(r,truth,hi):
 if truth!='unknown':
  if truth is None:assert r['lower'] is None and r['status'] in ('infeasible_certified','unknown')
  else:
   assert r['upper'] is not None and r['upper']>=truth and (r['lower'] is None or r['lower']<=truth)
   if r['status']=='optimal_certified':assert r['lower']==truth
 # HiGHS approximations diagnostic only; independent exact certificates govern status.
 if hi['status']==0 and r['lower'] is not None and r['status']=='optimal_certified':return float(r['lower'])-hi['objective']
 return None
def run_case(m,f,backend,arm,hi):
 B=S.Budget(pivots=3000,ops=2000000,bits=512,fill=250000)
 st=time.monotonic();r=S.milp(m,100,B,backend);mid=time.monotonic();assert C.milp(m,r);et=time.monotonic()
 truth=known(m,f);delta=truth_check(r,truth,hi)
 # Frozen cutoff with no LP calls; valid signed upper/unknown or feasible.
 q=S.milp(m,0,S.Budget(pivots=0,ops=0));assert C.milp(m,q);truth_check(q,truth,hi)
 neg=0
 for k,v in [('status','optimal_certified' if r['status']!='optimal_certified' else 'feasible_unproven'),('upper',(r['upper'] or 0)+1),('expanded',r['expanded']+1),('frontier_count',r['frontier_count']+1)]:
  z=copy.deepcopy(r);z[k]=v
  try:C.milp(m,z);raise RuntimeError('invalid certificate accepted')
  except C.Rejected:neg+=1
 return dict(arm=arm,result=r,cutoff=q,solve_and_proof_seconds=mid-st,independent_verify_seconds=et-mid,total_seconds=et-st,highs_delta=delta,negative_controls=neg)
def main():
 mode=sys.argv[1] if len(sys.argv)>1 else 'pilot';arm=sys.argv[2] if len(sys.argv)>2 else 'python'
 if mode not in ('pilot','heldout') or arm not in ('python','native'):raise ValueError('mode')
 cases=[f for f in FIX if (f['family'] in PILOT)==(mode=='pilot')]
 backend=N.Native() if arm=='native' else None;rows=[]
 path=P/f'{arm}-{mode}.jsonl'
 with path.open('x') as out:
  for f in cases:
   m=S.model(f['c'],f['A'],f['b'],f['bounds'],f['integer']);h=highs(m);start=len(backend.calls) if backend else 0
   r=run_case(m,f,backend,arm,h);r.update(family=f['family'],kind=f['kind'],variables=len(m['c']),rows=len(m['A']),nnz=sum(map(len,m['A'])),highs=h,native_calls=backend.calls[start:] if backend else None)
   out.write(json.dumps(r,default=jsonify)+'\n');out.flush();rows.append(r)
   print(f['family'],r['result']['status'],r['result']['lower'],r['result']['arithmetic'],r['total_seconds'],flush=True)
 if backend:backend.close()
 statuses={}
 for r in rows:
  k=r['result']['status'];statuses[k]=statuses.get(k,0)+1
 summ=dict(mode=mode,arm=arm,cases=len(rows),statuses=statuses,known_lp_infeasible_certified=sum(r['kind']!='mixed' and r['result']['status'] in ('optimal_certified','infeasible_certified') for r in rows),known_total=sum(r['kind']!='mixed' for r in rows),negative_controls=sum(r['negative_controls'] for r in rows),peak_parent_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 P.joinpath(f'{arm}-{mode}-SUMMARY.json').write_text(json.dumps(summ,indent=2));print(summ,flush=True)
if __name__=='__main__':main()
