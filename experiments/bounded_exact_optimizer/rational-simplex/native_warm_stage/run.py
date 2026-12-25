"""Actual numerical hint + native reconstruction, exact checker, no fallback."""
import sys,pathlib,json,time,resource,copy,math
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent.parent))
import simplex as S,check as C,numpy as np
from scipy.optimize import linprog
from backend import WarmNative
from fractions import Fraction as F
P=pathlib.Path('native_warm_stage');fix=json.loads((P/'FRESH.json').read_text())
be=WarmNative()
def provider(m,box,B,tele):
 A,b=C.rows(m,box);n=len(m['c']);t=time.monotonic()
 if n*len(A)>B.fill:return dict(status='unknown',reason='hint workspace cap')
 aa=np.zeros((len(A),n))
 for i,row in enumerate(A):
  for j,v in row.items():aa[i,j]=float(v)
 h=linprog(-np.array([float(z) for z in m['c']]),A_ub=aa,b_ub=np.array([float(v) for v in b]),bounds=[(None,None)]*n,method='highs',options={'time_limit':2})
 dt=time.monotonic()-t;tele.append(dict(hint_status=int(h.status),hint_seconds=dt))
 if h.status!=0:return dict(status='unknown',reason='hint did not return primal/dual candidate')
 x=list(h.x);y=list(-h.ineqlin.marginals)
 if not all(math.isfinite(v) for v in x+y):return dict(status='unknown',reason='invalid numerical hint')
 resid=[abs(float(rhs)-sum(float(a)*x[j] for j,a in row.items()))/(1+abs(float(rhs))) for row,rhs in zip(A,b)]
 ids=[i for i,v in enumerate(resid) if v<=1e-6];ids.sort(key=lambda i:(0 if y[i]>1e-8 else 1,-y[i] if y[i]>1e-8 else resid[i],i))
 t=time.monotonic();q=be(m,box,B,ids);tele[-1]['native_and_internal_check_seconds']=time.monotonic()-t
 return q
with (P/'results.jsonl').open('x') as out:
 for f in fix:
  m=S.model(f['c'],f['A'],f['b'],f['bounds'],f['integer']);n=len(m['c'])
  if f['kind']=='known_lp':
   v=F(f['known_objective']);assert C.lp(m,dict(status='optimal',x=list(map(F,f['known_x'])),objective=v,certificate={'dual':list(map(F,f['known_dual']))}))
  else:assert C.lp(m,dict(status='infeasible',certificate={'farkas':list(map(F,f['known_farkas']))}))
  B=S.Budget(1500,100000000,512,250000);tele=[];start=len(be.calls);t=time.monotonic();q=S.milp(m,100,B,lambda a,b,c:provider(a,b,c,tele));mid=time.monotonic();assert C.milp(m,q);end=time.monotonic()
  if q['status']=='optimal_certified':assert f['kind']=='known_lp' and q['lower']==v
  if f['kind']=='known_infeasible':assert q['status']=='unknown'
  neg=0
  for k,z in [('status','optimal_certified' if q['status']!='optimal_certified' else 'feasible_unproven'),('upper',(q['upper'] or 0)+1),('expanded',q['expanded']+1),('frontier_count',q['frontier_count']+1)]:
   q0=copy.deepcopy(q);q0[k]=z
   try:C.milp(m,q0);raise RuntimeError('forged cert accepted')
   except C.Rejected:neg+=1
  bad=be(m,m['bounds'],S.Budget(1500,100000000,512,250000),[]);assert bad['status']=='unknown'
  row=dict(family=f['family'],result=q,hints=tele,native_calls=be.calls[start:],solve_and_proof_seconds=mid-t,verify_seconds=end-mid,total_seconds=end-t,negative_controls=neg,missing_hint_abstained=True,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
  out.write(json.dumps(row,default=str)+'\n');out.flush();print(f['family'],q['status'],q['lower'],q['arithmetic'],row['total_seconds'],flush=True)
be.close()
