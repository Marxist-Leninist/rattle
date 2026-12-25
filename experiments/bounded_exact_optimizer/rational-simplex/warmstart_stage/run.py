"""Frozen independent warm-start qualification; no native fallback silently included."""
import sys,pathlib,json,time,resource,copy
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent.parent))
import simplex as S,check as C
from warm import lp,cert_from_hint
from fractions import Fraction as F
P=pathlib.Path('warmstart_stage')
fix=json.loads((P/'FRESH.json').read_text())
with (P/'results.jsonl').open('x') as out:
 for f in fix:
  m=S.model(f['c'],f['A'],f['b'],f['bounds'],f['integer']);box=m['bounds'];n=len(m['c'])
  if f['kind']=='known_lp':
   v=F(f['known_objective']);assert C.lp(m,dict(status='optimal',x=list(map(F,f['known_x'])),objective=v,certificate={'dual':list(map(F,f['known_dual']))}))
  else:assert C.lp(m,dict(status='infeasible',certificate={'farkas':list(map(F,f['known_farkas']))}))
  B=S.Budget(1500,2000000,512,250000);tele=[];t=time.monotonic();q=S.milp(m,100,B,lambda a,b,c:lp(a,b,c,tele));mid=time.monotonic();assert C.milp(m,q);end=time.monotonic()
  if q['status']=='optimal_certified':assert f['kind']=='known_lp' and q['lower']==v
  if f['kind']=='known_infeasible':assert q['status']=='unknown' # hint-only has no Farkas reconstruction
  # Independently corrupted status/bounds/frontier controls, never trust hint.
  neg=0
  for k,z in [('status','optimal_certified' if q['status']!='optimal_certified' else 'feasible_unproven'),('upper',(q['upper'] or 0)+1),('expanded',q['expanded']+1),('frontier_count',q['frontier_count']+1)]:
   r=copy.deepcopy(q);r[k]=z
   try:C.milp(m,r);raise RuntimeError('forged certificate accepted')
   except C.Rejected:neg+=1
  # Wildly wrong hint: empty/incorrect active set must never become uncertified optimum.
  z=cert_from_hint(m,box,S.Budget(1500,2000000,512,250000),[1e6]*n,[0.0]*(len(m['A'])+2*n));assert z is None
  row=dict(family=f['family'],result=q,hints=tele,solve_and_proof_seconds=mid-t,verify_seconds=end-mid,total_seconds=end-t,negative_controls=neg,wrong_hint_abstained=True,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
  out.write(json.dumps(row,default=str)+'\n');out.flush();print(f['family'],q['status'],q['lower'],q['arithmetic'],row['total_seconds'],flush=True)
