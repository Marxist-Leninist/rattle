"""Diagnostic only on existing frozen cap cases. Exact independent B&B checker.
New independent holdout selection requires separate freeze before tuning.
"""
from pathlib import Path
import sys,json,time,resource
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import simplex as S,check as C,run as R
from revised import lp
arm=sys.argv[1];assert arm in ('eta','refactor');refresh=0 if arm=='eta' else 32
names=[f'KKT_sparse_50_{i}' for i in range(6)]
# Candidate charges rational arithmetic and integer arithmetic, not comparable to native limb steps.
with Path('revised_sparse_stage/'+arm+'-focus.jsonl').open('x') as out:
 for name in names:
  f=next(f for f in R.FIX if f['family']==name);m=S.model(f['c'],f['A'],f['b'],f['bounds'],f['integer'])
  truth=R.known(m,f);B=S.Budget(1500,2000000,512,250000);h=R.highs(m)
  t=time.monotonic();q=S.milp(m,100,B,lambda a,b,c:lp(a,b,c,refresh));mid=time.monotonic();assert C.milp(m,q);end=time.monotonic();R.truth_check(q,truth,h)
  row=dict(family=name,result=q,solve_and_proof_seconds=mid-t,verify_seconds=end-mid,total_seconds=end-t,highs=h,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
  out.write(json.dumps(row,default=R.jsonify)+'\n');out.flush();print(name,q['status'],q['lower'],q['arithmetic'],row['total_seconds'],flush=True)
