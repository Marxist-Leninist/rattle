"""Distinct exact Dantzig/Bland and native+arbitrary-rational composite qualification.
Same frozen inputs, exact checker and total resource caps. No hidden approximation.
"""
import pathlib,json,time,sys,statistics,resource
import simplex as S,simplex_dantzig_resume as D,check as C,native_backend as N,run as R
class Hybrid:
 def __init__(self):self.native=N.Native();self.calls=[];self.fallbacks=[]
 def close(self):self.native.close()
 def __call__(self,m,box,B):
  # At most one third of remaining overall operation budget, 600k max.
  # Failed native effort is charged, never reset when switching producer.
  cap=min(600000,max(0,(B.ops-B.used_ops)//3));pv=min(500,max(0,B.pivots-B.used_pivots))
  native_budget=S.Budget(pivots=pv,ops=cap,bits=60,fill=250000)
  q=self.native(m,box,native_budget);self.calls.append(dict(engine='native',**self.native.calls[-1]))
  B.used_pivots+=native_budget.used_pivots;B.used_ops+=native_budget.used_ops;B.max_bits=max(B.max_bits,native_budget.max_bits);B.max_fill=max(B.max_fill,native_budget.max_fill)
  if q['status']!='unknown':return q
  if q.get('reason') in ('native unexpected arithmetic state','native malformed'):raise RuntimeError(q)
  self.fallbacks.append(q.get('reason'))
  before=(B.used_pivots,B.used_ops);r=D.lp(m,box,B);self.calls.append(dict(engine='arbitrary_rational_sparse',status=r['status'],reason=r.get('reason'),pivots=B.used_pivots-before[0],charged_rational_ops=B.used_ops-before[1]))
  return r
class Dantzig:
 def __init__(self):self.calls=[]
 def close(self):pass
 def __call__(self,m,box,B):
  r=D.lp(m,box,B);self.calls.append(dict(engine='arbitrary_rational_sparse_dantzig',status=r['status'],reason=r.get('reason')));return r
def main():
 mode=sys.argv[1] if len(sys.argv)>1 else 'pilot';arm=sys.argv[2] if len(sys.argv)>2 else 'hybrid'
 assert mode in ('pilot','heldout') and arm in ('hybrid','dantzig')
 engine=Hybrid() if arm=='hybrid' else Dantzig();cases=[f for f in R.FIX if (f['family'] in R.PILOT)==(mode=='pilot')];rows=[]
 prior=[json.loads(x) for x in pathlib.Path('hybrid-heldout.jsonl').read_text().splitlines()]
 assert mode=='heldout' and arm=='hybrid' and len(prior)==15
 done={r['family'] for r in prior};cases=[f for f in cases if f['family'] not in done]
 with pathlib.Path('hybrid-heldout-resume.jsonl').open('x') as out:
  for f in cases:
   m=S.model(f['c'],f['A'],f['b'],f['bounds'],f['integer']);h=R.highs(m);start=len(engine.calls);r=R.run_case(m,f,engine,arm,h)
   r.update(family=f['family'],kind=f['kind'],variables=len(m['c']),rows=len(m['A']),nnz=sum(map(len,m['A'])),highs=h,producer_calls=engine.calls[start:])
   out.write(json.dumps(r,default=R.jsonify)+'\n');out.flush();rows.append(r)
   print(f['family'],r['result']['status'],r['result']['lower'],r['result']['arithmetic'],r['total_seconds'],flush=True)
 engine.close()
 statuses={}
 for r in rows:
  k=r['result']['status'];statuses[k]=statuses.get(k,0)+1
 summ=dict(mode=mode,arm=arm,cases=len(rows),statuses=statuses,known_lp_infeasible_certified=sum(r['kind']!='mixed' and r['result']['status'] in ('optimal_certified','infeasible_certified') for r in rows),known_total=sum(r['kind']!='mixed' for r in rows),negative_controls=sum(r['negative_controls'] for r in rows),fallbacks=getattr(engine,'fallbacks',[]),peak_parent_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 pathlib.Path('hybrid-heldout-resume-SUMMARY.json').write_text(json.dumps(summ,indent=2));print(summ,flush=True)
if __name__=='__main__':main()
