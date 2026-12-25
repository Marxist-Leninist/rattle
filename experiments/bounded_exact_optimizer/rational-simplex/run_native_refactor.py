"""Actual arbitrary-width native simplex pilot, no silent fallback.
Resource units: charged dynamic limb operations, distinct from Python rational ops.
"""
import pathlib,json,time,resource,collections,sys
import simplex as S,check as C,native_big_backend as N,run as R
P=pathlib.Path('.')
PILOT=['KKT_sparse_10_0','KKT_sparse_20_0','KKT_sparse_30_1','KKT_sparse_50_0','KKT_sparse_50_1','infeasible_sparse_50_0','assignment_16','fixed_charge_10']
def main():
 arm=sys.argv[1]; mode=sys.argv[2]; assert arm in ('base','opt','sparse','revised','refactor') and mode in ('pilot','heldout','fresh','focus','remaining');
 be=N.BigNative(path='./native_big/rational-simplex-big' if arm=='base' else ('./native_big_opt/rational-simplex-big-opt' if arm=='opt' else ('./native_big_sparse/rational-simplex-big-sparse' if arm=='sparse' else ('./native_revised_stage/rational-simplex-revised-eta' if arm=='revised' else './native_revised_refactor/rational-simplex-revised-refactor'))),cells=250000,bitcap=512);rows=[]
 fixtures=R.FIX if mode!='fresh' else json.loads(pathlib.Path('native_big_sparse/FRESH_FIXTURES.json').read_text())
 names=PILOT if mode=='pilot' else [f['family'] for f in fixtures if f['family'] not in R.PILOT]
 if mode=='focus':names=['KKT_sparse_50_'+str(i) for i in range(6)]
 if mode=='remaining':names=[f for f in names if f not in ['KKT_sparse_50_'+str(i) for i in range(6)]]
 prefix='native_revised_refactor/'+arm+'-'+mode
 with P.joinpath(prefix+'.jsonl').open('x') as out:
  for name in names:
   f=next(x for x in fixtures if x['family']==name);m=S.model(f['c'],f['A'],f['b'],f['bounds'],f['integer'])
   truth=R.known(m,f);h=R.highs(m);start=len(be.calls);B=S.Budget(pivots=1500,ops=100000000,bits=512,fill=250000)
   t=time.monotonic();r=S.milp(m,100,B,be);mid=time.monotonic();assert C.milp(m,r);end=time.monotonic();R.truth_check(r,truth,h)
   q=S.milp(m,0,S.Budget(pivots=0,ops=0));assert C.milp(m,q);R.truth_check(q,truth,h)
   # Four independent tampered status/count/bound/frontier controls.
   import copy
   neg=0
   for k,v in [('status','optimal_certified' if r['status']!='optimal_certified' else 'feasible_unproven'),('upper',(r['upper'] or 0)+1),('expanded',r['expanded']+1),('frontier_count',r['frontier_count']+1)]:
    z=copy.deepcopy(r);z[k]=v
    try:C.milp(m,z);raise RuntimeError('invalid proof accepted')
    except C.Rejected:neg+=1
   record=dict(family=name,variables=len(m['c']),kind=f['kind'],result=r,cutoff=q,highs=h,solve_and_proof_seconds=mid-t,verify_seconds=end-mid,total_seconds=end-t,negative_controls=neg,native_calls=be.calls[start:])
   out.write(json.dumps(record,default=R.jsonify)+'\n');out.flush();rows.append(record)
   print(name,r['status'],r['lower'],r['arithmetic'],record['total_seconds'],flush=True)
 be.close()
 summary=dict(cases=len(rows),statuses=dict(collections.Counter(r['result']['status'] for r in rows)),negative_controls=sum(r['negative_controls'] for r in rows),known_lp_infeasible_certified=sum(r['kind']!='mixed' and r['result']['status'] in ('optimal_certified','infeasible_certified') for r in rows),known_total=sum(r['kind']!='mixed' for r in rows),peak_parent_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 P.joinpath(prefix+'-SUMMARY.json').write_text(json.dumps(summary,indent=2));print(summary,flush=True)
if __name__=='__main__':main()
