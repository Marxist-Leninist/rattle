"""Matched all 60 frozen instances, no cherry-picking; inclusive native proof verification."""
import run_native as R,pathlib,json,statistics,time
from fractions import Fraction as F
from scipy.optimize import milp
D=pathlib.Path('.');p=json.loads((D/'PILOT_RESULTS.json').read_text());h=json.loads((D/'HELDOUT_EXACT_RESULTS.json').read_text())
prior={r['family']:r['results'][-1] for r in p['results']+h['results']}
s=R.Native();rows=[]
for i,f in enumerate(R.FIX):
 m=f['model'];old=prior[f['family']];status=old['status'];truth=F(old['lower']) if old['lower'] is not None else None
 prob=R.problem(m);native=[];verify=[];total=[];highs=[];delta=[]
 for j in range(5):
  for arm in ('native','highs') if (i+j)%2==0 else ('highs','native'):
   if arm=='native':
    raw,r,a,b,c=R.native_call(s,m,300);assert r['status']==status and r['lower']==truth and r['upper']==truth
    native.append(a);verify.append(b);total.append(c)
   else:
    c,integ,bo,co=prob;t=time.monotonic();r=milp(c,integrality=integ,bounds=bo,constraints=co,options={'time_limit':5,'mip_rel_gap':0,'presolve':False});dt=time.monotonic()-t
    if truth is None:assert r.status==2
    else:assert r.status==0 and abs(-r.fun-float(truth))<1e-5;delta.append(-r.fun-float(truth))
    highs.append(dt)
 rows.append(dict(family=f['family'],status=status,exact_objective=str(truth) if truth is not None else None,samples={'native_solution_and_certificate':native,'independent_certificate_verify':verify,'native_inclusive':total,'highs_solver_presolve_off':highs},medians={k:statistics.median(a) for k,a in [('native',native),('verify',verify),('inclusive',total),('highs',highs)]},highs_deltas=delta))
s.close()
ratios=[r['medians']['highs']/r['medians']['inclusive'] for r in rows]
out=dict(cases=len(rows),runs_per_arm=5,highs_presolve=False,native_inclusive_faster=sum(v>1 for v in ratios),native_inclusive_slower=sum(v<=1 for v in ratios),median_ratio=statistics.median(ratios),ratio_min=min(ratios),ratio_max=max(ratios),sum_case_median_inclusive=sum(r['medians']['inclusive'] for r in rows),sum_case_median_highs=sum(r['medians']['highs'] for r in rows),rows=rows)
D.joinpath('MATCHED_GENERAL_RESULTS.json').write_text(json.dumps(out,indent=2));print({k:v for k,v in out.items() if k!='rows'})
