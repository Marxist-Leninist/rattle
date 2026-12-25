import sys,pathlib,json,copy,random
sys.path.insert(0,'..')
import optimizer as O,verify as V
import bounded_search as B,check_status as C
from itertools import product
R=random.Random(76083)
fixed=[
 ('signed_negative',O.model([-5,-7],[[1,1],[-1,-1]],[2,-1],[[0,1],[0,1]],'integer'),[1,0]),
 ('zero_objective',O.model([0,0],[],[],[[0,2],[0,2]],'integer'),None),
 ('unknown',O.model([1,1],[[1,1],[-1,-1]],[1,-1],[[0,1],[0,1]],'integer'),None),
 ('infeasible',O.model([1,1],[[1]],[-1],[[0,1]],'integer') if False else O.model([1],[[1]],[-1],[[0,1]],'integer'),None),
 ('fractional_gap_signed',O.model([-5,-2],[[1,1],[-1,-1]],[1,-1],[[0,1],[0,1]],'integer'),[1,0]),
 ('zero_lower_positive_upper',O.model([1,2],[[1,1]],[1],[[0,1],[0,1]],'integer'),[0,0])]
models=fixed[:]
for i in range(80):
 n=R.randint(2,7);c=[R.randint(-10,10) for _ in range(n)];A=[[R.randint(-4,4) for _ in range(n)] for j in range(3)];b=[R.randint(-5,10) for j in range(3)]
 models.append((f'random_{i}',O.model(c,A,b,[[0,1]]*n,'integer'),None))
def brute(m):
 v=[O.obj(m,x) for x in product(*[range(l,u+1) for l,u in m['bounds']]) if O.feasible(m,x)]
 return max(v) if v else None
rows=[];neg=0;counts={}
for title,m,seed in models:
 truth=brute(m);cases=[]
 for budget in [0,1,3,16,5000]:
  r=B.solve(m,budget,seed);assert C.check(m,r);s=r['status'];counts[s]=counts.get(s,0)+1
  if truth is None:assert r['lower'] is None and s in ('unknown','infeasible_certified')
  else:
   assert r['upper'] is not None and r['upper']>=truth
   if r['lower'] is not None:assert r['lower']<=truth
   if s=='optimal_certified':assert r['lower']==r['upper']==truth
  if budget==5000:assert s==('infeasible_certified' if truth is None else 'optimal_certified')
  # Tamper each consequential output; verifier must not merely trust fields.
  for key,new in [('status','optimal_certified' if s!='optimal_certified' else 'feasible_unproven'),('upper',(r['upper'] or 0)+100),('absolute_gap',(r['absolute_gap'] or 0)+10),('frontier_count',r['frontier_count']+1),('expanded',r['expanded']+1)]:
   z=copy.deepcopy(r);z[key]=new
   try:C.check(m,z);raise RuntimeError('forged status accepted')
   except V.Rejected:neg+=1
  cases.append({k:v for k,v in r.items() if k!='proof'})
 rows.append(dict(case=title,exact_truth=truth,cases=cases if title.startswith('random_')==False else [cases[0],cases[-1]]))
assert all(k in counts for k in ('optimal_certified','infeasible_certified','feasible_unproven','unknown'))
pathlib.Path('STATUS_RESULTS.json').write_text(json.dumps(dict(cases=rows,status_counts=counts,negative_controls=neg,relative_gap_denominator='max(1,abs(incumbent))'),indent=2))
print(counts,neg)
