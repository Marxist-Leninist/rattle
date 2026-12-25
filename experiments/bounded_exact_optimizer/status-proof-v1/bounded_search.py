"""Budgeted exact integer/QUBO search with independently checkable frontier.
No approximate optimum relabeling; signed objective gap uses explicit denominator.
"""
from fractions import Fraction
import optimizer as O
def solve(m,node_budget,seed=None):
 if m['kind']=='lp' or type(node_budget)!=int or not 0<=node_budget<=500000:raise O.ModelError("bounded integer search")
 best=bx=None;expanded=0
 if seed is not None:
  if not O.feasible(m,seed):raise O.ModelError("invalid incumbent")
  bx=list(seed);best=O.obj(m,seed)
 # Cheap feasible candidates, never assume constraints satisfied.
 for x in ([l for l,u in m['bounds']],[u for l,u in m['bounds']]):
  if O.feasible(m,x):
   q=O.obj(m,x)
   if best is None or q>best:best=q;bx=x
 degree=[sum(abs(r[i]) for r in m['A'])+abs(m['c'][i])+sum(abs(w) for a,b,w in m['q'] if i in (a,b)) for i in range(len(m['c']))]
 def walk(box):
  nonlocal best,bx,expanded
  lo,upper=O.intervals(m,box)
  for i,(x,b) in enumerate(zip(lo,m['b'])):
   if x>b:return ['infeasible',i]
  if best is not None and upper<=best:return ['bound',upper]
  if expanded>=node_budget:return ['open',upper]
  expanded+=1
  active=[i for i,(l,u) in enumerate(box) if l<u]
  if not active:
   x=[l for l,u in box];z=O.obj(m,x)
   if best is None or z>best:best=z;bx=x
   return ['leaf',z]
  i=max(active,key=lambda i:(degree[i],box[i][1]-box[i][0],-i));l,u=box[i];k=(l+u)//2
  a=box[:];a[i]=(l,k);b=box[:];b[i]=(k+1,u)
  if m['c'][i]>=0:right=walk(b);left=walk(a)
  else:left=walk(a);right=walk(b)
  return ['split',i,k,left,right]
 tree=walk(m['bounds'][:])
 # Convert any final incumbent-dominated frontier into certified bound nodes.
 def close(t):
  if t[0]=='split':return ['split',*t[1:3],close(t[3]),close(t[4])]
  if t[0]=='open' and best is not None and t[1]<=best:return ['bound',t[1]]
  return t
 tree=close(tree);open_bounds=[]
 def fronts(t):
  if t[0]=='split':fronts(t[3]);fronts(t[4])
  elif t[0]=='open':open_bounds.append(t[1])
 fronts(tree)
 if not open_bounds:
  status='optimal_certified' if best is not None else 'infeasible_certified'
 else:status='feasible_unproven' if best is not None else 'unknown'
 upper=max([best]+open_bounds) if best is not None else max(open_bounds) if open_bounds else None
 gap=upper-best if best is not None else None
 # "relative gap" is explicitly normalized by max(1,|incumbent|).
 # This remains defined for zero or negative signed objective.
 rel=Fraction(gap,max(1,abs(best))) if gap is not None else None
 return dict(status=status,x=bx,lower=best,upper=upper,absolute_gap=gap,relative_gap=str(rel) if rel is not None else None,frontier_count=len(open_bounds),expanded=expanded,budget=node_budget,proof=tree)
