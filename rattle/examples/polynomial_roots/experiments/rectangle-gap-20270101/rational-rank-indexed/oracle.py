from fractions import Fraction as Q
from itertools import product
import json
values=[Q(-2,3),Q(-1,2),Q(0),Q(1,2),Q(2,4),Q(7,3)]
counts=dict(lists=0,pairs=0,mutated_index_disagreement=0,equal_rank_pairs=0)
for n in range(5):
 for p in product(values,repeat=n):
  vals=sorted(set(p));reps=[p.index(x) for x in vals];ranks=[vals.index(x) for x in p]
  assert len(reps)<=n and len(ranks)==n
  mapped=[p[r] for r in reps]
  assert all(mapped[k]<mapped[k+1] for k in range(len(mapped)-1))
  assert all(p[i]==mapped[ranks[i]] for i in range(n))
  counts['lists']+=1
  for i,j in product(range(n),repeat=2):
   assert (p[i]<=p[j])==(ranks[i]<=ranks[j]);counts['pairs']+=1
   counts['equal_rank_pairs']+=ranks[i]==ranks[j]
  if n:counts['mutated_index_disagreement']+=mapped!=[p[0]]*len(mapped)
assert counts['mutated_index_disagreement'] and counts['equal_rank_pairs']
print(json.dumps(counts,sort_keys=True))
