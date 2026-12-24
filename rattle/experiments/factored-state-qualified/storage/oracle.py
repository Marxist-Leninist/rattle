import itertools,json,random
from fractions import Fraction as F
dims=list(range(1,129))+[255,256,4096,65535]
checks=0;tight=0;mutant=0
for r,c in itertools.product(dims,repeat=2):
 for first in (False,True):
  dense=(1+first)*r*c;fact=(r*c if first else 0)+r+c
  assert dense-fact==r*c-r-c and (fact<dense)==(r+c<r*c)
  assert 0<=dense<2**64 and 0<=fact<2**64
  checks+=1;tight+=dense==fact
  if not first:mutant+=r!=fact
# Reconstruction from row/column sums: exact rank-one nonnegative 2x2 iff ad=bc,
# zero matrix simply uses zero prediction. Independent exact rational oracle.
exact=nonexact=zero=0
for a,b,c,d in itertools.product(range(9),repeat=4):
 s=a+b+c+d
 if not s:zero+=1;continue
 estimate=[F((a+b)*(a+c),s),F((a+b)*(b+d),s),F((c+d)*(a+c),s),F((c+d)*(b+d),s)]
 equal=estimate==[a,b,c,d]
 assert equal==(a*d==b*c)
 exact+=equal;nonexact+=not equal
print(json.dumps(dict(state_counts=checks,tie_cases=tight,missing_column_mutant_rejected=mutant,rank_one_exact=exact,nonrankone_not_exact=nonexact,zero_matrix=zero,scope='logical storage and exact algebra, not floating point or training quality')))
