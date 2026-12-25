from metric_oracle_v3 import *
from itertools import product
n=0
for V in (2,3):
 for T in (1,2,3,4):
  for mode in (0,1):
   def c(state,i):
    ws=[1+((i+1)*(v+1)+sum((j+1)*(a+1+mode) for j,a in enumerate(state) if a>=0)+mode)%7 for v in range(V)]
    return [F(x,sum(ws)) for x in ws]
   mass=F(0)
   for x in product(range(V),repeat=T):
    p=forward_dp(x,V,c);q=sum(enumerate_paths(x,V,c));assert p==q;mass+=p;n+=1
   assert mass==1
x=(1,0,2,1);true=forward_dp(x,3,c);old=(F(0),F(1))
for b in (0,1,4,12,24):
 r=partial_path_certificate(x,3,c,b);lo,hi=r['likelihood_lower'],r['likelihood_upper']
 assert old[0]<=lo<=true<=hi<=old[1];old=(lo,hi)
assert old==(true,true)
# Exact rational tangent numerical certificates for nonunit x.
count=0
for a in range(1,26):
 for b in range(1,26):
  x=F(a,b);l,u=log_bounds(x)
  assert u<=x-1 if x!=1 else u==0
  count+=1
# Explicit finite-draw sample can lie below true NLL, while expected NLL is upper.
q=[F(1,2),F(1,2)];p=[F(1,10),F(2,5)]
sample=neg(log_bounds(p[1]/q[1]));truth=neg(log_bounds(sum(p)))
assert sample[1]<truth[0]
assert iw_expected(p,q,1)['expected_negative_log'][0]>=truth[0]
# q omits positive posterior path: finite ELBO valid, importance biased/rejected.
r=nelbo(p,[1,0]);assert r['kl'][0]>0
try:iw_expected(p,[1,0],1);raise AssertionError('invalid support')
except ValueError:pass
print('ORACLE_V3_PASS',n,'normalization/DP sequences (V2/3,T1..4,two conditionals),',count,'rational exact log tangent enclosures, nested partial-path likelihood budget and finite-sample nonbound verified')
