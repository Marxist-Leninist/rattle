from ctmc_oracle import *
def cond(state,i):
 a=1+((i+sum((j+1)*(v+1) for j,v in enumerate(state) if v>=0))%4)
 return [F(a,5),F(5-a,5)]
cases=0
for T in (1,2,3):
 for t in (F(1,2),F(1),F(2)):
  d=distribution(T,2,[1]*T,t,cond,K=40)
  for x in product(range(2),repeat=T):
   c=conditional_complete(d,x)
   true=forward_dp(x,2,cond)
   # Equal independent reveal clocks: ordering uniform given all clocks complete.
   assert c['sequence_given_complete'][0]<=true<=c['sequence_given_complete'][1]
   cases+=1
  e=d['event'](lambda s:all(v>=0 for v in s))
  lo,hi=exp_pos_bounds(t)
  exact_bound=((1-1/lo)**T,(1-1/hi)**T)
  assert max(e[0],exact_bound[0])<=min(e[1],exact_bound[1])
# Unequal rates: exact normalized state intervals still valid, no uniform-order claim.
d=distribution(3,2,[F(1),F(2),F(1,2)],F(1),cond,K=40)
assert d['tail_hi']<F(1,10**20)
print('CTMC_ORACLE_PASS',cases,'conditional finite CT sequence intervals against independent equal-clock DP; unfinished state probability retained; unequal rate normalized enclosure')
print('T3 unequal rates Poisson tail upper',float(d['tail_hi']))
try:distribution(2,2,[1,0],1,cond);raise AssertionError('invalid rate')
except ValueError:pass
try:transition((-1,-1),2,[1,1],cond,F(1));raise AssertionError('invalid intensity')
except ValueError:pass
try:conditional_complete(distribution(2,2,[1,1],0,cond),(1,1));raise AssertionError('zero completion')
except ValueError:pass
print('3 malformed CT controls rejected')
