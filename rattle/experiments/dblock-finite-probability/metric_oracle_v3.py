"""Exact rational finite absorbing-mask path oracle and typed metric gate.
Logs certified using rational atanh-series enclosure; no floating ranking.
Analytical identity log(x)=2 sum z^(2j+1)/(2j+1) follows from integrating
geometric series for 1/(1-z^2) on |z|<1. Formal analytic library closure not
claimed here; Rattle numeric gate separately scopes finite rational operations.
"""
from fractions import Fraction as F
from itertools import product,permutations
from math import factorial
import hashlib,json
def need(c,m):
 if not c:raise ValueError(m)
def pmf(v):
 need(type(v) in (list,tuple) and len(v)>0 and len(v)<=512,'finite support')
 q=tuple(F(x) for x in v);need(all(x>=0 for x in q) and sum(q)==1,'normalization');return q
def log_series(x,n=28):
 need(1<=x<=2 and type(n) is int and 1<=n<=128,'series domain')
 z=(x-1)/(x+1);z2=z*z;p=z;s=F(0)
 for j in range(n):s+=2*p/(2*j+1);p*=z2
 rem=2*p/((2*n+1)*(1-z2))
 return s,s+rem
def add(a,b):return a[0]+b[0],a[1]+b[1]
def neg(a):return -a[1],-a[0]
def mul(k,a):return (k*a[0],k*a[1]) if k>=0 else (k*a[1],k*a[0])
def sub(a,b):return add(a,neg(b))
def log_bounds(x,n=28):
 x=F(x);need(x>0,'positive log domain')
 if x<1:return neg(log_bounds(1/x,n))
 e=0
 while x>2:x/=2;e+=1;need(e<=4096,'log exponent cap')
 return add(log_series(x,n),mul(e,log_series(F(2),n)))
def bits(a):
 l=log_bounds(F(2))
 # interval division by strictly positive interval
 v=[a[i]/l[j] for i in (0,1) for j in (0,1)]
 return min(v),max(v)
def intervals_overlap(a,b):return max(a[0],b[0])<=min(a[1],b[1])
def weighted_log(q,p):
 need(len(q)==len(p),'weighted log shape')
 a=(F(0),F(0))
 for u,v in zip(q,p):
  if u:need(v>0,'positive conditional support');a=add(a,mul(u,log_bounds(v)))
 return a
def kl_bounds(q,p):
 q=pmf(q);p=pmf(p);need(len(q)==len(p),'KL shape')
 # log(t)<=t-1 for t>0 implies each q log(q/p)>=q-p
 # on q>0, sum >= 1-sum(p on support(q)) >=0.
 need(all(not a or b>0 for a,b in zip(q,p)),'KL infinite support')
 qlog=weighted_log(q,q);plog=weighted_log(q,p);raw=sub(qlog,plog)
 lower=1-sum(b for a,b in zip(q,p) if a)
 need(lower>=0,'normalization support')
 return max(raw[0],lower),raw[1]
def absorbing_path_prob(x,order,V,conditional):
 T=len(x);need(1<=T<=5 and 2<=V<=3 and sorted(order)==list(range(T)) and all(0<=v<V for v in x),'finite path domain')
 state=[-1]*T;w=F(1)
 for step,i in enumerate(order):
  a=pmf(conditional(tuple(state),i));need(len(a)==V,'conditional vocab')
  w*=a[x[i]]/F(T-step);state[i]=x[i]
 return w
def enumerate_paths(x,V,conditional):
 return [absorbing_path_prob(x,p,V,conditional) for p in permutations(range(len(x)))]
def forward_dp(x,V,conditional):
 T=len(x);need(1<=T<=5 and 2<=V<=3 and all(0<=v<V for v in x),'DP domain')
 cache={2**T-1:F(1)}
 def f(mask):
  if mask in cache:return cache[mask]
  S=[i for i in range(T) if mask>>i&1];state=tuple(x[i] if i in S else -1 for i in range(T))
  p=F(0)
  for i in range(T):
   if i not in S:
    q=pmf(conditional(state,i));need(len(q)==V,'conditional vocab')
    p+=q[x[i]]*f(mask|1<<i)/F(T-len(S))
  cache[mask]=p;return p
 return f(0)
def nelbo(path_joint,proposal):
 p=tuple(F(x) for x in path_joint);q=pmf(proposal)
 need(len(p)==len(q) and all(x>=0 for x in p) and 0<sum(p)<=1,'joint')
 px=sum(p);posterior=pmf([x/px for x in p]);need(all(not a or b>0 for a,b in zip(q,p)),'infinite NELBO')
 nll=neg(log_bounds(px));raw=sub(weighted_log(q,q),weighted_log(q,p));kl=kl_bounds(q,posterior)
 identity=add(nll,kl)
 need(intervals_overlap(raw,identity),'NELBO= NLL + KL enclosure')
 return dict(likelihood=px,nll=nll,nelbo=raw,kl=kl,nelbo_lower_via_kl=identity[0])
def iw_expected(path_joint,proposal,draws):
 p=tuple(F(x) for x in path_joint);q=pmf(proposal)
 need(len(p)==len(q) and sum(p)>0 and all(x>=0 for x in p) and sum(p)<=1,'joint')
 need(all(not a or b>0 for a,b in zip(p,q)),'proposal misses positive path')
 need(type(draws) is int and 1<=draws<=4 and len(q)**draws<=10000,'draw oracle bound')
 support=[i for i,a in enumerate(q) if a];loss=(F(0),F(0));mean=F(0);total=F(0)
 for ids in product(support,repeat=draws):
  prob=F(1)
  for i in ids:prob*=q[i]
  estimate=sum(p[i]/q[i] for i in ids)/draws
  need(estimate>0,'infinite expected negative log')
  total+=prob;mean+=prob*estimate;loss=add(loss,mul(prob,neg(log_bounds(estimate))))
 need(total==1 and mean==sum(p),'unbiased likelihood estimator')
 # Jensen yields expected negative log >= -log expected likelihood.
 return dict(expected_likelihood=mean,expected_negative_log=loss,nll=neg(log_bounds(sum(p))))
EXACT={'causal_ar_nll','exact_path_nll','finite_mixture_nll'}
UPPER={'nelbo_upper','iw_nelbo_upper_expectation'}
LOWER={'certified_nll_lower'}
FIELDS={'model_sha','noise_schedule_sha','bound_cert_sha','dataset_sha','split_sha','tokenizer_sha','observation_sha','units','count','target','kind','lower','upper','normalized','support_verified','selection_split','evaluation_split','draws','estimator_id'}
def metric(m):
 need(type(m) is dict and set(m)==FIELDS,'metric schema')
 for k in ('model_sha','dataset_sha','split_sha','tokenizer_sha','observation_sha'):
  need(type(m[k]) is str and len(m[k])==64 and all(c in '0123456789abcdef' for c in m[k]),'digest '+k)
 need(m['units'] in ('bytes','tokens') and type(m['count']) is int and m['count']>0,'denominator')
 need(m['target']=='induced_sequence_nll' and m['normalized'] is True and m['support_verified'] is True,'same normalized observable')
 need(m['selection_split'] in ('none','dev') and m['evaluation_split'] in ('dev','test') and not (m['evaluation_split']=='test' and m['selection_split']=='test'),'test reuse')
 k=m['kind'];need(k in EXACT|UPPER|LOWER,'typed metric')
 valid_hash=lambda x:type(x) is str and len(x)==64 and all(c in '0123456789abcdef' for c in x)
 if k in UPPER|LOWER:need(valid_hash(m['bound_cert_sha']) and bool(m['estimator_id']),'one-sided mathematical bound provenance')
 if k in {'nelbo_upper','iw_nelbo_upper_expectation','finite_mixture_nll','exact_path_nll'}:need(valid_hash(m['noise_schedule_sha']),'noise/sampler provenance')
 if k=='causal_ar_nll':need(m['noise_schedule_sha'] is None,'AR noise metadata inconsistent')
 lo=None if m['lower'] is None else F(m['lower']);hi=None if m['upper'] is None else F(m['upper'])
 need(lo is None or lo>=0,'lower');need(hi is None or hi>=0,'upper')
 if k in EXACT:need(lo is not None and hi is not None and lo<=hi,'exact point interval')
 if k in UPPER:need(lo is None and hi is not None,'upper bound only')
 if k in LOWER:need(lo is not None and hi is None,'lower bound only')
 if k in {'finite_mixture_nll','iw_nelbo_upper_expectation'}:need(type(m['draws']) is int and m['draws']>0 and bool(m['estimator_id']),'finite draw semantics')
 return (lo,hi)
def compare(a,b):
 ia,ib=metric(a),metric(b)
 if any(a[k]!=b[k] for k in ('dataset_sha','split_sha','tokenizer_sha','observation_sha','units','count','target','evaluation_split')):return 'ABSTAIN_INCOMMENSURATE'
 # A finite mixture is exact likelihood of that finite predictive model only,
 # not the exact marginal of a continuous process. No cross-target rank.
 if (a['kind']=='finite_mixture_nll') != (b['kind']=='finite_mixture_nll'):return 'ABSTAIN_ESTIMATOR_TARGET'
 if a['kind']=='finite_mixture_nll' and (a['draws'],a['estimator_id'])!=(b['draws'],b['estimator_id']):return 'ABSTAIN_ESTIMATOR_PROTOCOL'
 if ia[1] is not None and ib[0] is not None and ia[1]<ib[0]:return 'A_BETTER_CERTIFIED'
 if ib[1] is not None and ia[0] is not None and ib[1]<ia[0]:return 'B_BETTER_CERTIFIED'
 return 'ABSTAIN_OVERLAP_OR_ONE_SIDED'

def nll_interval_from_mass(p_lo,p_hi):
 p_lo,p_hi=F(p_lo),F(p_hi);need(0<=p_lo<=p_hi<=1 and p_hi>0,'likelihood interval')
 # Monotone -log reverses interval endpoints. Correctly handle lower mass 0.
 low=neg(log_bounds(p_hi))[0];high=None if p_lo==0 else neg(log_bounds(p_lo))[1]
 return max(F(0),low),high
def tighten_same_model(records):
 need(type(records) is list and records,'records')
 a=records[0];need(all(all(a[k]==b[k] for k in ('model_sha','dataset_sha','split_sha','tokenizer_sha','observation_sha','units','count','target','evaluation_split')) for b in records),'same model/observable required')
 need(not any(b['kind']=='finite_mixture_nll' for b in records),'cannot merge finite mixture with full model marginal')
 intervals=[metric(b) for b in records]
 lo=max((x[0] for x in intervals if x[0] is not None),default=None)
 hi=min((x[1] for x in intervals if x[1] is not None),default=None)
 need(lo is None or hi is None or lo<=hi,'inconsistent certified bounds')
 return lo,hi

def partial_path_certificate(x,V,conditional,budget):
 """Certified likelihood interval from subset of reveal-order paths.
    Every path prior order mass is 1/T!, conditional product≤1. This is
    valid for this explicit finite normalized reveal process, not arbitrary
    continuous diffusion. Enumerates at most budget paths."""
 T=len(x);need(1<=T<=5 and 2<=V<=3,'path scope');total=factorial(T)
 need(type(budget) is int and 0<=budget<=total,'budget')
 p_lo=F(0)
 for j,order in enumerate(permutations(range(T))):
  if j>=budget:break
  p_lo+=absorbing_path_prob(x,order,V,conditional)
 p_hi=min(F(1),p_lo+F(total-budget,total))
 return dict(paths_evaluated=budget,paths_total=total,likelihood_lower=p_lo,likelihood_upper=p_hi,nll_interval=nll_interval_from_mass(p_lo,p_hi))
