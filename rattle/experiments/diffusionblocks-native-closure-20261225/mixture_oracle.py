"""Exact finite-draw estimator reasoning plus stable CPU FP32 PTX-like model.
No GPU or proprietary exp2/log2 approximate-instruction equivalence claimed.
"""
from fractions import Fraction as Q
from decimal import Decimal as D,localcontext
import numpy as np,random,json,math
r=np.random.default_rng(90620261225)
N=2**24
# Exact distribution of sample average under independent two-point draws.
# For p∈{1/16,3/4}, equally weighted, enumerate binomial outcomes exactly.
P0,P1=Q(1,16),Q(3,4);mu=(P0+P1)/2
with localcontext() as ctx:
 ctx.prec=80
 d=lambda q:D(q.numerator)/D(q.denominator)
 marginal_nll=-d(mu).ln()
 nlls={}
 for M in range(1,65):
  law=[(Q(math.comb(M,k),2**M),((M-k)*P0+k*P1)/M) for k in range(M+1)]
  assert sum(w for w,p in law)==1 and sum(w*p for w,p in law)==mu
  est=sum(d(w)*(-d(p).ln()) for w,p in law)
  assert est>marginal_nll
  if M>1:assert est<nlls[M-1]
  nlls[M]=est
 # Exact analytic Gaussian toy p(y=1|z)=4/5 exp(-z²/2), z~N(0,1)
 # E[p]=(4/5)/sqrt(2), not attained by arbitrary finite draws.
 gaussian_marg=D(4)/D(5)/D(2).sqrt()
 draws=[D(0),D(1),D(-2),D(1)/D(2)]
 gauss_est=sum(D(4)/D(5)*(-z*z/D(2)).exp() for z in draws)/len(draws)
 assert gauss_est!=gaussian_marg
 # Pathwise monotonicity fails even when every draw is strictly positive.
 x,y=D('0.9'),D('0.001'); one=-x.ln();two=-((x+y)/2).ln()
 assert two>one
 # Jensen within a particular draw set: mixture NLL vs mean individual NLL.
 geo=(-x.ln()-y.ln())/2; assert geo>two
 result={'two_point_exact_mean':str(mu),'exact_marginal_nll_nats':float(marginal_nll),'expected_finite_nll_nats':{str(n):float(nlls[n]) for n in (1,4,8,16,32,64)},'exact_expectation_rows':64,'gaussian_toy_exact_p':float(gaussian_marg),'gaussian_toy_finite4_p':float(gauss_est),'pathwise_monotonic_counterexample_nll':[float(one),float(two)],'wrong_mean_log_gap':float(geo-two)}
# Exact binary32 constants used by actual pinned PTX; NumPy exp2/log2 do
# NOT model NVIDIA approx error, but simulate max-shift operation order.
log2e=np.array([0x3fb8aa3b],dtype=np.uint32).view(np.float32)[0]
ln2=np.array([0x3f317218],dtype=np.uint32).view(np.float32)[0]
def f32_ptx_lse(a,axis):
 x=np.moveaxis(a.astype(np.float32),axis,0);m=np.max(x,axis=0);acc=np.zeros_like(m)
 for y in x:
  acc=np.float32(acc+np.exp2(np.float32((y-m)*log2e)).astype(np.float32))
 return np.float32(m+np.float32(np.log2(acc)*ln2))
def f64_lse(a,axis):
 x=np.asarray(a,dtype=np.float64);m=np.max(x,axis=axis,keepdims=True)
 return np.squeeze(m+np.log(np.sum(np.exp(x-m),axis=axis,keepdims=True)),axis)
score_err=mass_res=0.;score_cases=0;omit_m=0;geomean=0
for scale in (1.,8.,80.,400.):
 for tau in (.5,1.,2.):
  logits=r.uniform(-scale,scale,(64,4,256)).astype(np.float32)
  a=np.float32(logits*np.float32(1./tau))
  lp=np.float32(a-f32_ptx_lse(a,-1)[...,None]);ref=a.astype(np.float64)-f64_lse(a,-1)[...,None]
  for M in (1,4,8,16,32,64):
   # Real eval code bypasses mixture kernel at M=1.
   got=lp[0] if M==1 else np.float32(f32_ptx_lse(lp[:M],0)-np.float32(math.log(M)))
   want=ref[0] if M==1 else f64_lse(ref[:M],0)-math.log(M)
   assert np.isfinite(got).all()
   score_err=max(score_err,float(np.max(np.abs(got.astype(np.float64)-want))))
   mass_res=max(mass_res,float(np.max(np.abs(np.exp(got.astype(np.float64)).sum(-1)-1))))
   if M>1:
    wrong=f32_ptx_lse(lp[:M],0)
    assert np.max(np.abs(np.exp(wrong.astype(np.float64)).sum(-1)-1))>.1;omit_m+=1
    wrong2=np.mean(lp[:M],axis=0)
    assert np.max(np.abs(wrong2-got))>1e-4;geomean+=1
   score_cases+=1
# Naive unshifted exp underflows on all-small finite logs; stabilized finite.
z=np.array([-1000,-1001],dtype=np.float32)
assert np.exp(z).sum()==0 and np.isfinite(f32_ptx_lse(z,0))
# Proposed host boundary check: actual wrapper currently tests tau alone,
# not representability of its FP32 reciprocal or all scaled logits.
def valid_inv_tau(tau):
 if not math.isfinite(tau) or tau<=0:return False
 with np.errstate(over='ignore',under='ignore'):
  inv=np.float32(1./tau)
 return bool(np.isfinite(inv) and inv>0)
invalid=[0.,-1.,float('nan'),float('inf'),1e-100,1e100]
assert all(not valid_inv_tau(t) for t in invalid)
assert all(valid_inv_tau(t) for t in (.5,1.,2.))
with np.errstate(over='ignore'):
 scaled=np.float32(np.finfo(np.float32).max*np.float32(2.))
assert not np.isfinite(scaled)
# All-negative-infinity is invalid for the actual max-shift PTX (inf-inf).
assert np.isnan(np.float32(-np.inf)-np.float32(-np.inf))
result.update({'fp32_surrogate_score_cases':score_cases,'fp32_max_abs_logprob_error':score_err,'fp32_simplex_max_residual':mass_res,'missing_divisor_mutants_rejected':omit_m,'mean_log_mutants_rejected':geomean,'naive_underflow_mutant_rejected':True,'invalid_tau_cases_rejected_by_proposed_guard':len(invalid),'scaled_logit_overflow_counterexample':True,'all_minus_inf_requires_rejection_or_defined_special_case':True})
print(json.dumps(result,sort_keys=True,indent=2))
