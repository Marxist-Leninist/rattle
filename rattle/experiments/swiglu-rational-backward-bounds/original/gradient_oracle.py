"""Independent real target / float32 arithmetic backward oracle, no GPU claims."""
import math, json, decimal, numpy as np
from decimal import Decimal as D
decimal.getcontext().prec=60
def exact(x,g,u):
    x,g,u=[D(str(v)) for v in (x,g,u)]
    s=1/(1+(-x).exp())
    return u*g*(s+x*s*(1-s)),u*x*s
def ref(x,g,u):
    s=1/(1+np.exp(-x.astype(np.float64)))
    return u.astype(np.float64)*g*(s+x*s*(1-s)),u.astype(np.float64)*x*s
def candidate(x,g,u):
    s=np.float32(1)/(np.float32(1)+np.exp(-x))
    # Real smooth-target derivative, NOT differentiation of discrete SFU/FP rounding.
    return (u*g)*(s+(x*s)*(np.float32(1)-s)),u*(x*s)
rng=np.random.default_rng(97021)
x=np.concatenate([rng.uniform(-20,20,32768),[-20,-10,-1.2784645,-1,0,1,10,20]]).astype(np.float32)
g=rng.uniform(-16,16,len(x)).astype(np.float32); u=rng.uniform(-16,16,len(x)).astype(np.float32)
a,b=candidate(x,g,u); c,d=ref(x,g,u)
assert np.allclose(a,c,atol=3e-4,rtol=1e-5) and np.allclose(b,d,atol=3e-4,rtol=1e-5)
assert np.isfinite(a).all() and np.isfinite(b).all()
# Exact Decimal derivative and independent central difference on real forward.
def forward(x,g,u):return u*g*x/(1+(-x).exp())
eps=D('1e-12'); max_decimal=0.0;max_fd=0.0
for i in list(range(256))+list(range(len(x)-8,len(x))):
    xx,gg,uu=[D(str(float(v[i]))) for v in (x,g,u)]
    aa,bb=exact(xx,gg,uu)
    fd1=(forward(xx+eps,gg,uu)-forward(xx-eps,gg,uu))/(2*eps)
    fd2=(forward(xx,gg+eps,uu)-forward(xx,gg-eps,uu))/(2*eps)
    max_decimal=max(max_decimal,abs(float(aa)-float(c[i])),abs(float(bb)-float(d[i])))
    max_fd=max(max_fd,abs(float(aa-fd1)),abs(float(bb-fd2)))
assert max_decimal<1e-10 and max_fd<1e-16
s=1/(1+np.exp(-x.astype(np.float64)))
mutants={'omit_sigmoid_prime':u*g*s,'missing_gate':u*(s+x*s*(1-s)),'missing_upstream':g*(s+x*s*(1-s))}
bad={k:int(np.count_nonzero(~np.isclose(v,c,atol=3e-4,rtol=1e-5))) for k,v in mutants.items()}
assert all(v>0 for v in bad.values())
# Exact real bound |dx| <= |u*g|*(1+|x|/4), |dg| <= |u*x|.
assert np.all(np.abs(c)<=16*16*(1+20/4)+1e-12) and np.all(np.abs(d)<=16*20+1e-12)
print(json.dumps({'scope':'real smooth-target derivative; NumPy FP32 proxy, not native SFU/backward','n':len(x),'decimal_finite_difference_cases':264,'max_abs_dx':float(np.max(abs(a-c))),'max_abs_dgate':float(np.max(abs(b-d))),'max_decimal_vs_fp64':max_decimal,'max_decimal_fd_error':max_fd,'mutant_disagreements':bad,'bounds':{'x':20,'gate':16,'upstream':16,'dx':1536,'dgate':320}},indent=2))
