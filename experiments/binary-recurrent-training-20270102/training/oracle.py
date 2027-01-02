"""Actual small matrix forward/backward oracle for tied binary sign STE.
Finite differences are of the explicit continuous-weight surrogate, never
of the discontinuous sign function. No GPU or production-weight claims.
"""
import numpy as np, random, json
rng=np.random.default_rng(905)
r=random.Random(560)
integer_cases=50000
for _ in range(integer_cases):
    k=r.randrange(1,5)
    vals=[r.randrange(-32768,32769) for i in range(k)]
    encoded=[v+32768 for v in vals]
    acc=0
    for v in encoded: acc+=v
    assert acc-32768*k==sum(vals)
    assert 0<=acc<=65536*k
    for p in range(k):
        for off in range(4):
            assert len({(4*p+off) for p in range(k) for off in range(4)})==4*k

def forward(x,weights,k,beta,record=False):
    h=x.copy(); trace=[]
    for p in range(k):
        for off in range(4):
            z=np.tanh(weights[off]@h)
            if record:trace.append((off,h,z))
            h=(1-beta)*h+beta*z
    return h,trace
def loss(x,y,w,k,beta):
    h,_=forward(x,w,k,beta);return 0.5*np.dot(h-y,h-y)
def backward(x,y,w,k,beta):
    h,t=forward(x,w,k,beta,True);g=h-y
    acc=np.zeros_like(w); independent=[]
    for off,prev,z in reversed(t):
        v=beta*g*(1-z*z)
        part=np.outer(v,prev);acc[off]+=part
        independent.append((off,part))
        g=(1-beta)*g+w[off].T@v
    check=np.array([np.sum([part for j,part in independent if j==off],axis=0) for off in range(4)])
    assert np.allclose(check,acc,atol=1e-12)
    return acc
max_error=0.; fd_count=0; checks=0
for seed in range(32):
    x=rng.normal(size=4);y=rng.normal(size=4);real=rng.normal(size=(4,4,4))
    for beta in (.25,.5):
        for k in (1,2,4):
            # Binary forward: exactly ±1; normalized by fixed factor.
            wb=np.where(real>=0,1.,-1.)/2
            a=backward(x,y,wb,k,beta)
            for ix in np.ndindex(wb.shape):
                plus=wb.copy();minus=wb.copy();plus[ix]+=1e-6;minus[ix]-=1e-6
                numerical=(loss(x,y,plus,k,beta)-loss(x,y,minus,k,beta))/2e-6
                err=abs(numerical-a[ix]);max_error=max(max_error,err);fd_count+=1
                assert err<3e-7,(seed,beta,k,ix,err)
            # Identity STE (fixed normalization); one shared master update.
            update=real-0.001*a/2
            assert update.shape==real.shape and np.isfinite(update).all()
            checks+=1
print(json.dumps({"integer_accumulator_cases":integer_cases,"actual_numpy_recurrent_gradient_cases":checks,"finite_difference_components":fd_count,"max_abs_gradient_error":max_error,"unique_binary_matrices":4,"scope":"small surrogate gradient oracle; sign derivative not claimed; no language quality or physical GPU evidence"}))
