#!/usr/bin/env python3
"""Independent exact oracle for finite signed-vector moments. Native Rattle execution separate."""
from fractions import Fraction as F
from collections import Counter
from itertools import product
import random,json
SHIFT=256
MAX_N=64
def moments(a):
    assert len(a)<=MAX_N and all(-256<=x<=256 for x in a)
    v=[x+SHIFT for x in a]
    return len(v),sum(v),sum(x*x for x in v)
def combine(a,b):
    c=tuple(x+y for x,y in zip(a,b))
    assert c[0]<=MAX_N 
    return c
def scatter(a):
    n,s,q=a
    assert s*s<=n*q
    return n*q-s*s
def cross(a,b):
    assert len(a)==len(b)
    x,y=moments(a),moments(b)
    p=sum((u+SHIFT)*(v+SHIFT) for u,v in zip(a,b))
    c=x[0]*p-x[1]*y[1]
    return c
def pairwise(a,b):
    # Independent direct differences; does not share moment update formula.
    return sum((a[i]-a[j])*(b[i]-b[j]) for i in range(len(a)) for j in range(i))
def variance(a,sample=False):
    n=len(a)
    if n<1+sample:return None
    return F(sum((F(x)-F(sum(a),n))**2 for x in a),n-int(sample))
def covariance(a,b):
    n=len(a)
    if n==0:return None
    return sum((F(x)-F(sum(a),n))*(F(y)-F(sum(b),n)) for x,y in zip(a,b))/n
def gate(dx,dy,c):
    return c*c<=dx*dy
def run():
    rng=random.Random(20261226); counts=Counter()
    # Exhaustive tiny signed boundary and independent vector combinations.
    small=[tuple(x) for n in range(4) for x in product((-256,-1,0,1,256),repeat=n)]
    cases=[(a,b) for a in small for b in small if len(a)==len(b)]
    cases += [(tuple(rng.randint(-256,256) for _ in range(n)),tuple(rng.randint(-256,256) for _ in range(n))) for n in range(1,65) for _ in range(24)]
    cases += [(a,b) for n in (1,2,32,64) for a in [(0,)*n, tuple(256 if i%2 else -256 for i in range(n))] for b in [(0,)*n,tuple(-x for x in a)]]
    for a,b in cases:
        n=len(a); mx,my=moments(a),moments(b);dx,dy=scatter(mx),scatter(my);c=cross(a,b)
        assert dx==pairwise(a,a) and dy==pairwise(b,b) and c==pairwise(a,b)
        counts['pairwise_scatter_covariance']+=3
        assert gate(dx,dy,abs(c));counts['gram_psd']+=1
        if n:
            assert F(dx,n*n)==variance(a) and F(c,n*n)==covariance(a,b)
            counts['rational_population']+=2
        else: assert variance(a) is None and covariance(a,b) is None
        if n>=2:
            assert F(dx,n*(n-1))==variance(a,True);counts['rational_sample']+=1
        else: assert variance(a,True) is None
        for split in sorted({0,n,n//2}):
            ma,mb=moments(a[:split]),moments(a[split:])
            assert combine(ma,mb)==mx;counts['merge_moments']+=1
            na,sa,qa=ma; nb,sb,qb=mb
            if na and nb:
                da,db=scatter(ma),scatter(mb)
                # Exact pooled scatter identity, no division until calculation.
                assert na*nb*dx == n*(nb*da+na*db)+(nb*sa-na*sb)**2
                counts['merge_scatter_identity']+=1
        # Mutation of covariance magnitude by a sufficient integer amount fails PSD.
        bad=dx+dy+1
        assert not gate(dx,dy,bad);counts['impossible_gram_control']+=1
        # Off-by-one pairwise identity always rejected, even zero cases.
        assert dx+1!=pairwise(a,a);counts['scatter_off_by_one_control']+=1
    # Named malformed controls: distinguish necessary inequality from realizability.
    assert 3*3>2*4 # n=2,s=3,q=4: negative scatter
    assert not gate(1,1,2)
    # n=2,s=1,q=2 may pass Cauchy but impossible on nonnegative integer observations.
    assert 1<=4 and not any(sum(v)==1 and sum(t*t for t in v)==2 for v in product(range(3),repeat=2))
    counts['nonrealizability_control']=1
    print(json.dumps(dict(counts,vector_pairs=len(cases),native_rattle_executed=False),sort_keys=True))
if __name__=="__main__":run()

