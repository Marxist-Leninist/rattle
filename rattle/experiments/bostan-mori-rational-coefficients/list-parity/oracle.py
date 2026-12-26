#!/usr/bin/env python3
"""Independent exact parity/list and cancellation reference; not an AnTT theorem of convolution."""
import random,json
from fractions import Fraction as F
from itertools import product,zip_longest
rng=random.Random(20261226)
lists=[tuple(xs) for n in range(7) for xs in product((-1,0,2),repeat=n)]
lists += [tuple(F(rng.randint(-9,9),rng.randint(1,9)) for _ in range(n)) for n in range(65) for _ in range(8)]
cases=lookups=bad=0
def safe(xs,i): return (True,xs[i]) if i<len(xs) else (False,None)
for xs in lists:
    e=xs[::2];o=xs[1::2]
    # Independent reconstruction through positions instead of zip/weave recursion.
    out=tuple((e if i%2==0 else o)[i//2] for i in range(len(xs)))
    assert out==xs and len(e)+len(o)==len(xs) and len(o)<=len(e)<=len(o)+1
    cases+=1
    for n in range(len(xs)+2):
        assert safe(e,n)==safe(xs,2*n) and safe(o,n)==safe(xs,2*n+1)
        lookups+=2
        if safe(o,n)!=safe(xs,2*n):bad+=1
# Check Q(x)Q(-x) cancellation independently with degree convolution.
def conv(a,b):
    return [sum(a[i]*b[k-i] for i in range(len(a)) if 0<=k-i<len(b)) for k in range(len(a)+len(b)-1)]
odd=control=0
for n in range(1,17):
    for _ in range(25):
        q=[F(rng.randint(-5,5),rng.randint(1,6)) for i in range(n)]
        v=conv(q,[(-1)**i*x for i,x in enumerate(q)])
        assert all(x==0 for x in v[1::2]);odd+=len(v[1::2])
        # Incorrect missing sign flips can produce nonzero odd coefficients.
        if any(conv(q,q)[1::2]):control+=1
# Concrete distinction: singleton odd projection absent; wrongly mapped even index present.
assert safe((7,)[1::2],0)!=(safe((7,),0))
print(json.dumps(dict(list_cases=cases,projection_lookups=lookups,wrong_projection_detected=bad,
    cancellation_polynomials=400,odd_coefficients_zero=odd,no_sign_mutations_detected=control,
    native_full_oracle_sweep=False,scope="independent exact Python, convolution theorem not formally checked"),sort_keys=True))

