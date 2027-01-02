# SPDX-License-Identifier: Apache-2.0
"""Fixed-point attribution. Each component is a contribution, not a weight."""
import math
from native_tests import Vector
UNIT=2**24
LIMIT=2**32-1
def lanes(values,disabled=()):
    if len(values)!=1024 or any(type(k)!=int or abs(k)>LIMIT for k in values):
        raise ValueError('Expected 1024 signed Q24 contributions with unsigned 32-bit magnitudes.')
    v=list(values)
    for k in disabled:
        if type(k)!=int or not 0<=k<1024:raise ValueError('Unknown channel.')
        v[k]=0
    return Vector(*(max(0,i) for i in v)), Vector(*(max(0,-i) for i in v))

def reduce(lib,pair,gap,uncertainty=0.0):
    if type(gap) not in (float,int) or not -1e5<=gap<=1e5 or not 0<=uncertainty<=1.0:
        raise ValueError('Invalid initial gap or gap uncertainty.')
    pos,neg=lib.sum1024(pair[0]),lib.sum1024(pair[1])
    # Round the signed deficit upward, allowing for cancellation in addition.
    upper=math.ceil(math.nextafter(float(gap)+uncertainty,math.inf)*UNIT)
    good=lib.margin_ok(pos+max(0,-upper),neg,max(0,upper))
    return dict(net_q24=pos-neg,net_logit=round((pos-neg)/UNIT,8),
        before=round(-gap,8),after=round((pos-neg)/UNIT-gap,8),strict_win=bool(good),
        rounding_plus_gap_bound=round(513/UNIT+uncertainty,9))

def binary(lib,n,p,s,t):
    values=(n,p,s,t)
    if any(type(x)!=int or not 0<=x<=2**64-1 for x in values):raise ValueError('Invalid integer.')
    encoded=lib.binary_dot(*values)
    if encoded==2**32:raise ValueError('Inconsistent signed activation or population statistics.')
    return encoded-128*n
