from coefficient import gf, mul, coefficient, exact_input, mod_rational
from fractions import Fraction as F
def build(c,init,d,initial,mod=None):
    p,q=gf(c,init,mod);u,v=gf(d,initial,mod)
    a=mul(p,v,mod);b=[0]*len(c)+u
    out=[(a[i] if i<len(a) else 0)+(b[i] if i<len(b) else 0) for i in range(max(len(a),len(b)))]
    if mod is not None:out=[x%mod for x in out]
    return out,mul(q,v,mod)
def get(c,init,d,initial,n,mod=None):
    p,q=build(c,init,d,initial,mod)
    return coefficient(p,q,n,mod)
