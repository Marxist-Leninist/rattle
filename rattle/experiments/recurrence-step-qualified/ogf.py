"""Exact formal power series certificate for rational constant-coefficient recurrence."""
from fractions import Fraction as F
def certificate(coef,initial):
    c=tuple(map(F,coef)); a=tuple(map(F,initial))
    if not c or len(c)!=len(a): raise ValueError("order and initial length must agree")
    d=len(c)
    q=(F(1),)+tuple(-v for v in c)
    p=tuple(a[k]+sum(q[j]*a[k-j] for j in range(1,k+1)) for k in range(d))
    return p,q
def verify(coef,initial,p,q):
    c=tuple(map(F,coef)); a=tuple(map(F,initial));p=tuple(map(F,p));q=tuple(map(F,q))
    d=len(c)
    if not d or len(a)!=d or len(p)!=d or len(q)!=d+1 or q[0]!=1:return False
    if any(q[j]!=-c[j-1] for j in range(1,d+1)):return False
    return all(sum(q[j]*a[k-j] for j in range(k+1))==p[k] for k in range(d))
def expand(p,q,n):
    if not q or not q[0]:raise ValueError("singular denominator at origin")
    values=[]
    for k in range(n):
        t=p[k] if k<len(p) else F(0)
        for j in range(1,min(k,len(q)-1)+1):t-=q[j]*values[k-j]
        values.append(t/q[0])
    return values
