"""Ordinary generating function for constant-coefficient recurrence with polynomial forcing."""
from fractions import Fraction as F
from math import comb
from coefficient import gf, mul, coefficient, exact_input, mod_rational
def horner(a,n):
 v=0
 for x in a[::-1]:v=v*n+x
 return v
def build(c,init,f,mod=None):
 p,q=gf(c,init,mod)
 if not f:raise ValueError('empty forcing polynomial')
 if mod is None:f=list(map(exact_input,f))
 else:f=[mod_rational(v,mod) for v in f]
 while len(f)>1 and f[-1]==0:f.pop()
 d=len(f)-1;k=len(c)
 den=[(-1)**i*comb(d+1,i) for i in range(d+2)]
 samples=[horner(f,k+i) for i in range(d+1)]
 num=mul(samples,den,mod)[:d+1]
 a=mul(p,den,mod);b=[0]*k+num
 out=[(a[i] if i<len(a) else 0)+(b[i] if i<len(b) else 0) for i in range(max(len(a),len(b)))]
 outq=mul(q,den,mod)
 if mod:return [v%mod for v in out],[v%mod for v in outq]
 return out,outq
def get(c,init,f,n,mod=None):
 p,q=build(c,init,f,mod)
 return coefficient(p,q,n,mod)
