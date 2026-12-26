#!/usr/bin/env python3
"""Independent dense rational Jacobian oracle, not native execution."""
from fractions import Fraction as F
from random import Random
import json
rng=Random(610927)
def check(w,g,t,k):
    n=len(w)
    if not w or any(x<=0 for x in w): raise ValueError("positive nonempty weights required")
    S=sum(w); p=[x/S for x in w]
    # Independent quotient derivative with dw/dz_j = w_j delta_ij.
    J=[[((w[i] if i==j else 0)*S-w[i]*w[j])/S**2 for j in range(n)] for i in range(n)]
    dense=[sum(g[i]*J[i][j] for i in range(n)) for j in range(n)]
    m=sum(a*b for a,b in zip(p,g))
    actual=[a*(b-m) for a,b in zip(p,g)]
    assert S>0 and sum(p)==1 and dense==actual and sum(actual)==0
    assert [sum(row) for row in J]==[0]*n
    assert [sum(J[i][j] for i in range(n)) for j in range(n)]==[0]*n
    assert all(J[i][j]==J[j][i] for i in range(n) for j in range(n))
    shifted=[v+k for v in g]; q=sum(a*b for a,b in zip(p,shifted))
    assert [a*(b-q) for a,b in zip(p,shifted)]==actual
    # Duality JVP/VJP and the expanded quotient formula.
    assert sum(x*y for x,y in zip(t,actual))==sum(g[i]*sum(J[i][j]*t[j] for j in range(n)) for i in range(n))
    Sdot=sum(x*y for x,y in zip(w,g))
    assert [a*b/S-a*Sdot/S**2 for a,b in zip(w,g)]==actual
    # Independent rational curve w(t)=w+t*w*g, exact secant equals derivative times S/(S+epsilon Sdot).
    eps=F(1,2+2*max(abs(x.numerator) for x in g))
    shiftedw=[a+eps*a*b for a,b in zip(w,g)]
    shiftedS=sum(shiftedw)
    assert shiftedS>0
    assert [(a/shiftedS-b)/eps for a,b in zip(shiftedw,p)]==[a*S/shiftedS for a in actual]
    return n,n*n
cases=components=matrix=0
for n in (1,2,3,4,5,8,16,31):
    for i in range(64):
        w=[F(rng.randint(1,10000),rng.randint(1,10000)) for j in range(n)]
        g=[F(rng.randint(-100,100),rng.randint(1,100)) for j in range(n)]
        t=[F(rng.randint(-100,100),rng.randint(1,100)) for j in range(n)]
        k=F(rng.randint(-100,100),rng.randint(1,100))
        a,b=check(w,g,t,k);cases+=1;components+=a;matrix+=b
# Exact counterexamples to each deliberately false theorem or formula.
w=[F(1),F(2)];g=[F(1),F(0)];S=sum(w);p=[x/S for x in w];m=sum(a*b for a,b in zip(p,g))
v=[a*(b-m) for a,b in zip(p,g)]
assert sum(p)!=0
assert sum(a*b for a,b in zip(p,g))!=0
assert v != [2*a for a in v]
assert [a*(b+m) for a,b in zip(p,g)]!=v
invalid=0
for w in ([],[F(0)],[F(-1)],[F(1),F(-1)],[F(1),F(0)]):
    try: check(w,[F(1)]*len(w),[F(1)]*len(w),F(0))
    except ValueError:invalid+=1
    else:raise AssertionError(w)
print(json.dumps(dict(cases=cases,vector_components=components,dense_entries=matrix,wrong_formula_controls=4,invalid_positive_preconditions=invalid,arithmetic="Fraction",native_runtime=False),sort_keys=True))
