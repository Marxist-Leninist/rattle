from fractions import Fraction as F
from random import Random
import json,time
from ogf import certificate,verify,expand
r=Random(2612202608);started=time.monotonic();cases=values=mutants=0
for d in range(1,9):
 for _ in range(75):
    c=[F(r.randrange(-5,6),r.randrange(1,6)) for j in range(d)]
    a=[F(r.randrange(-8,9),r.randrange(1,6)) for j in range(d)]
    p,q=certificate(c,a);assert verify(c,a,p,q)
    # Independent companion-state implementation.
    state=a[::-1]; expected=list(a)
    while len(expected)<48:
        nxt=sum(x*y for x,y in zip(c,state));expected.append(nxt);state=[nxt]+state[:-1]
    actual=expand(p,q,48);assert actual==expected
    # Every numerator and denominator coefficient perturbed independently.
    for j in range(len(p)):
        b=list(p);b[j]+=1;assert not verify(c,a,b,q);mutants+=1
    for j in range(len(q)):
        b=list(q);b[j]+=1;assert not verify(c,a,p,b);mutants+=1
    cases+=1;values+=len(expected)
assert expand(*certificate([1,1],[0,1]),10)==[0,1,1,2,3,5,8,13,21,34]
for p,q in [([1],[0,1]),([],[])]:
 try:expand(p,q,3)
 except ValueError:pass
 else:raise AssertionError("singular accepted")
out=dict(cases=cases,exact_values=values,altered_certificates_rejected=mutants,singular_rejects=2,fibonacci=True,max_order=8,elapsed=time.monotonic()-started,native_rattle_proof=False)
open("receipt.json","w").write(json.dumps(out,indent=2));print(json.dumps(out))
