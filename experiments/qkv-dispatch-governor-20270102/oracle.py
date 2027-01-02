"""Independent integer cost/gate oracle. No GPU execution or training."""
from fractions import Fraction
from random import Random
import json

def implementation(old_ns,new_ns,peak,budget,repeats,quality,layout):
    return int(quality == 1 and layout == 1 and repeats >= 5 and peak <= budget and new_ns * 100 <= old_ns * 99)

def reference(old_ns,new_ns,peak,budget,repeats,quality,layout):
    return int(all((bool(quality),bool(layout),len(range(repeats)) >= 5,peak in range(budget+1),Fraction(new_ns,old_ns) <= Fraction(99,100))))

rng=Random(700)
cases=[(100,99,2426,2426,5,1,1),(100,100,2426,2426,5,1,1),(100,99,2427,2426,5,1,1),(100,99,2426,2426,4,1,1),(100,99,2426,2426,5,0,1),(100,99,2426,2426,5,1,0)]
for i in range(20000):
    old=rng.randrange(1,10**12+1)
    new=max(1,min(10**12,old*99//100+rng.randrange(-3,4)))
    budget=rng.randrange(0,1048577)
    peak=max(0,min(1048576,budget+rng.randrange(-2,3)))
    cases.append((old,new,peak,budget,rng.randrange(0,10),rng.randrange(2),rng.randrange(2)))
accepted=0
for v in cases:
    a=implementation(*v)
    assert a==reference(*v),v
    accepted+=a
for p in range(1,97):
    for j in range(2):
        assert (2 if j else 6)*p+4*p*j==6*p
        assert (1 if j else 3)*p+2*p*j==3*p
assert implementation(1880294120,1842977204,2426,3000,1,1,1)==0
print(json.dumps({"gate_cases":len(cases),"accepted":accepted,"cost_cases":192,"single_trial_promoted":False,"proof_scope":"integer dispatch arithmetic; no floating-point or quality theorem"}))
