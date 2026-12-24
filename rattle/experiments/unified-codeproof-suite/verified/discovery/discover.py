from fractions import Fraction
from itertools import product
import json
# Exact finite falsification prefilter. Not evidence of an unbounded proof.
Q=100
samples=[(lo,g,hi) for lo in range(1,Q+1) for hi in range(Q,2*Q) for g in (lo,hi,Q,(lo+hi)//2)]
forms={'max endpoint':lambda l,h:max(Q-l,h-Q),'min endpoint':lambda l,h:min(Q-l,h-Q),'mean endpoint':lambda l,h:Fraction(2*Q-l+h-2*Q,2),'left only':lambda l,h:Q-l,'constant Q':lambda l,h:Q}
result={}
for n,fn in forms.items():
 bad=next(([l,g,h] for l,g,h in samples if abs(Q-g)>fn(l,h)),None)
 result[n]={'counterexample':bad,'samples':len(samples),'survives_finite_prefilter':bad is None}
print(json.dumps(result,indent=2))
assert result['max endpoint']['survives_finite_prefilter']
assert result['min endpoint']['counterexample'] is not None
# Strongest surviving member of this finite grammar is passed to actual
# Rattle checker; no inference of novelty or completeness.
