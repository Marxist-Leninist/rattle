from fractions import Fraction as F
from itertools import product
import json
ok=mut=undefined=cancel_ok=hole=0
for a,b,c,d in product(range(-3,4),repeat=4):
 for x,h in product(range(-3,4),[-2,-1,1,2]):
  v,w=c*x+d,c*(x+h)+d
  if v==0 or w==0:
   undefined+=1
   continue
  def f(t):return F(a*t+b,c*t+d)
  secant=(f(x+h)-f(x))/h
  candidate=F(a*d-b*c,v*w)
  assert secant==candidate and secant!=F(a*d-b*c+1,v*w)
  ok+=1;mut+=1
for g,n,d in product(range(-8,9),repeat=3):
 if g*d==0:
  hole+=1
  if d!=0:
   try:F(g*n,g*d)
   except ZeroDivisionError:pass
   else:raise AssertionError('lost hole')
 else:
  assert F(g*n,g*d)==F(n,d)
  cancel_ok+=1
print(json.dumps(dict(secant_exact=ok,mutants_rejected=mut,undefined_refused=undefined,cancellation_exact=cancel_ok,holes_preserved=hole),sort_keys=True))
