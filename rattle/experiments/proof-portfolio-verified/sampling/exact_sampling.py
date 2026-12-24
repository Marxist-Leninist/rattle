"""Exact finite-population likelihood with explicit uniform-without-replacement
sampling design. Deterministic bounds always valid if observed units distinct.
No inference that a physical random draw occurred, no statistical evidence is proof."""
from math import comb
from fractions import Fraction
from itertools import product
import json
def p_zero(n,k,s):
 assert 0<=k<=n and 0<=s<=n
 return Fraction(comb(n-k,s),comb(n,s)) if s<=n-k else Fraction(0)
def upper_failures(n,s,alpha=Fraction(1,20)):
 # Largest prespecified failure-count hypothesis not rejected by zero-failure observation.
 # With an ideal uniform sample and zero failures, this is a one-sided exact test.
 return max(k for k in range(n+1) if p_zero(n,k,s)>=alpha)
rows=[]
for n,s in [(1000,100),(1000,300),(1000,900),(1000,1000)]:
 rows.append({'population':n,'distinct_checked':s,'observed_failures':0,'deterministic_worst_case_unseen':n-s,'uniform_sampling_assumption_only':True,'alpha':'1/20','exact_not_rejected_failure_count':upper_failures(n,s)})
# Independent finite cross multiplication controls, exact rational arithmetic.
num=0
for n in range(1,50):
 for k in range(n+1):
  for i in range(min(n-k,n-1)+1):
   assert Fraction(n-k-i,n-i)<=Fraction(n-k,n);num+=1
print(json.dumps({'examples':rows,'cross_product_cases':num,'scope':'finite screen and exact conditional calculations; not proof of actual sampling or unbounded theorem'},indent=2))
