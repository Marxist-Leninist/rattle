"""Exact symbolic polynomial closed forms. No sampling used to certify identities.
Coefficients ascending, rational. Returns polynomial particular + homogeneous term.
Unsupported cases remain explicit; no claims of universal decidability."""
from fractions import Fraction as F
from math import comb
def trim(p):
    p=list(map(F,p))
    while p and not p[-1]:p.pop()
    return tuple(p)
def add(p,q):
    return trim((p[i] if i<len(p) else 0)+(q[i] if i<len(q) else 0) for i in range(max(len(p),len(q))))
def scale(p,a):return trim(F(a)*x for x in p)
def shift(p):
    return trim(sum(p[j]*comb(j,i) for j in range(i,len(p))) for i in range(len(p)))
def diff(p):return trim(i*p[i] for i in range(1,len(p)))
def integ(p):return trim([0]+[x/F(i+1) for i,x in enumerate(p)])
def antidiff(p):
    p=trim(p);q=()
    while p:
        n=len(p); t=(F(0),)*n+(p[-1]/n,)
        q=add(q,t);p=add(p,scale(add(shift(t),scale(t,-1)),-1))
    return q
def solve(kind,a,p):
    a=F(a);p=trim(p)
    if kind not in ('difference','differential'):return {'status':'unsupported'}
    op=(lambda q:add(shift(q),scale(q,-a))) if kind=='difference' else (lambda q:add(diff(q),scale(q,-a)))
    diagonal=(1-a if kind=='difference' else -a)
    if not diagonal:q=antidiff(p) if kind=='difference' else integ(p)
    else:
        q=();r=p
        while r:
            t=(F(0),)*(len(r)-1)+(r[-1]/diagonal,)
            q=add(q,t);r=add(r,scale(op(t),-1))
    assert op(q)==p
    return dict(status='exact-polynomial-identity',particular=q,homogeneous=('C*a**n' if a else 'C*0**n (0**0=1)') if kind=='difference' else 'C*exp(a*x)',coefficient=a)
def check(kind,a,p,q):
    a=F(a)
    if kind=='difference':return add(shift(q),scale(q,-a))==trim(p)
    if kind=='differential':return add(diff(q),scale(q,-a))==trim(p)
    return False
def evaluate(p,x):return sum(v*F(x)**i for i,v in enumerate(p))
def main():
    import random,json
    rng=random.Random(217);n=bad=initial=0
    for kind in ('difference','differential'):
      for degree in range(13):
       for a in (-3,-1,F(-1,3),0,F(1,3),1,2):
        for _ in range(20):
         p=trim(F(rng.randint(-9,9),rng.randint(1,9)) for i in range(degree+1))
         s=solve(kind,a,p);q=s['particular'];assert check(kind,a,p,q);n+=1
         # Perturb x coefficient, not integration constant (which can be legitimate).
         m=add(q,(0,1));assert not check(kind,a,p,m);bad+=1
         if kind=='difference':
          # Independently compare value recurrence and closed form with initial value.
          y=F(7,11);c=y-evaluate(q,0)
          for k in range(8):
           assert y==evaluate(q,k)+c*F(a)**k;initial+=1
           y=F(a)*y+evaluate(p,k)
    print(json.dumps({'exact_symbolic_problems':n,'mutated_identities_rejected':bad,'independent_recurrence_value_checks':initial,'maximum_degree':12,'unsupported':solve('nonlinear',1,[1])['status']}))
if __name__=='__main__':main()

