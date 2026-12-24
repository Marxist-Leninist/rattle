"""Exact first-order linear hypergeometric recurrence solver.
(a*n+b)y[n+1]=(c*n+d)y[n], n>=0. Pochhammer closed forms are
symbolic objects; evaluating them with Fraction is finite-product arithmetic.
A zero leading coefficient invalidates the blanket uniqueness guarantee."""
from fractions import Fraction as F
def singular_index(a,b):
    a,b=F(a),F(b)
    if not a:return 0 if not b else None
    k=-b/a
    return int(k) if k.denominator==1 and k>=0 else None
def pochhammer(z,n):
    out=F(1)
    for k in range(n):out*=z+k
    return out
def factored_product(a,b,n):
    a,b=F(a),F(b)
    return b**n if not a else a**n*pochhammer(b/a,n)
def solve(a,b,c,d,y0):
    a,b,c,d,y0=map(F,(a,b,c,d,y0))
    k=singular_index(a,b)
    if k is not None:return {'status':'singular-leading-coefficient','n':k,'unique':False}
    return {'status':'closed-form','initial':y0,'numerator':(c,d),'denominator':(a,b),'unique_by_nonzero_leading_coefficient':True}
def value(s,n):
    assert s['status']=='closed-form' and isinstance(n,int) and n>=0
    return s['initial']*factored_product(*s['numerator'],n)/factored_product(*s['denominator'],n)
def check(a,b,c,d,y,n):
    return (a*n+b)*y[n+1]==(c*n+d)*y[n]
def test():
    from math import comb
    import random,json
    rng=random.Random(26398); supported=singular=steps=rejections=0
    for _ in range(1200):
        a,b,c,d=[F(rng.randint(-12,12),rng.randint(1,5)) for _ in range(4)]
        y0=F(rng.randint(-9,9),rng.randint(1,7)); s=solve(a,b,c,d,y0)
        if s['status']!='closed-form':
            assert a*s['n']+b==0;singular+=1;continue
        supported+=1;y=[value(s,n) for n in range(21)];assert y[0]==y0
        for n in range(20):
            assert a*n+b!=0 and check(a,b,c,d,y,n);steps+=1
            # Any perturbed next value must fail a nonzero leading coefficient.
            assert (a*n+b)*(y[n+1]+F(1,17))!=(c*n+d)*y[n];rejections+=1
    s=solve(1,1,4,2,1)
    exact=[F(comb(2*n,n)) for n in range(41)];alt=exact[:6]+[2*x for x in exact[6:]]
    assert [value(s,n) for n in range(41)]==exact
    original_failed=[n for n in range(40) if not check(1,1,4,2,alt,n)]
    singular_passed=all((n-5)*(n+1)*alt[n+1]==(n-5)*(4*n+2)*alt[n] for n in range(40))
    assert original_failed==[5] and singular_passed and alt[0]==exact[0] and alt!=exact
    print(json.dumps(dict(supported=supported,singular_refused=singular,exact_steps=steps,mutations_rejected=rejections,central_binomial_values=41,singular_alternative_passed=singular_passed,original_failure_indices=original_failed)))
if __name__=='__main__':test()

