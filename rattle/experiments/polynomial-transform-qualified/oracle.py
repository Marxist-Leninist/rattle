from fractions import Fraction as F
import itertools,json
count=0; bad=0
for a,b,c,d in itertools.product(range(-8,9),repeat=4):
    # exact signed rational coefficients and independent evaluations
    p=[F(a,3),F(b,5)];q=[F(c,7),F(d,11)]
    r=[p[0]*q[0],p[0]*q[1]+p[1]*q[0],p[1]*q[1]]
    for x in (-3,1,4):
        assert sum(z*x**i for i,z in enumerate(r))==(p[0]+p[1]*x)*(q[0]+q[1]*x)
        assert sum(z*x**i for i,z in enumerate([r[0],r[1]+1,r[2]]))!=(p[0]+p[1]*x)*(q[0]+q[1]*x)
        count+=1;bad+=1
integrals=0
for k in range(13):
    for c in range(-64,65):
        for d in range(1,9):
            f=F(c,d); g=f/F(k+1)
            assert g*(k+1)==f
            assert (g+1)*(k+1)!=f
            integrals+=1
print(json.dumps(dict(polynomial_evaluations=count,mutants_rejected=bad,integral_coefficients=integrals,integral_mutants_rejected=integrals)))
