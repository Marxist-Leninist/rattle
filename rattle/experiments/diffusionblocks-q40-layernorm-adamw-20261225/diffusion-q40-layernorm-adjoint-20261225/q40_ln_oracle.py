import random,json,math
from fractions import Fraction as Q
rng=random.Random(25122540);G=1<<40;Z=1<<31;SQ=5305421536;n=128
def trunc(x,d):return (abs(x)//d)*(-1 if x<0 else 1)
rows=2000;wrongA=wrongB=wrongS=0;maxerr=Q(0)
for _ in range(rows):
 g=[rng.randrange(-2**48,2**48) for i in range(n)];z=[rng.randrange(-2**35,2**35) for i in range(n)]
 # Exact signed-pair fold; independent direct signed sum.
 ap=sum(max(x,0) for x in g);an=sum(max(-x,0) for x in g)
 bp=sum(max(a*b,0) for a,b in zip(g,z));bn=sum(max(-a*b,0) for a,b in zip(g,z))
 A=sum(g);B=sum(a*b for a,b in zip(g,z));assert A==ap-an and B==bp-bn
 root=rng.randrange(2**31,2**48)
 for a,b in zip(g,z):
  gp=n*max(a,0);gm=n*max(-a,0)
  cbp=abs(b)*(bp if b>=0 else bn);cbn=abs(b)*(bn if b>=0 else bp)
  pos=(gp+an)*Z*Z+cbn;neg=(gm+ap)*Z*Z+cbp
  N=pos-neg
  assert N==(n*a-A)*Z*Z-b*B
  D=n*Z*Z;c=trunc(N,D);q=trunc(c*n*SQ,root)
  exact=Q(N*n*SQ,D*root*G);approx=Q(q,G);err=abs(exact-approx)
  assert err<Q(n*SQ,root*G)+Q(1,G)
  maxerr=max(maxerr,err);wrongA+=int(A!=0);wrongB+=int(b*B!=0);wrongS+=int(q!=trunc(c*n*SQ,root+1))
print(json.dumps({'rows':rows,'entries':rows*n,'exact_numerator_signed_pair':True,'max_two_stage_quotient_error':float(maxerr),'wrong_missing_center':wrongA,'wrong_missing_covariance':wrongB,'wrong_root':wrongS,'scope':'Bounded signed rational surrogate adjoint; no full float/GPU proof.'},indent=2))
