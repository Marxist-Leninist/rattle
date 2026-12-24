import itertools,json,math
from fractions import Fraction as F
# Formal quadratic algebra pair u+v*s, s²=D; exact rational coefficients.
def mul(x,y,D):return (x[0]*y[0]+D*x[1]*y[1],x[0]*y[1]+x[1]*y[0])
def eval_poly(p,z,D):
 q=(F(0),F(0))
 for c in p:
  q=mul(q,z,D);q=(q[0]+c,q[1])
 return q
count=[0]*6; rational=irrational=nonreal=mut=0;disc_mut=0
for a,b,c in itertools.product(range(-8,9),repeat=3):
 A,B,C=a+8,b+8,c+8
 l=B*B+32*A+32*C;r=16*B+4*A*C+192
 D=b*b-4*a*c;assert l-r==D
 cls=0 if not a and not b and c else 1 if not a and not b else 2 if not a else 3 if D==0 else 4 if D>0 else 5
 code=0 if A==B==8 and C!=8 else 1 if A==B==C==8 else 2 if A==8 else 3 if l==r else 4 if l>r else 5
 assert code==cls;count[cls]+=1
 disc_mut+=(0 if l==r else 1 if l>r else 2)!=(0 if l==r+1 else 1 if l>r+1 else 2)
 if cls==2:
  x=-F(c,b); assert b*x+c==0
 elif cls>=3:
  x=(F(-b,2*a),F(1,2*a));y=(x[0],-x[1])
  assert eval_poly((a,b,c),x,D)==(0,0)==eval_poly((a,b,c),y,D)
  assert (x[0]+y[0],x[1]+y[1])==(-F(b,a),0)
  assert mul(x,y,D)==(F(c,a),0)
  if D>=0 and math.isqrt(D)**2==D:
   k=math.isqrt(D);root=x[0]+x[1]*k
   assert a*root**2+b*root+c==0;rational+=1
  elif D>0:irrational+=1
  else:nonreal+=1
  # Deliberately add one to the root centre, but if that maps to other root
  # it is still valid; compare both roots of mutated pair via Vieta.
  mut+=((x[0]+1)+(y[0]+1),x[1]+y[1])!=(-F(b,a),0)
print(json.dumps(dict(cases=sum(count),constant_none=count[0],all=count[1],linear=count[2],repeated=count[3],real_distinct=count[4],complex_nonreal=count[5],rational_quadratic=rational,irrational_quadratic=irrational,complex_quadratic=nonreal,vieta_mutants_rejected=mut,discriminant_mutants_differ=disc_mut,scope='exact Fraction algebraic root certificates and Vieta, bounded native Rattle class stage not yet proved')))
