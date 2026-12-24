from fractions import Fraction as F
from itertools import product
import json
q=0;lin=0;sing=0
for a,b,u,v in product(range(1,8),range(8),range(8),range(1,8)):
 x=F(u,v);z=F(b,a);assert a*x*x-2*b*x-(a*z*z-2*b*z)==(a*x-b)**2/a;q+=1
for a,b,c,d,e,f in product(range(5),repeat=6):
 det=a*d-b*c
 if det==0:sing+=1;continue
 x=F(e*d-b*f,det);y=F(a*f-e*c,det)
 assert a*x+b*y==e and c*x+d*y==f
 lin+=1
for r,k in product(range(100),range(-10,11)):
 a=F(r,100);s=F(k,100);x=s/(1-a);assert a*x+s==x
print(json.dumps({'quadratic':q,'nonsingular_cramer':lin,'singular_rejected':sing,'affine':2100,'scope':'exact rational finite oracle; Rattle proof stage bounded nonnegative Cramer and affine fixed point'},indent=2))
