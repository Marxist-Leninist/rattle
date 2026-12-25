"""Exact independent Fraction and integer row checks plus negative controls."""
import random,json
from fractions import Fraction as Q
rng=random.Random(25122540);M=1<<31;Y=1<<40;B=1<<48
rows=2000;entries=0;wrong_dot=wrong_mask=wrong_den=0;max_error=Q(0);max_sum=Q(0)
for _ in range(rows):
 n=rng.randint(1,128);w=[rng.randrange(M+1) if rng.randrange(2) else 0 for _ in range(n)];w[rng.randrange(n)]=M
 z=sum(w);assert M<=z<=128*M
 g=[rng.randrange(-B,B) for _ in range(n)];o=[q+B for q in g];s=sum(a*b for a,b in zip(w,o));nums=[a*(z*b-s) for a,b in zip(w,o)]
 assert sum(nums)==0
 den=z*z;qsum=Q(0);weighted_mean=Q(sum(a*b for a,b in zip(w,g)),z*Y)
 for a,b,num in zip(w,g,nums):
  q,r=divmod(abs(num),den);assert q*den+r==abs(num) and 0<=r<den
  approx=Q((-1 if num<0 else 1)*q,Y)
  exact=Q(a,z)*(Q(b,Y)-weighted_mean)
  assert exact==Q(num,den*Y)
  err=abs(approx-exact);assert err<Q(1,Y);max_error=max(max_error,err)
  if a==0:assert q==r==0;wrong_mask+=int(b!=0)
  wrong_dot+=int(Q(a*b,z*Y)!=exact)
  wrong_den+=int(den!=z and num!=0)
  qsum+=approx;entries+=1
 max_sum=max(max_sum,abs(qsum));assert abs(qsum)<Q(n,Y)
print(json.dumps({'rows':rows,'entries':entries,'exact_row_numerator_balance':True,'max_quotient_error':float(max_error),'max_quotient_row_sum':float(max_sum),'wrong_missing_weighted_dot':wrong_dot,'wrong_unmasked':wrong_mask,'wrong_denominator':wrong_den,'scope':'Exact rational normalized-mass softmax adjoint, signed Q40 gradient offset; not derivative of integer quantization or CUDA execution.'},indent=2))
