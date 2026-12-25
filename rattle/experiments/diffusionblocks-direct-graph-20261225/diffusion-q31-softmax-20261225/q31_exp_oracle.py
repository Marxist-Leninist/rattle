import math,random,json
from decimal import Decimal,localcontext
import numpy as np
Q=1<<31; G=1<<24;MAX=16*G
def expq(g):
 assert 0<=g<=MAX
 y=g*8;t=Q;total=Q
 for k in range(1,13):
  t=t*y//(Q*k);total+=(-1 if k%2 else 1)*t
  assert 0<=total<=Q
 for k in range(4):total=total*total//Q
 return total
# Bound: term1 exact; every term thereafter <=2/Q error; sum <=22/Q;
# alternating remainder <=1/13!; four squares amplify by 16 plus15/Q.
bound=16*(22/Q+1/math.factorial(13))+15/Q
rng=random.Random(25122531);gaps=[0,1,MAX-1,MAX]+[rng.randrange(MAX+1) for _ in range(20000)]
mx=0
with localcontext() as ctx:
 ctx.prec=60
 for gap in gaps:
  approx=Decimal(expq(gap))/Decimal(Q);true=(-Decimal(gap)/Decimal(G)).exp();err=float(abs(approx-true));mx=max(mx,err);assert err<=bound
# Actual masked row normalized probability approximations on arbitrary FP32 logits
# across large spreads. Quantization nearest Q24 adds <=1/(2*G);
# ignored gaps>16 true exp mass <=exp(-16); only masks exact zero.
delta=max(bound+1/(2*G),math.exp(-16));max_l1=0;max_abs=0;rows=2000;negative=0;nt=0
for _ in range(rows):
 n=rng.randint(1,128);x=np.array([rng.uniform(-40,40) for _ in range(n)],dtype=np.float32).astype(np.float64);mask=np.array([rng.randrange(2)>0 for _ in range(n)])
 if not mask.any():mask[0]=True
 g=x[mask].max()-x;probs=np.exp(-g[mask]);probs/=probs.sum();w=[expq(round(float(a)*G)) if b and 0<=a<=16 else 0 for a,b in zip(g,mask)]
 z=sum(w);assert z>=Q
 approximate=np.array([v*Q//z for v in w],dtype=np.float64)/Q
 exact=np.zeros(n);exact[mask]=probs;err=abs(approximate-exact)
 assert np.all(approximate[~mask]==0)
 assert err.sum()<=2*n*delta+n/Q+1e-12
 max_l1=max(max_l1,float(err.sum()));max_abs=max(max_abs,float(err.max()));nt+=n
 negative+=int(np.count_nonzero(np.abs(np.where(mask,approximate,1/n)-exact)>1e-12))
print(json.dumps({'exp_gaps_checked':len(gaps),'analytic_exp_absolute_bound':bound,'max_observed_exp_error':mx,'masked_rows':rows,'entries':nt,'row_L1_certified_bound_at_n128':2*128*delta+128/Q,'max_observed_row_L1':max_l1,'max_observed_probability_abs_error':max_abs,'wrong_mask_elements':negative,'scope':'Q24 gap/Q31 rational approximation only. No actual PyTorch/CUDA bit equivalence or Rattle theorem yet; no deployment.'},indent=2))
