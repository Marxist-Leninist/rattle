from fractions import Fraction as Q
import random,math,json
rng=random.Random(2512259)
max_norm_err=0;cases=0;wrong_unmasked=wrong_no_center=wrong_beta=wrong_sqrt=0
for _ in range(2000):
 n=rng.randrange(1,129);allowed=[rng.randrange(2) for _ in range(n)]
 if not any(allowed):allowed[0]=1
 logits=[rng.randrange(0,2097153) for _ in range(n)];m=max(v for v,a in zip(logits,allowed) if a)
 # Independent positive Q24 masses (exp itself outside this exact integer slice).
 weights=[rng.randrange(0,16777217) if a else 0 for a in allowed]
 weights[next(i for i,a in enumerate(allowed) if a)]=16777216;z=sum(weights)
 qs=[divmod(w*16777216,z) for w in weights]
 for j,(q,r) in enumerate(qs):
  assert q*z+r==weights[j]*16777216 and 0<=r<z
  assert Q(q,16777216)<=Q(weights[j],z)<Q(q+1,16777216)
  assert (not allowed[j])<= (q==0)
  gap=m-logits[j] if allowed[j] else 2097153
  assert gap==2097153 if not allowed[j] else 0<=gap<=2097152
  wrong_unmasked+=int(not allowed[j] and gap!=m-logits[j])
 err=abs(Q(sum(q for q,r in qs),16777216)-1)
 assert err<Q(n,16777216)
 max_norm_err=max(max_norm_err,float(err));cases+=n
 x=[rng.randrange(65536) for _ in range(n)]
 acc=sum((a-b)**2 for i,a in enumerate(x) for b in x[i+1:])
 assert acc==n*sum(a*a for a in x)-sum(x)**2
 exact=Q(acc,n*n);ref=sum((Q(a)-Q(sum(x),n))**2 for a in x)/n
 assert exact==ref
 wrong_no_center+=int(ref!=Q(sum(a*a for a in x),n))
 v=rng.randrange(1<<48);g=rng.randrange(1<<24)
 num=999*v+g*g
 assert Q(num,1000)==Q(999,1000)*v+Q(1,1000)*g*g
 wrong_beta+=int(num!=998*v+g*g)
 a=rng.randrange((1<<64)-(1<<33));s=math.isqrt(a)
 assert s*s<=a<(s+1)*(s+1)
 wrong_sqrt+=int(not ((s+1)*(s+1)<=a<(s+2)*(s+2)))
print(json.dumps({'rows':2000,'probability_mass_elements':cases,'max_sum_quantization_error':max_norm_err,'variance_exact_rational_rows':2000,'adamw_second_moment_exact_numerators':2000,'root_certificates':2000,'negative_controls':{'masked_slots':wrong_unmasked,'no_center':wrong_no_center,'wrong_beta2':wrong_beta,'root_plus_one':wrong_sqrt},'scope':'Exact fixed-point rational certificate components only. Exponential evaluation, FP32 casts, full LayerNorm and AdamW update, CUDA machine execution unproved.'},indent=2))
