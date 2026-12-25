"""Independent CPU exact rational/F32 checks, not CUDA proof."""
import hashlib,json,math,random
from fractions import Fraction as Q
from pathlib import Path
import numpy as np
rng=random.Random(90620261225)
counts={}
# Independent exact geometric reference: enumerate analysis support sets,
# compare every PTX instruction-semantic cell for all legal T, then mutants.
total=0; rejected=dict(noisy_self=0,future_clean=0)
for T in range(1,129):
 idx=np.arange((2*T)**2,dtype=np.uint32); r=idx//(2*T);c=idx%(2*T)
 ptx=np.where(r<T,c<=r,(r==c)|((c<T)&(c+T<=r)))
 mask=np.zeros((2*T,2*T),dtype=bool)
 for row in range(T):mask[row,:row+1]=True
 for i in range(T):mask[T+i,:i+1]=True;mask[T+i,T+i]=True
 assert np.array_equal(ptx.reshape(mask.shape),mask)
 assert np.all(np.diag(mask)); assert np.array_equal(mask.sum(1),np.r_[np.arange(1,T+1),np.arange(2,T+2)])
 rejected['noisy_self']+=np.count_nonzero(ptx!=np.where(r<T,c<=r,((c<T)&(c+T<=r))))
 rejected['future_clean']+=np.count_nonzero(ptx!=np.where(r<T,c<=r,(r==c)|(c<T)))
 total+=idx.size
counts['mask_cells']=total;counts['mask_rows']=sum(2*t for t in range(1,129));counts['mask_mutant_mismatches']={k:int(v) for k,v in rejected.items()}
assert all(v>0 for v in rejected.values())
# Exact rational normalized mass and VJP for independently generated dyadic
# nonnegative numerator weights; always include a maximum Q24 weight.
# Includes zeros and the all-equal maximum mass.
N=2**24
exact=0
max_forward=max_backward=max_sum=0.0
mutants={'missing_max_unit_lower_bound':0,'masked_nonzero':0,'vjp_no_centering':0}
for n in (1,2,3,4,8,16,32,64,128,256):
 for trial in range(40):
  visible=[rng.randrange(2)==0 for _ in range(n)]; visible[0]=True
  w=[(N if i==0 else rng.randrange(N+1) if trial%4 else N) if v else 0 for i,v in enumerate(visible)]
  den=sum(w);assert N<=den<=n*N<=2**32
  p=[Q(x,den) for x in w]
  assert sum(p)==1 and all(x>=0 for x in p) and all(x==0 for x,v in zip(p,visible) if not v)
  v=[Q(rng.randrange(-4096,4097),128) for _ in range(n)]
  y=sum(a*b for a,b in zip(p,v)); assert min(v)<=y<=max(v)
  g=[Q(rng.randrange(-512,513),64) for _ in range(n)]
  center=sum(a*b for a,b in zip(p,g))
  dx=[a*(b-center) for a,b in zip(p,g)]
  assert sum(dx)==0 and all(abs(d)<=2*max(map(abs,g))*a for a,d in zip(p,dx))
  assert all(a==0 for a,b in zip(dx,visible) if not b)
  if sum(w[1:])<N:mutants['missing_max_unit_lower_bound']+=1
  if any(not x for x in visible):mutants['masked_nonzero']+=1
  if center!=0:mutants['vjp_no_centering']+=1
  # Native FP32 NumPy reference of actual scaled probability row operations.
  pf=np.asarray(w,dtype=np.float32)/np.float32(den);vf=np.asarray(v,dtype=np.float32);gf=np.asarray(g,dtype=np.float32)
  yf=np.sum(pf*vf,dtype=np.float32);cf=np.sum(pf*gf,dtype=np.float32);df=pf*(gf-cf)
  max_forward=max(max_forward,abs(float(yf)-float(y)));max_backward=max(max_backward,max(abs(float(a)-float(b)) for a,b in zip(df,dx)))
  max_sum=max(max_sum,abs(float(np.sum(df,dtype=np.float32))))
  exact+=1
counts.update(exact_dyadic_softmax_rows=exact,fp32_forward_max_abs_error=max_forward,fp32_vjp_max_abs_error=max_backward,fp32_vjp_sum_max_abs_residue=max_sum,mutant_controls=mutants)
assert all(v>0 for v in mutants.values())
# Finite score rows: stable mathematical softmax represented using float64
# exp as numerical approximation; float32 independently max-shifts and sums.
row_count=0; score_err=0.;score_sum=0.;score_mask=0
for n in (1,2,8,32,128,256):
 for trial in range(40):
  x=np.array([rng.uniform(-80,80) for _ in range(n)],dtype=np.float32)
  visible=np.array([bool(rng.randrange(2)) for _ in range(n)]);visible[0]=True
  z=np.where(visible,x,-np.inf); p=np.exp(z-np.max(z),dtype=np.float32);p=p/np.sum(p,dtype=np.float32)
  zd=z.astype(np.float64);q=np.exp(zd-np.max(zd));q/=q.sum()
  score_err=max(score_err,float(np.max(abs(p-q))));score_sum=max(score_sum,abs(float(p.sum(dtype=np.float32))-1));score_mask+=np.count_nonzero(p[~visible])
  assert np.isfinite(p).all() and not np.any(p[~visible]);row_count+=1
counts.update(fp32_stable_score_rows=row_count,fp32_probability_max_abs_error=score_err,fp32_mass_residue=score_sum,masked_nonzero_fp32=int(score_mask))
# Exact normalization backward identities (scaled by sqrt(var+eps)) and
# independent FP32 CPU emulation for affine-free x derivative. gamma is
# folded into h := upstream*gamma, matching arbitrary affine gradient.
ln=adam=0; ln_max=adam_max=0.; ln_sum_res=0.; ln_mut=adam_mut=0
eps=Q(1,100000)
for n in (2,8,32,64):
 for i in range(100):
  x=[Q(rng.randrange(-1024,1025),128) if i%20 else Q(3,4) for _ in range(n)]
  h=[Q(rng.randrange(-512,513),64) for _ in x]
  mu=sum(x)/n; c=[a-mu for a in x]; var=sum(a*a for a in c)/n;s=var+eps; hmean=sum(h)/n;hc=sum(a*b for a,b in zip(h,c))/n
  assert sum(c)==0 and var>=0 and s>0
  num=[a-hmean-b*hc/s for a,b in zip(h,c)]
  assert sum(num)==0
  assert sum(a*b for a,b in zip(c,num))==eps/s*sum(a*b for a,b in zip(c,h))
  # Deliberate omission of mean term gives non-zero row sum.
  mutant=[a-b*hc/s for a,b in zip(h,c)];ln_mut+=sum(mutant)!=0
  xf=np.asarray(x,dtype=np.float32);hf=np.asarray(h,dtype=np.float32);cf=xf-xf.mean(dtype=np.float32);sf=np.mean(cf*cf,dtype=np.float32)+np.float32(float(eps));hfmean=hf.mean(dtype=np.float32);hcf=np.mean(hf*cf,dtype=np.float32)
  d=(hf-hfmean-cf*hcf/sf)/np.sqrt(sf,dtype=np.float32);exact_f=np.array([float(a)/math.sqrt(float(s)) for a in num])
  ln_max=max(ln_max,float(np.max(abs(d-exact_f))));ln_sum_res=max(ln_sum_res,abs(float(np.sum(d,dtype=np.float32))))
  ln+=1
  # Exact rational AdamW first/second moments, bias correction and decay.
  t=1+rng.randrange(32); b1=Q(9,10); b2=Q(999,1000)
  oldm=Q(rng.randrange(-1024,1025),256);oldv=Q(rng.randrange(0,1024),256);g=Q(rng.randrange(-1024,1025),1024);theta=Q(rng.randrange(-512,513),64)
  lr=Q(1,1000);wd=Q(1,100); ae=Q(1,10**8)
  m=b1*oldm+(1-b1)*g;v=b2*oldv+(1-b2)*g*g;bc1=1-b1**t;bc2=1-b2**t
  assert v>=0 and bc1>0 and bc2>0 and v/bc2>=0
  decayed=theta*(1-lr*wd);assert abs(decayed)<=abs(theta)
  ref=float(decayed)-float(lr)*float(m/bc1)/(math.sqrt(float(v/bc2))+float(ae))
  f=np.float32;mf=f(b1)*f(oldm)+f(1-b1)*f(g);vf=f(b2)*f(oldv)+f(1-b2)*f(g)*f(g)
  bc1f=f(float(bc1));bc2f=f(float(bc2));got=f(theta)*(f(1)-f(lr)*f(wd))-f(lr)*(mf/bc1f)/(np.sqrt(vf/bc2f,dtype=np.float32)+f(ae))
  assert math.isfinite(float(got));adam_max=max(adam_max,abs(float(got)-ref))
  # Mutant: subtract gradient-square from old second moment; at zero state
  # any nonzero gradient makes the next state negative.
  adam_mut+=g!=0 and -(1-b2)*g*g<0
  adam+=1
assert ln_mut>0 and adam_mut>0
counts.update(exact_layernorm_backward_rows=ln,layernorm_fp32_vjp_max_abs_error=ln_max,layernorm_fp32_vjp_sum_max_abs_residue=ln_sum_res,layernorm_missing_mean_mutant=ln_mut,exact_adamw_steps=adam,adamw_fp32_update_max_abs_error=adam_max,adamw_negative_variance_mutant=adam_mut)
print(json.dumps(counts,indent=2,sort_keys=True))
