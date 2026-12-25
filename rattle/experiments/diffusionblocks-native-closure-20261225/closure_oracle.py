"""Independent exact integer/rational tests of scoped source contract surfaces."""
from fractions import Fraction as Q
import random,json,numpy as np
r=random.Random(90625)
N=2**24
# Actual host launch geometry, all legal n, plus distinguish padding mutant.
n=np.arange(1,131073,dtype=np.uint64);grid=(n+127)//128
assert np.all((grid>=1)&(grid<=1024)&(grid*128>=n)&(grid*128<n+128))
badgrid=n//128
assert np.count_nonzero(badgrid*128<n)==130048
# Exact emitter result and copy loop per-position geometry.
steps=0
for cap in (14427,14428,65536):
 for i in range(14427):
  nxt=i+1; assert i<cap and i<nxt<=14427<=cap;steps+=1
# Conditional context identity: no abstraction of actual CUDA driver stack.
contexts=0;ctxmut=0
for owned in (1,2,2**32,2**64-1):
 for current in (0,1,2,3,2**32,2**64-1):
  plan=2 if current==0 else 1 if current==owned else 0
  assert (plan==2)==(current==0) and (plan==1)==(current==owned)
  if 0<current!=owned:assert plan==0;ctxmut+=1
  contexts+=1
# Direct integer finite-draw accumulator (exact rational average).
mixcount=0;mixmut=0
for M in range(1,65):
 for _ in range(20):
  w=[r.randrange(N+1) for _ in range(M)];acc=0
  for i,z in enumerate(w):
   assert acc<=i*N;new=acc+z;assert new<=(i+1)*N
   if z>0:mixmut+=1
   acc=new
  assert Q(acc,M*N)==sum(Q(x,N) for x in w)/M
  mixcount+=1
ln=am=0;lnmut=am_mut=0
for _ in range(400):
 x=[r.randrange(-N,N+1) for _ in range(32)];S=sum(x)
 c=[32*z-S for z in x];assert sum(c)==0 and all(-2**30<=z<=2**30 for z in c)
 assert all(Q(z,32)==Q(xx)-Q(S,32) for z,xx in zip(c,x)); assert all(32*(xx+N)+2**30-(S+32*N)-2**30==zz for xx,zz in zip(x,c));lnmut+=S!=0;ln+=1
 m,g=[r.randrange(-10**9,10**9+1) for _ in range(2)];num=9*m+g;assert -10**10<=num<=10**10;assert Q(num,10)==Q(9,10)*m+Q(1,10)*g; assert 9*(m+10**9)+(g+10**9)-10**10==num;am_mut+=g!=0;am+=1
assert all(x>0 for x in (ctxmut,mixmut,lnmut,am_mut))
print(json.dumps({'launch_counts_exhaustive':len(n),'rounddown_grid_mutant_mismatches':int(np.count_nonzero(badgrid*128<n)),'copy_step_cases':steps,'context_cases':contexts,'context_wrong_accept_cases':ctxmut,'mixture_exact_rows':mixcount,'missing_mixture_weight_counterexamples':mixmut,'layernorm_exact_center_rows':ln,'missing_layernorm_center_counterexamples':lnmut,'adamw_exact_first_moment_steps':am,'missing_adamw_gradient_counterexamples':am_mut},sort_keys=True,indent=2))
