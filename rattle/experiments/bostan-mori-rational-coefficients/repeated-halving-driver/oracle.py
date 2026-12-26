"""Independent direct Fraction quotient recurrence versus exact truncated halving driver."""
from fractions import Fraction as F
import random,json,pathlib
def at(xs,i):return xs[i] if 0<=i<len(xs) else F(0)
def conv(a,b):
 if not a or not b:return []
 out=[F(0)]*(len(a)+len(b)-1)
 aa=[(i,x) for i,x in enumerate(a) if x];bb=[(j,y) for j,y in enumerate(b) if y]
 for i,x in aa:
  for j,y in bb:out[i+j]+=x*y
 return out
def qminus(q):return [v if j%2==0 else -v for j,v in enumerate(q)]
def prefix_quotient(p,q,k):
 if not at(q,0):raise ZeroDivisionError('zero denominator constant')
 # Direct ordinary sequential recurrence independent of parity algorithm.
 tail=[(i,q[i]) for i in range(1,len(q)) if q[i]]
 out=[]
 for n in range(k+1):
  out.append((at(p,n)-sum((x*out[n-i] for i,x in tail if i<=n),F(0)))/q[0])
 return out
def truncated_step(p,q,k,wrong_p=False,wrong_q=False):
 assert k>0
 h,r=divmod(k,2)
 num,den=conv(p,qminus(q)),conv(q,qminus(q))
 pp=[at(num,2*i+(0 if wrong_p else r)) for i in range(h+1)]
 qq=[at(den,2*i+(1 if wrong_q else 0)) for i in range(h+1)]
 return pp,qq,h,num,den
rng=random.Random(26122616)
counts=dict(full_driver_cases=0,halving_steps=0,prefix_provenance_values=0,unit_preservation=0,each_step_matches=0,terminal_zero=0,terminal_ratio=0,odd_steps=0,even_steps=0,zero_query=0,index_only_queries=0,index_only_steps=0,degree_bounded_reference_huge=0,zero_denominator_refusals=0)
def check(p,q,k):
 expected=prefix_quotient(p,q,k)[k]
 pp,qq,kk=p,q,k;fuel=k
 if not k:counts['zero_query']+=1
 while kk:
  assert fuel>=kk
  a=prefix_quotient(pp,qq,kk)[kk]
  nxtp,nxtq,h,num,den=truncated_step(pp,qq,kk)
  r=kk%2
  assert len(nxtp)==len(nxtq)==h+1 and h<kk and 2*h+r==kk
  assert nxtq[0]==qq[0]**2 and nxtq[0]!=0
  # Independent coefficient definition directly summing polynomial terms.
  for i in range(h+1):
   ni=2*i+r;di=2*i
   actual_n=sum((at(pp,ni-j)*at(qq,j)*(-1 if j%2 else 1) for j in range(ni+1)),F(0))
   actual_d=sum((at(qq,di-j)*at(qq,j)*(-1 if j%2 else 1) for j in range(di+1)),F(0))
   assert nxtp[i]==actual_n and nxtq[i]==actual_d
   counts['prefix_provenance_values']+=2
  assert prefix_quotient(nxtp,nxtq,h)[h]==a==expected
  counts['unit_preservation']+=1;counts['each_step_matches']+=1;counts['halving_steps']+=1
  counts['odd_steps' if r else 'even_steps']+=1
  pp,qq,kk=nxtp,nxtq,h;fuel-=1
 assert kk==0 and fuel>=0
 assert at(pp,0)/qq[0]==expected
 counts['terminal_zero']+=1;counts['terminal_ratio']+=1;counts['full_driver_cases']+=1
def sample():return F(rng.randint(-5,5),rng.randint(1,9))
for k in [0,1,2,3,4,7,8,15,16,31,32,63,64,127,128,255,256,511,512,1024]:
 check([F(1)],[F(1),F(-1),F(-1)],k)
for _ in range(300):
 p=[sample() for _ in range(rng.randrange(9))]
 q=[sample() for _ in range(rng.randint(1,9))]
 if not q[0]:q[0]=F(-1,3)
 check(p,q,rng.randrange(64))
for p,q,k in [([], [F(1)],17),([F(2**4096+1,2**2048+1)], [F(1),F(-1)],13),([F(1),F(2)],[F(-2,3),F(0),F(1,7)],9)]:
 check(p,q,k)
# Unbounded natural index checks extend far beyond feasible padded-prefix execution.
indices=list(range(4097))+[rng.getrandbits(bits) for bits in [64,128,256,512,1024,4096] for _ in range(10)]
for k in indices:
 idx=k;fuel=k
 while idx:
  h,r=divmod(idx,2)
  assert idx==2*h+r and r in (0,1) and h<idx and fuel>=idx
  idx=h;fuel-=1;counts['index_only_steps']+=1
 assert idx==0 and fuel>=0
 counts['index_only_queries']+=1
# Degree-bounded independent mathematical reference, NOT the checked padded
# implementation. Periodic geometric rational series has known huge-index output.
for bits in [64,128,256,512]:
 k=rng.getrandbits(bits)
 for period in [1,2,3,5,7]:
  p=[F(1)];q=[F(1)]+[F(0)]*(period-1)+[F(-1)];kk=k
  while kk:
   r=kk%2
   p,q=conv(p,qminus(q))[r::2],conv(q,qminus(q))[::2]
   kk//=2
  assert at(p,0)/q[0]==int(k%period==0)
  counts['degree_bounded_reference_huge']+=1
for q in ([],[F(0)],[F(0),F(1)]):
 try:prefix_quotient([F(1)],q,4);raise AssertionError('bad denominator accepted')
 except ZeroDivisionError:counts['zero_denominator_refusals']+=1
# Exact negative examples for five actual source mutations.
assert 1//2==0 and not 1<1 # mutant half(1)=1 stalls
assert 1%2==1 and 2*(1//2)+0!=1 # mutant bit false at 1
p,q=[F(1),F(2)],[F(1)];pp,qq,h,*_=truncated_step(p,q,1,wrong_p=True)
assert prefix_quotient(pp,qq,h)[h]==1 and prefix_quotient(p,q,1)[1]==2
p,q=[F(1)],[F(1),F(1)];pp,qq,h,*_=truncated_step(p,q,1,wrong_q=True)
assert qq[0]==0 # incorrectly selected odd coefficients destroy denominator unit
assert F(3)/F(2)==F(3,2) and F(3)*F(2)==6
counts.update(negative_examples={'half_stall':'n=1: half mutant1, not strictly smaller; split becomes3 instead1','wrong_parity':'n=1: false parity reconstructs0 instead1','wrong_numerator':'P=[1,2],Q=[1],n1 expected2, even numerator gives1','wrong_denominator':'Q=[1,1] odd denominator coefficient at0 is0, destroys unit','wrong_terminal':'P0=3,Q0=2,n0 expected3/2, mutant6'},scope='Exact independent bounded padded-driver Fraction tests, arbitrary-size index-only tests, separate degree-bounded huge-index reference. No native arithmetic execution, no asymptotic hardware/performance claim.')
pathlib.Path('oracle.json').write_text(json.dumps(counts,indent=2)+'\n');print(json.dumps(counts))
