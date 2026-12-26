"""Independent exact finite-support/product and degree-capped coefficient-driver oracle."""
from fractions import Fraction as F
import random,json,pathlib
def at(xs,i):return xs[i] if 0<=i<len(xs) else F(0)
def conv(a,b):
 if not a or not b:return []
 out=[F(0)]*(len(a)+len(b)-1)
 for i,x in enumerate(a):
  if not x:continue
  for j,y in enumerate(b):
   if y:out[i+j]+=x*y
 return out
def direct(a,b,k,signed=False):
 return sum((at(a,k-j)*at(b,j)*(-1 if signed and j%2 else 1) for j in range(k+1)),F(0))
def qminus(q):return [x if i%2==0 else -x for i,x in enumerate(q)]
def support_bound(a,b):return len(a)+len(b)-1 if a and b else 0
def coeff(p,q,k):
 if not at(q,0):raise ZeroDivisionError('zero denominator constant')
 tail=[(j,q[j]) for j in range(1,len(q)) if q[j]];f=[]
 for i in range(k+1):
  f.append((at(p,i)-sum((x*f[i-j] for j,x in tail if j<=i),F(0)))/q[0])
 return f[-1]
def step(p,q,k,padded=False,mutant=None):
 M=max(len(p),len(q));L=len(q);h,r=divmod(k,2)
 num=conv(p,qminus(q));den=conv(q,qminus(q))
 pm=h+1 if padded else M;qm=h+1 if padded else L
 if mutant=='numerator-too-short':pm=len(p)
 if mutant=='denominator-too-short':qm=L//2
 if mutant=='capacity-growth':pm=M+1
 pp=[at(num,2*i+r) for i in range(pm)]
 qq=[at(den,2*i) for i in range(qm)]
 return pp,qq,h,num,den
def driver(p,q,k,padded=False):
 if not at(q,0):raise ZeroDivisionError('zero denominator constant')
 while k:
  p,q,k,_,_=step(p,q,k,padded)
 return at(p,0)/q[0]
rng=random.Random(26122617)
cnt=dict(support_pairs=0,ordinary_coefficient_checks=0,signed_coefficient_checks=0,ordinary_beyond_support=0,signed_beyond_support=0,degree_driver_cases=0,driver_halvings=0,global_numerator_coefficients=0,global_denominator_coefficients=0,capacity_invariants=0,unit_checks=0,padded_equivalences=0,ordinary_quotient_matches=0,huge_index_cases=0,huge_index_halvings=0,huge_size_invariants=0,huge_known_answers=0,zero_denominator_refusals=0)
def sample():return F(rng.randint(-4,4),rng.randint(1,7))
def check_support(a,b):
 bound=support_bound(a,b);c=conv(a,b);s=conv(a,qminus(b))
 # Direct term enumeration is independent of the convolution's double-loop assembly.
 for k in range(len(a)+len(b)+5):
  assert at(c,k)==direct(a,b,k) and at(s,k)==direct(a,b,k,True)
  cnt['ordinary_coefficient_checks']+=1;cnt['signed_coefficient_checks']+=1
  if k>=bound:
   assert at(c,k)==at(s,k)==0
   cnt['ordinary_beyond_support']+=1;cnt['signed_beyond_support']+=1
 cnt['support_pairs']+=1
def check_driver(p,q,k):
 expected=coeff(p,q,k);padded=driver(p,q,k,True)
 assert padded==expected
 M=max(len(p),len(q));L=len(q);pp,qq,kk=p,q,k
 while kk:
  a,b,h,num,den=step(pp,qq,kk)
  assert h<kk and len(b)==L and len(a)==M and max(len(a),len(b))==M
  assert b[0]==qq[0]**2 and b[0]
  # Cover every possible nonzero coefficient, plus beyond finite supports.
  for i in range(max(len(num),len(den),M,L)+4):
   assert at(a,i)==direct(pp,qq,2*i+kk%2,True)
   assert at(b,i)==direct(qq,qq,2*i,True)
   cnt['global_numerator_coefficients']+=1;cnt['global_denominator_coefficients']+=1
  pp,qq,kk=a,b,h
  cnt['driver_halvings']+=1;cnt['capacity_invariants']+=1;cnt['unit_checks']+=1
 got=at(pp,0)/qq[0]
 assert got==padded==expected
 cnt['degree_driver_cases']+=1;cnt['padded_equivalences']+=1;cnt['ordinary_quotient_matches']+=1
cases=[[],[F(1)],[F(0)],[F(-1,2),F(0)],[F(1),F(2),F(0),F(1,3)]]
for a in cases:
 for b in cases:check_support(a,b)
for _ in range(240):
 a=[sample() for _ in range(rng.randrange(12))];b=[sample() for _ in range(rng.randrange(12))]
 check_support(a,b)
 if not b:b=[F(1)]
 if not b[0]:b[0]=F(-1,3)
 check_driver(a,b,rng.randrange(64))
for k in (0,1,2,3,4,7,8,15,16,31,32,63,64,127,128,255,256,511,512,1024):
 check_driver([F(1)],[F(1),F(-1),F(-1)],k)
check_driver([F(2**4096+1,2**2048+1)],[F(1),F(-1)],13)
# Genuine degree-capped driver at arbitrary-size query indexes, with independently
# known periodic coefficients. No enormous zero-padding or direct recurrence.
for bits in (64,128,256,512,1024,4096):
 k=rng.getrandbits(bits)
 for period in (1,2,3,5,7):
  p=[F(1),F(-2,3),F(5,7)]
  q=[F(1)]+[F(0)]*(period-1)+[F(-1)]
  expected=sum((x for j,x in enumerate(p) if k>=j and (k-j)%period==0),F(0))
  M,L=max(len(p),len(q)),len(q);pp,qq,kk=p,q,k
  while kk:
   pp,qq,h,_,_=step(pp,qq,kk)
   assert h<kk and len(pp)==M and len(qq)==L and qq[0]==1
   kk=h;cnt['huge_index_halvings']+=1;cnt['huge_size_invariants']+=1
  assert at(pp,0)/qq[0]==expected
  cnt['huge_index_cases']+=1;cnt['huge_known_answers']+=1
# Five concrete mutant controls.
assert direct([F(1)],[F(1)],0)==1 # bound0 would falsely require zero
assert at([F(3),F(4)],0)!=at([F(3),F(4)],1) # wrong-first term
p,q=[F(1)],[F(1),F(0),F(1)]
a,b,h,nu,de=step(p,q,2,mutant='numerator-too-short')
assert at(a,1)==0 and at(nu,2)==1
p,q=[F(1)],[F(1),F(1)]
a,b,h,nu,de=step(p,q,2,mutant='denominator-too-short')
assert at(b,1)==0 and at(de,2)==-1
a,b,h,nu,de=step([F(1)],[F(1)],2,mutant='capacity-growth')
assert len(a)==2 and max(len(a),len(b))==2 and at(a,1)==0 # capacity false only, values can still be exact
for q in ([],[F(0)],[F(0),F(1)]):
 try:driver([F(1)],q,4);raise AssertionError('zero constant accepted')
 except ZeroDivisionError:cnt['zero_denominator_refusals']+=1
cnt.update(negative_examples={'product-too-short':'[1]*[1] at0=1, cannot claim support0','wrong-first-term':'[3,4] first coefficient3, mutant4','numerator-too-short':'P=[1],Q=[1,0,1],bit0 coefficient at1=1, mutant0','denominator-too-short':'Q=[1,1] reduced denominator at1=−1, mutant0','capacity-growth':'P=Q=[1] cap1, mutant cap2 with zero padding; size invariant false, not necessarily value failure'},scope='Exact Fraction reference. Huge cases exercise degree-capped mathematical algorithm; no native Rattle arithmetic or timing validation.')
pathlib.Path('oracle.json').write_text(json.dumps(cnt,indent=2)+'\n');print(json.dumps(cnt))
