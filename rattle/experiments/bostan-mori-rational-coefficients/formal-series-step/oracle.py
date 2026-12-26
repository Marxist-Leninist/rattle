"""Independent exact Fraction quotient recurrence and direct polynomial convolution."""
from fractions import Fraction as F
import itertools,json,pathlib,random
def at(xs,i):return xs[i] if 0<=i<len(xs) else F(0)
def conv(xs,ys):
 if not xs or not ys:return []
 out=[F(0)]*(len(xs)+len(ys)-1)
 for i,a in enumerate(xs):
  for j,b in enumerate(ys):out[i+j]+=a*b
 return out
def coefficient(xs,ys,k):
 return sum((at(xs,k-j)*at(ys,j) for j in range(k+1)),F(0))
def quotient(p,q,last,wrong_residual=False):
 if not at(q,0):raise ZeroDivisionError('zero denominator constant')
 vals=[]
 for k in range(last+1):
  residual=sum((at(q,j)*vals[k-j] for j in range(1,k+1)),F(0))
  vals.append((at(p,k)+(residual if wrong_residual else -residual))/q[0])
 return vals
def qminus(q):return [v if i%2==0 else -v for i,v in enumerate(q)]
def reduce_step(p,q,parity):
 den=conv(q,qminus(q));num=conv(p,qminus(q))
 return num[parity::2],den[::2],num,den
rng=random.Random(26122615)
counts=dict(quotient_cases=0,original_prefix_equations=0,reduced_prefix_equations=0,even_coefficients=0,odd_coefficients=0,product_assoc_checks=0,even_support_checks=0,nonzero_reduced_constants=0,unique_prefix_corruptions=0,arbitrary_even_decimation_checks=0,other_assoc_checks=0,iterated_reference_cases=0,zero_constant_refusals=0)
def sample():return F(rng.randint(-9,9),rng.randint(1,11))
def study(p,q,n):
 assert q and q[0]
 original=quotient(p,q,2*n+1)
 for k in range(2*n+2):
  assert coefficient(original,q,k)==at(p,k)
  counts['original_prefix_equations']+=1
 num,den=conv(p,qminus(q)),conv(q,qminus(q))
 assert den[0]==q[0]**2 and den[0]!=0;counts['nonzero_reduced_constants']+=1
 for k in range(1,len(den),2):
  assert den[k]==0;counts['even_support_checks']+=1
 # F*(Q*Q-) = (F*Q)*Q- through the observed finite prefix.
 fq=conv(original,q)
 for k in range(2*n+2):
  assert coefficient(original,den,k)==coefficient(fq,qminus(q),k)==at(num,k)
  counts['product_assoc_checks']+=1
 for parity,field in [(0,'even_coefficients'),(1,'odd_coefficients')]:
  rp,rq,_,_=reduce_step(p,q,parity)
  reduced=quotient(rp,rq,n)
  for i,v in enumerate(reduced):
   assert v==original[2*i+parity]
   assert coefficient(reduced,rq,i)==at(rp,i)
   counts[field]+=1;counts['reduced_prefix_equations']+=1
  # A one-coefficient mutation must invalidate at least that original reduced equation.
  changed=reduced.copy();j=rng.randrange(n+1);changed[j]+=F(1,13)
  assert coefficient(changed,rq,j)!=at(rp,j)
  counts['unique_prefix_corruptions']+=1
 counts['quotient_cases']+=1
for p,q in [([], [F(1)]),([F(1)],[F(1),F(-1)]),([F(1),F(2)], [F(-2,3),F(0),F(7,9)]),([F(2**4096+1,2**2048+1)],[F(-3,7),F(1,9)])]:study(p,q,8)
for _ in range(320):
 p=[sample() for _ in range(rng.randrange(10))];q=[sample() for _ in range(rng.randint(1,10))]
 if not q[0]:q[0]=F(-1,7)
 study(p,q,rng.randrange(24)+1)
# Arbitrary even-support denominators (including zero constant) and unrelated
# finite sequences, not just Q Q(-x) examples.
for _ in range(240):
 a=[sample() for _ in range(rng.randrange(1,26))];d=[sample() if i%2==0 else F(0) for i in range(rng.randrange(1,20))]
 for k in range(24):
  parity=k%2
  assert coefficient(a,d,k)==coefficient(a[parity::2],d[::2],k//2)
  counts['arbitrary_even_decimation_checks']+=1
 b=[sample() for _ in range(rng.randrange(8))];c=[sample() for _ in range(rng.randrange(8))]
 ab=conv(a,b);bc=conv(b,c)
 for k in range(20):
  assert coefficient(ab,c,k)==coefficient(a,bc,k)
  counts['other_assoc_checks']+=1
# Iterative reference only: one-step theorem is formal, this loop remains a test.
for _ in range(96):
 p=[sample() for _ in range(rng.randrange(6))];q=[sample() for _ in range(rng.randrange(1,6))]
 if not q[0]:q[0]=F(1)
 k=rng.randrange(1,129);expected=quotient(p,q,k)[k]
 pp,qq,kk=p,q,k
 while kk:
  pp,qq,_,_=reduce_step(pp,qq,kk%2);kk//=2
 assert at(pp,0)/qq[0]==expected
 counts['iterated_reference_cases']+=1
for q in ([],[F(0)],[F(0),F(1)]):
 try:quotient([F(1)],q,4);raise AssertionError('invalid denominator accepted')
 except ZeroDivisionError:counts['zero_constant_refusals']+=1
# Exact witnesses for the deliberately false proof variants.
assert coefficient(conv([F(1)],[F(2)]),[F(3)],0)==6 and coefficient([F(1)],conv([F(2)],[F(2)]),0)==4
assert coefficient([F(1),F(2)],[F(1)],1)==2 and coefficient([F(1)],[F(1)],0)==1
assert coefficient([F(1),F(1)],qminus([F(1),F(1)]),1)==0 and coefficient([F(1),F(1)],[F(1),F(1)],1)==2
assert quotient([F(1)],[F(1),F(1)],1)==[F(1),F(-1)]
bad=quotient([F(1)],[F(1),F(1)],1,True);assert bad==[F(1),F(1)] and coefficient(bad,[F(1),F(1)],1)==2
counts.update(negative_examples={'wrong_association':'F=[1],G=[2],H=[3]: expected6, G*G gives4','wrong_odd_projection':'F=[1,2],D=[1] odd coefficient2, even projection1','wrong_sign':'P=Q=[1,1] signed product degree1 expected0, no sign flip2','wrong_residual':'P=[1],Q=[1,1] quotient coefficient1 expected−1, plus residual+1 gives product2, not0'},scope='Independent exact Fraction reference, bounded concrete cases; only one-step finite-prefix theorem checked, not native arithmetic nor arbitrary iteration or analytic convergence.')
pathlib.Path('oracle.json').write_text(json.dumps(counts,indent=2)+'\n');print(json.dumps(counts))
