"""Exact independent double-loop Cauchy enumeration vs each checked recurrence."""
from fractions import Fraction as F
import itertools,random,json,pathlib
def at(xs,i):
 return xs[i] if 0<=i<len(xs) else F(0)
def direct(xs,ys,k):
 d={}
 for i,a in enumerate(xs):
  for j,b in enumerate(ys):
   d[i+j,j%2==0]=d.get((i+j,j%2==0),F(0))+a*b
 return d.get((k,True),F(0)),d.get((k,False),F(0))
def indexed(xs,ys,n,a,b,stride=2):
 if not n:return at(xs,a)*at(ys,b)
 return at(xs,2*n+a)*at(ys,b)+indexed(xs,ys,n-1,a,b+stride,stride)
def bucket(xs,ys,n,side):
 if not xs or not ys:return F(0)
 endpoint=at(xs,2*n+1)*ys[0] if side else xs[0]*at(ys,2*n+1)
 return endpoint+(bucket(xs[1:],ys[1:],n-1,not side) if n else 0)
def alternating(xs,ys,k,j,side,flip=True):
 term=at(xs,k)*at(ys,j)
 value=term if side else -term
 return value+(alternating(xs,ys,k-1,j+1,not side if flip else side,flip) if k else 0)
def paired(xs,ys,n,j,omit=False):
 if not n:return at(xs,1)*at(ys,j)+((1 if omit else -1)*at(xs,0)*at(ys,j+1))
 return at(xs,2*n+1)*at(ys,j)-at(xs,2*n)*at(ys,j+1)+paired(xs,ys,n-1,j+2,omit)
rng=random.Random(26122614)
count=dict(list_pairs=0,odd_degrees=0,direct_bucket_checks=0,recursive_bucket_checks=0,alternating_checks=0,paired_checks=0,equal_cancellations=0,idx_offset_cases=0,snoc_checks=0,shift_checks=0,wrong_stride_detected=0,wrong_direct_parity_detected=0,wrong_sign_detected=0,missing_negation_detected=0)
def check(xs,ys):
 for n in range((len(xs)+len(ys))//2+3):
  k=2*n+1;p,m=direct(xs,ys,k)
  assert indexed(xs,ys,n,1,0)==p and indexed(xs,ys,n,0,1)==m
  assert bucket(xs,ys,n,True)==p and bucket(xs,ys,n,False)==m
  assert alternating(xs,ys,k,0,True)==p-m
  assert paired(xs,ys,n,0)==p-m
  # Verify the exact index-set coverage independently of arithmetic.
  ij_true={(2*n+1-2*t,2*t) for t in range(n+1)}
  ij_false={(2*n-2*t,2*t+1) for t in range(n+1)}
  assert not ij_true&ij_false and ij_true|ij_false=={(k-j,j) for j in range(k+1)}
  count['odd_degrees']+=1;count['direct_bucket_checks']+=2;count['recursive_bucket_checks']+=2
  count['alternating_checks']+=1;count['paired_checks']+=1
  count['wrong_stride_detected']+=indexed(xs,ys,n,1,0,1)!=p
  count['wrong_direct_parity_detected']+=p!=m
  count['wrong_sign_detected']+=alternating(xs,ys,k,0,True,False)!=p-m
  count['missing_negation_detected']+=paired(xs,ys,n,0,True)!=p-m
  if xs==ys:
   assert p-m==0
   count['equal_cancellations']+=1
 # Arbitrary nonnegative offsets; direct formula, snoc and simultaneous shift
 # tested against fresh index enumeration (not just special parity case).
 for _ in range(4):
  n=rng.randrange(12);a=rng.randrange(5);b=rng.randrange(5)
  expected=sum((at(xs,2*(n-t)+a)*at(ys,b+2*t) for t in range(n+1)),F(0))
  assert indexed(xs,ys,n,a,b)==expected
  assert indexed(xs,ys,n+1,a,b)==indexed(xs,ys,n,a+2,b)+at(xs,a)*at(ys,2*(n+1)+b)
  assert indexed([F(13)]+xs,[F(-17)]+ys,n,a+1,b+1)==expected
  count['idx_offset_cases']+=1;count['snoc_checks']+=1;count['shift_checks']+=1
 count['list_pairs']+=1
cases=[[],[F(1)],[F(-2)],[F(1),F(2)],[F(0),F(-1,3),F(0),F(4,7)]]
for xs,ys in itertools.product(cases,repeat=2):check(xs,ys)
for _ in range(640):
 xs=[F(rng.randint(-1000,1000),rng.randint(1,100)) for _ in range(rng.randrange(25))]
 ys=[F(rng.randint(-1000,1000),rng.randint(1,100)) for _ in range(rng.randrange(25))]
 check(xs,ys);check(xs,xs)
q=[F(((-1)**i)*(2**4096+i),2**2048+i+1) for i in range(8)];check(q,q)
# Concrete counterexamples for four exact changed definitions.
q=[F(1),F(2),F(3),F(4)]
assert indexed(q,q,1,1,0)==10 and indexed(q,q,1,1,0,1)==8
a=[F(1),F(2)];b=[F(3),F(4)]
assert indexed(a,b,0,1,0)==6 and indexed(a,b,0,0,1)==4
assert alternating(a,a,1,0,True)==0 and alternating(a,a,1,0,True,False)==4
assert paired(a,a,0,0)==0 and paired(a,a,0,0,True)==4
assert all(count[k]>0 for k in count if k.endswith('_detected'))
count.update(negative_examples={'wrong_stride':'Q=[1,2,3,4], even-j bucket degree3: expected10, mutant8','wrong_direct_parity':'A=[1,2], B=[3,4], odd-j bucket degree1: expected4, mutant6','wrong_sign':'Q=[1,2], degree1: expected0, mutant4','missing_negation':'Q=[1,2], first pair degree1: expected0, mutant4'},scope='Independent exact Fraction direct enumeration, not native Rattle arithmetic or full Bostan-Mori series theorem.')
pathlib.Path('oracle.json').write_text(json.dumps(count,indent=2)+'\n');print(json.dumps(count))
