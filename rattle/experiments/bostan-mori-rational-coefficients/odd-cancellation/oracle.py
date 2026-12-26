"""Independent direct Cauchy-sum oracle versus endpoint-recursive odd buckets."""
from fractions import Fraction as F
import random,json,itertools,pathlib
def at(xs,n):
 return xs[n] if 0<=n<len(xs) else F(0)
def bucket(xs,ys,n,side,mutant=None):
 if not xs or not ys:return F(0)
 # True corresponds to even exponent j of B(x); False to odd.
 if side:
  endpoint=at(xs[1:],n if mutant=='wrong-endpoint' and n>0 else 2*n)*ys[0]
 else:
  endpoint=xs[0]*at(ys[1:],2*n)
  if mutant=='missing-opposite' and n==0:endpoint=F(0)
 return endpoint+(bucket(xs[1:],ys[1:],n-1,not side,mutant) if n else 0)
def cauchy(xs,ys):
 out={}
 for i,a in enumerate(xs):
  for j,b in enumerate(ys):
   pair=(i+j,j%2==0)
   out[pair]=out.get(pair,F(0))+a*b
 return out
rng=random.Random(261226)
counts=dict(list_pairs=0,odd_index_checks=0,bucket_checks=0,swapped_bucket_checks=0,equal_list_cancellation_checks=0,missing_opposite_wrong=0,wrong_endpoint_wrong=0)
def check(xs,ys):
 d=cauchy(xs,ys)
 # Include several zero-padded degrees beyond finite product support.
 for n in range((len(xs)+len(ys))//2+4):
  k=2*n+1
  counts['odd_index_checks']+=1
  for side in (True,False):
   a=bucket(xs,ys,n,side)
   assert a==d.get((k,side),F(0))
   assert a==bucket(ys,xs,n,not side)
   counts['bucket_checks']+=1
   counts['swapped_bucket_checks']+=1
   for mutant,field in [('missing-opposite','missing_opposite_wrong'),('wrong-endpoint','wrong_endpoint_wrong')]:
    counts[field]+=bucket(xs,ys,n,side,mutant)!=a
  if xs==ys:
   assert bucket(xs,ys,n,True)-bucket(xs,ys,n,False)==0
   counts['equal_list_cancellation_checks']+=1
 counts['list_pairs']+=1
for xs,ys in itertools.product([[],[F(1)],[F(-1)],[F(1),F(2)],[F(0),F(-1,3),F(0),F(4,7)]],repeat=2):check(xs,ys)
for _ in range(640):
 xs=[F(rng.randint(-10000,10000),rng.randint(1,1000)) for _ in range(rng.randint(0,32))]
 ys=[F(rng.randint(-10000,10000),rng.randint(1,1000)) for _ in range(rng.randint(0,32))]
 check(xs,ys);check(xs,xs)
# Long rational lists with 4096-bit magnitudes (not bounded machine words).
q=[F(((-1)**i)*(2**4096+i),2**2048+i+1) for i in range(8)]
check(q,q)
# Concrete counterexamples are separate from checker diagnostics.
a=[F(1),F(2)]
assert bucket(a,a,0,True,'missing-opposite')-bucket(a,a,0,False,'missing-opposite')==2
b=[F(1),F(2),F(3),F(4)]
assert bucket(b,b,1,True,'wrong-endpoint')-bucket(b,b,1,False,'wrong-endpoint')==-1
assert counts['missing_opposite_wrong']>0 and counts['wrong_endpoint_wrong']>0
counts.update(negative_examples={'missing_opposite':'Q=[1,2], degree1, incorrect=2','wrong_endpoint':'Q=[1,2,3,4], degree3, incorrect=-1'},scope='Exact Python Fraction enumeration against recursive endpoint definition. Not a runtime execution of Rattle rational arithmetic or a formal proof of equivalence to conventional Cauchy enumeration.')
pathlib.Path('oracle.json').write_text(json.dumps(counts,indent=2)+'\n')
print(json.dumps(counts))
