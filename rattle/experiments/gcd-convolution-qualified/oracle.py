import random,json,itertools
R=random.Random(62505);B=2**32
def shiftat(p,s,k):return p[k-s] if s<=k and k-s<len(p) else 0
def conv_at(a,b,k):
 lo=hi=0
 for i,x in enumerate(a):
  z=lo+x*shiftat(b,i,k);hi+=z//B;lo=z%B
 return lo+B*hi
def independent(a,b):
 if not a or not b:return []
 c=[0]*(len(a)+len(b)-1)
 for i,x in enumerate(a):
  for j,y in enumerate(b):c[i+j]+=x*y
 return c
cases=0;max_high=0;shiftchecks=0
for n,m in ((0,0),(0,7),(7,0),(1,1),(2,3),(7,9),(32,31),(128,127)):
 for mode in ('max','rand'):
  a=[65535 if mode=='max' else R.randrange(65536) for _ in range(n)]
  b=[65535 if mode=='max' else R.randrange(65536) for _ in range(m)]
  c=independent(a,b)
  for k in range(n+m+3):
   z=conv_at(a,b,k);assert z==(c[k] if k<len(c) else 0);cases+=1;max_high=max(max_high,z//B)
  for s in (0,1,3,2**32,2**64-1):
   for k in (0,1,3,2**32,2**64-1):
    assert shiftat(a,s,k)==(a[k-s] if s<=k<s+len(a) else 0);shiftchecks+=1
# The three wrong controls have observable exact counterexamples.
assert shiftat([7],1,0)==0
assert conv_at([65535,65535],[65535,65535],1)>B
assert conv_at([2,3],[5,7],1)==29
print(json.dumps(dict(convolution_coefficient_cases=cases,shift_cases=shiftchecks,max_high=max_high,shift_mutant_witness={'poly':[7],'shift':1,'k':0,'expected':0},carry_mutant_witness={'a':[65535,65535],'b':[65535,65535],'k':1,'exact':2*65535**2},index_mutant_witness={'a':[2,3],'b':[5,7],'k':1,'exact':29})))
