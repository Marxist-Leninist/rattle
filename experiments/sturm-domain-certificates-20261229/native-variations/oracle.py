import itertools,json
def next_sign(p,c): return p if c==0 else c
def delta(p,c):
    if p==0:return 0
    if c==0:return 0
    return 0 if p==c else 1
cases=updates=splits=0
for k in range(11):
 for seq in itertools.product(range(3),repeat=k):
  p=v=0
  for c in seq:
   v+=delta(p,c);p=next_sign(p,c);updates+=1
  nz=[x for x in seq if x]
  assert v==sum(a!=b for a,b in zip(nz,nz[1:]));cases+=1
for l in range(65):
 for m in range(l+1):
  for r in range(m+1):
   assert (l-m)+(m-r)==l-r;splits+=1
print(json.dumps(dict(sequences=cases,updates=updates,intervalSplitTriples=splits,scope="independent finite reference, not native bulk execution")))

