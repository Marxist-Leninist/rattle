"""Stable CSR grouping for duplicate-index FP32 scatter-add. Source-only."""
import random, struct, math, json
def f32(x): return struct.unpack('<f',struct.pack('<f',x))[0]
def bits(x): return struct.pack('<f',x)
def plan(idx,n):
 if not isinstance(n,int) or not 1<=n<=65536 or len(idx)>1048576: raise ValueError('bounds')
 if any(type(i)!=int or i<0 or i>=n for i in idx): raise ValueError('index')
 counts=[0]*n
 for i in idx: counts[i]+=1
 offsets=[0]
 for c in counts: offsets.append(offsets[-1]+c)
 curs=offsets[:-1].copy(); order=[0]*len(idx)
 for j,i in enumerate(idx):
  order[curs[i]]=j; curs[i]+=1
 assert curs==offsets[1:]
 return offsets,order
def check(idx,n,offsets,order):
 if len(offsets)!=n+1 or offsets[0]!=0 or offsets[-1]!=len(idx) or len(order)!=len(idx): return False
 if any(type(x)!=int for x in offsets+order): return False
 if any(a>b or a<0 or b>len(idx) for a,b in zip(offsets,offsets[1:])): return False
 if sorted(order)!=list(range(len(idx))): return False
 for i in range(n):
  part=order[offsets[i]:offsets[i+1]]
  if any(idx[j]!=i for j in part) or any(a>=b for a,b in zip(part,part[1:])): return False
 return True
def scattered(idx,src,initial):
 out=[r[:] for r in initial]
 for j,i in enumerate(idx):
  for c,x in enumerate(src[j]): out[i][c]=f32(out[i][c]+x)
 return out
def gathered(src,initial,offsets,order,mode='normal'):
 out=[]
 for i,row in enumerate(initial):
  part=order[offsets[i]:offsets[i+1]]
  if mode=='reverse': part=part[::-1]
  if mode=='omit': part=part[1:]
  r=row[:]
  for j in part:
   for c,x in enumerate(src[j]): r[c]=f32(r[c]+x)
  out.append(r)
 return out
def run():
 rng=random.Random(672099); cases=0; words=0; reverse=omit=0; plan_bad=0; terms=0
 for t in range(240):
  n=rng.randint(1,20); w=rng.randint(1,8); m=rng.randint(0,129)
  idx=[rng.randrange(n) for _ in range(m)]
  if t%7==0: idx=[0]*m
  vals=[0.,-0.,1.,-1.,1e8,-1e8,1e-30,-1e-30,2**-149,-2**-149]
  sample=lambda:f32(rng.choice(vals) if rng.randrange(3) else rng.uniform(-10,10))
  src=[[sample() for _ in range(w)] for _ in idx]
  init=[[sample() for _ in range(w)] for _ in range(n)]
  offsets,order=plan(idx,n); assert check(idx,n,offsets,order)
  a=scattered(idx,src,init); b=gathered(src,init,offsets,order)
  ar=gathered(src,init,offsets,order,'reverse'); ao=gathered(src,init,offsets,order,'omit')
  for i in range(n):
   for c in range(w):
    assert bits(a[i][c])==bits(b[i][c])
    reverse+=bits(a[i][c])!=bits(ar[i][c]); omit+=bits(a[i][c])!=bits(ao[i][c]); words+=1
  if m:
   bad=order[:];bad[0]=m; assert not check(idx,n,offsets,bad);plan_bad+=1
  for i in range(n):
   if offsets[i+1]-offsets[i]>1:
    bad=order[:];j=offsets[i];bad[j],bad[j+1]=bad[j+1],bad[j]
    assert not check(idx,n,offsets,bad);plan_bad+=1;break
  cases+=1;terms+=m*w
 for idx,n in [([-1],1),([1],1),([0.0],1),([],0),([],65537)]:
  try:plan(idx,n);raise AssertionError('bad accepted')
  except ValueError:plan_bad+=1
 assert reverse>0 and omit>0
 return {'cases':cases,'bit_exact_fp32_words':words,'source_additions':terms,'reverse_order_mutation_changed_words':reverse,'omit_term_mutation_changed_words':omit,'invalid_plan_controls_rejected':plan_bad,'scope':'stdlib FP32 round once per addition; source-only, no GPU, no native checker, not PyTorch GPU summation order'}
if __name__=='__main__': print(json.dumps(run(),sort_keys=True))

