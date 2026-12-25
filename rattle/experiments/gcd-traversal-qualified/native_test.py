import ctypes as C,json,random
from pathlib import Path
lib=C.CDLL(str(Path('libtraversal.so').resolve()))
v=lib.sg_verify_i;v.argtypes=[C.c_size_t]*3+[C.POINTER(C.c_size_t),C.c_size_t];v.restype=C.c_uint64
memb=lib.sg_member;memb.argtypes=[C.c_size_t]*4;memb.restype=C.c_uint64
def check(m,n,k,idx):
 return v(m,n,k,(C.c_size_t*len(idx))(*idx),len(idx))
rng=random.Random(25120905)
correct=wrong=membership=0
for m in range(17):
 for n in range(17):
  for k in range(m+n+3):
   exact=[i for i in range(m) if 0<=k-i<n]
   assert check(m,n,k,exact)==1; correct+=1
   for i in range(m+2):
    assert memb(m,n,k,i)==(i in exact); membership+=1
   if exact:
    assert check(m,n,k,exact[:-1])==0;wrong+=1
    assert check(m,n,k,[*exact[:-1],exact[-1]+1])==0;wrong+=1
    if len(exact)>1:
     assert check(m,n,k,[exact[0],*exact[:-1]])==0;wrong+=1
   else:
    assert check(m,n,k,[0])==0;wrong+=1
# Extreme representable scalar bounds, not allocating huge slices.
M=2**(8*C.sizeof(C.c_size_t))-1
for m in (0,1,2,M-1,M):
 for n in (0,1,2,M-1,M):
  for k in (0,1,2,M-1,M):
   for i in (0,1,2,M-1,M):
    assert memb(m,n,k,i)==(0<=i<m and 0<=k-i<n);membership+=1
# Compose native traversal with prior native MAC under independent factors/state selection.
mac=C.CDLL(str(Path('prior_mac.so').resolve())).sg_verify_mac
mac.argtypes=[C.POINTER(C.c_uint16),C.c_size_t]*5+[C.c_uint64]*4
mac.restype=C.c_uint64
def digits(x,n=None):
 x=abs(x); d=[]
 while x:d.append(x&65535);x>>=16
 if n is not None:d.extend([0]*(n-len(d)))
 return d
def step(a,b,p,o,z):
 d=[digits(a),digits(b)]
 d += [digits(p,len(d[0])+len(d[1])),digits(o)]
 d += [digits(z,max(len(d[2]),len(d[3]),len(digits(z))))]
 args=[]
 for x in d: args.extend([(C.c_uint16*len(x))(*x),len(x)])
 return mac(*args,int(a<0),int(b<0),int(o<0),int(z<0))
coeffs=macsteps=altered=0
for sizea,sizeb in [(1,1),(4,7),(9,11),(17,13)]:
 A=[rng.randint(-2**192,2**192) for _ in range(sizea)]
 B=[rng.randint(-2**256,2**256) for _ in range(sizeb)]
 for k in range(sizea+sizeb-1):
  idx=[i for i in range(sizea) if 0<=k-i<sizeb]
  assert check(sizea,sizeb,k,idx)
  old=0
  for i in idx:
   x,y=A[i],B[k-i];p=x*y;z=old+p
   assert step(x,y,p,old,z)==1;macsteps+=1
   assert step(x,y,p,old,z+1)==0;altered+=1
   old=z
  assert old==sum(a*b for i,a in enumerate(A) for j,b in enumerate(B) if i+j==k);coeffs+=1
print(json.dumps(dict(traversals=correct,wrong_traversals=wrong,membership=membership,polynomial_coefficients=coeffs,macsteps=macsteps,altered_steps=altered),sort_keys=True))
