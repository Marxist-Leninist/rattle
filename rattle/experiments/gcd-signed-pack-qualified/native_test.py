import ctypes as C,itertools,random,json,hashlib
from pathlib import Path
R=random.Random(62504);B=65536
lib=C.CDLL(str(Path('libsigned_pack.so').resolve()))
U=C.c_uint64;H=C.c_uint16
pack=lib.sg_pack_digits;pack.argtypes=[H]*4;pack.restype=U
eq=lib.sg_equal_signed;eq.argtypes=[C.POINTER(U),C.c_size_t];eq.restype=U
def native(rows):return eq((U*len(rows))(*rows),len(rows))==1
def oracle(rows):
 z=[0]*4
 for w in reversed(rows):
  for j in range(4):z[j]=B*z[j]+((w>>(16*j))&(B-1))
 return z[0]+z[3]==z[1]+z[2]
counts={'exact_pack':0,'true_signed_vectors':0,'altered_signed_vectors':0,'random_packed_vectors':0,'negative_witnesses':0,'genuine_polynomial_coefficients':0,'altered_polynomial_coefficients':0}
for x in list(itertools.product((0,1,65535),repeat=4))+[tuple(R.randrange(B) for _ in range(4)) for _ in range(2048)]:
 y=pack(*x);assert y==sum(v<<(16*i) for i,v in enumerate(x));counts['exact_pack']+=1
def make_rows(a,b,c,d):
 n=max(1,(max(a,b,c,d).bit_length()+15)//16)
 rows=[]
 for i in range(n):
  x=tuple((v>>(16*i))&(B-1) for v in (a,b,c,d));q=pack(*x)
  assert q==sum(v<<(16*j) for j,v in enumerate(x));rows.append(q)
 return rows
max_bits=0
for n in (1,3,16,127,1024):
 for j in range(24):
  a=R.getrandbits(16*n);d=R.getrandbits(16*n);b=R.randrange(a+d+1);c=a+d-b
  rows=make_rows(a,b,c,d);assert native(rows)==oracle(rows)==True;counts['true_signed_vectors']+=1;max_bits=max(max_bits,(a+d).bit_length())
  # XOR one low-component bit changes exactly one represented magnitude.
  rows[R.randrange(len(rows))]^=1;assert native(rows)==oracle(rows)==False;counts['altered_signed_vectors']+=1
  rows=[R.getrandbits(64) for _ in range(n)];assert native(rows)==oracle(rows);counts['random_packed_vectors']+=1
for rows in ([pack(1,0,0,0)],[pack(65535,0,0,1)], [pack(0,1,0,0)],[pack(1,0,0,0),pack(0,0,1,0)]):
 assert native(rows)==oracle(rows)==False;counts['negative_witnesses']+=1
assert native([]) and native([pack(65535,65535,65535,65535)])
# Prior external pre-summed rows now replaced by actual native four-digit pack.
def trim(x):
 y=list(x)
 while y and not y[-1]:y.pop()
 return tuple(y)
def plus(a,b):return trim((a[i] if i<len(a) else 0)+(b[i] if i<len(b) else 0) for i in range(max(len(a),len(b))))
def scale(x,k):return trim(v*k for v in x)
def shift(x,k):return (0,)*k+x if x else ()
def mul(a,b):
 if not a or not b:return ()
 c=[0]*(len(a)+len(b)-1)
 for i,x in enumerate(a):
  for j,y in enumerate(b):c[i+j]+=x*y
 return trim(c)
def compare(x,y):
 for i in range(max(len(x),len(y))):
  a=x[i] if i<len(x) else 0;b=y[i] if i<len(y) else 0
  rows=make_rows(max(a,0),max(-a,0),max(b,0),max(-b,0))
  assert native(rows)==oracle(rows)==True;counts['genuine_polynomial_coefficients']+=1
  rows[R.randrange(len(rows))]^=1;assert native(rows)==oracle(rows)==False;counts['altered_polynomial_coefficients']+=1
def driver(F,G):
 A,B=F,G;s,t=(1,),();u,v=(),(1,);steps=0
 while B:
  if len(A)<len(B):A,B,s,u,t,v=B,A,u,s,v,t
  if not B:break
  while len(A)>=len(B):
   d=len(A)-len(B);a,b=A[-1],B[-1]
   res=plus(scale(A,b),scale(shift(B,d),-a));rS=plus(scale(s,b),scale(shift(u,d),-a));rT=plus(scale(t,b),scale(shift(v,d),-a))
   compare(res,plus(mul(rS,F),mul(rT,G)));compare(plus(res,scale(shift(B,d),a)),scale(A,b))
   assert len(res)<len(A);A,s,t=res,rS,rT;steps+=1
  A,B,s,u,t,v=B,A,u,s,v,t
 return steps
steps=0
for i in range(6):
 def poly(d):return trim(R.getrandbits(56)*(1 if R.randrange(2) else -1) for _ in range(d+1))
 steps+=driver(poly(3+i%3),poly(3+(i+1)%3))
print(json.dumps(dict(counts=counts,max_bits=max_bits,polynomial_cases=6,polynomial_steps=steps,native_sha256=hashlib.sha256(Path('libsigned_pack.so').read_bytes()).hexdigest(),scope='actual four-limb native packing and signed witness cross-sum, polynomial convolution/driver still Python')))
