import ctypes as C,random,json,hashlib,sys
from pathlib import Path
from fractions import Fraction as Q
from functools import reduce
import math
B=65536;M=2**32;R=random.Random(62503)
lib=C.CDLL(str(Path('libcarry_vector.so').resolve()))
call=lib.sg_equal_sums;U=C.c_uint64;call.argtypes=[C.POINTER(U),C.c_size_t];call.restype=U
def pack(l,r):return l+M*r
def native(rows):
 v=(U*len(rows))(*rows);return call(v,len(rows))==1
def independent(rows):
 l=r=0
 for w in reversed(rows):l=l*B+w%M;r=r*B+w//M
 return l==r
def limbs(x,n):return [(x>>(16*i))&(B-1) for i in range(n)]
counts={'exact_vectors':0,'altered_vectors':0,'random_vectors':0,'negative_witnesses':0,'polynomial_coefficients':0,'altered_polynomial_coefficients':0}
max_bits=0
def signed_eq(a,b,c,d,alter=False):
 # a-b=c-d, all nonnegative integers. Pack exact cross sums per limb.
 global max_bits
 assert min(a,b,c,d)>=0
 n=max(1,(max(a,b,c,d).bit_length()+15)//16)
 aa,bb,cc,dd=(limbs(x,n) for x in (a,b,c,d))
 rows=[pack(x+w,y+z) for x,y,z,w in zip(aa,bb,cc,dd)]
 if alter:rows[R.randrange(n)]+=1
 max_bits=max(max_bits,(max(a+d,b+c)).bit_length())
 return native(rows)==independent(rows)==(a+d==b+c and not alter)
for n in (0,1,2,3,8,64,257,1024):
 for i in range(32):
  a=R.getrandbits(16*n);b=R.getrandbits(16*n);c=R.randrange(a+b+1);d=a+b-c
  assert signed_eq(a,c,d,b);counts['exact_vectors']+=1
  assert signed_eq(a,c,d,b,True);counts['altered_vectors']+=1
  rows=[R.getrandbits(64) for _ in range(n)];assert native(rows)==independent(rows);counts['random_vectors']+=1
# Exact false residues, final carry and maximal digit words.
for rows in ([65536],[1],[2**64-2],[pack(0,65536)],[pack(65535,0),pack(0,1)]):
 assert not native(rows) and not independent(rows);counts['negative_witnesses']+=1
assert native([]) and native([pack(65536,0),pack(0,1)]) and native([2**64-1])
def trim(a):
 a=list(a)
 while a and not a[-1]:a.pop()
 return tuple(a)
def plus(a,b):return trim((a[i] if i<len(a) else 0)+(b[i] if i<len(b) else 0) for i in range(max(len(a),len(b))))
def scale(a,k):return trim(x*k for x in a)
def shift(a,k):return (0,)*k+a if a else ()
def mul(a,b):
 if not a or not b:return ()
 c=[0]*(len(a)+len(b)-1)
 for i,x in enumerate(a):
  for j,y in enumerate(b):c[i+j]+=x*y
 return trim(c)
def sign(x):return max(x,0),max(-x,0)
def check_coeffs(x,y):
 n=max(len(x),len(y))
 for i in range(n):
  p,q=sign(x[i] if i<len(x) else 0);r,s=sign(y[i] if i<len(y) else 0)
  assert signed_eq(p,q,r,s);counts['polynomial_coefficients']+=1
  assert signed_eq(p,q,r,s,True);counts['altered_polynomial_coefficients']+=1
# Actual arbitrary precision pseudo-remainder and witness recurrence: no fixed
# coefficient cap; independent Python exact polynomial arithmetic supplies rows.
def cert(A,B):
 F,G=A,B;s,t=(1,),();u,v=(),(1,);steps=0
 while B:
  if len(A)<len(B):A,B,s,u,t,v=B,A,u,s,v,t
  if not B:break
  while len(A)>=len(B):
   d=len(A)-len(B);a,b=A[-1],B[-1]
   # Positive leading scalars by optional orientation, witnesses adjust.
   if a<0:A,s,t=scale(A,-1),scale(s,-1),scale(t,-1);a=-a
   if b<0:B,u,v=scale(B,-1),scale(u,-1),scale(v,-1);b=-b
   res=plus(scale(A,b),scale(shift(B,d),-a))
   rS=plus(scale(s,b),scale(shift(u,d),-a));rT=plus(scale(t,b),scale(shift(v,d),-a))
   check_coeffs(res,plus(mul(rS,F),mul(rT,G)))
   check_coeffs(plus(res,scale(shift(B,d),a)),scale(A,b))
   assert len(res)<len(A);A,s,t=res,rS,rT;steps+=1
  A,B,s,u,t,v=B,A,u,s,v,t
 return steps
steps=0
for i in range(8):
 def pn(d):return trim((R.getrandbits(48)*(1 if R.randrange(2) else -1)) for _ in range(d+1))
 steps+=cert(pn(3+i%3),pn(3+(i+1)%3))
print(json.dumps(dict(counts=counts,max_bits=max_bits,polynomial_cases=8,polynomial_steps=steps,native_sha256=hashlib.sha256(Path('libcarry_vector.so').read_bytes()).hexdigest(),scope='Rattle native actual loop via unproved core-linked C ABI; polynomial arithmetic/packing via Python; no whole GCD proof'),sort_keys=True))
