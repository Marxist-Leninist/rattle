import ctypes as C,random,json,hashlib
from pathlib import Path
R=random.Random(62505);U=C.c_uint64;H=C.c_uint16;B=2**32
lib=C.CDLL(str(Path('libpoly_conv.so').resolve()))
# Compose exact prior qualified signed-pack native library without changing it.
prior_path=Path('prior_signed_pack.so')
assert hashlib.sha256(prior_path.read_bytes()).hexdigest()=='348c2dc6e6fe55c02a579d0cab0ffa55c6ac8ae8087458c640e7b0164c034d3e'
prior=C.CDLL(str(prior_path.resolve()))
pack=prior.sg_pack_digits;pack.argtypes=[H]*4;pack.restype=U
eq=prior.sg_equal_signed;eq.argtypes=[C.POINTER(U),C.c_size_t];eq.restype=U
def verify_signed(p,q,v):
 s,t=max(v,0),max(-v,0)
 n=max(1,(max(p,q,s,t).bit_length()+15)//16)
 rows=[pack(*[(x>>(16*i))&65535 for x in (p,q,s,t)]) for i in range(n)]
 return eq((U*n)(*rows),n)==1

sh=lib.sg_shifted_at;sh.argtypes=[C.POINTER(H),C.c_size_t,C.c_size_t,C.c_size_t];sh.restype=H
co=lib.sg_convolution_at;co.argtypes=[C.POINTER(H),C.c_size_t,C.POINTER(H),C.c_size_t,C.c_size_t,C.POINTER(U),C.c_size_t];co.restype=U
def shift(p,s,k):return sh((H*len(p))(*p),len(p),s,k)
def conv(a,b,k):
 out=(U*2)(0,0)
 assert co((H*len(a))(*a),len(a),(H*len(b))(*b),len(b),k,out,2)==1
 assert out[0]<B
 return out[0]+B*out[1]
def independent(a,b):
 if not a or not b:return []
 c=[0]*(len(a)+len(b)-1)
 for i,x in enumerate(a):
  for j,y in enumerate(b):c[i+j]+=x*y
 return c
counts={'shift_exact':0,'convolution_exact':0,'signed_coefficients':0,'altered_signed_coefficients':0,'large_index_zero':0,'bad_abi_no_write':0};max_high=0
for n,m in ((0,0),(0,7),(7,0),(1,1),(2,3),(7,9),(32,31),(128,127),(1024,17)):
 for mode in ('max','rand'):
  a=[65535 if mode=='max' else R.randrange(65536) for _ in range(n)]
  b=[65535 if mode=='max' else R.randrange(65536) for _ in range(m)]
  c=independent(a,b)
  for k in range(n+m+3):
   z=conv(a,b,k);assert z==(c[k] if k<len(c) else 0);counts['convolution_exact']+=1;max_high=max(max_high,z//B)
  for s in (0,1,3,2**32,2**64-1):
   for k in (0,1,3,2**32,2**64-1):
    assert shift(a,s,k)==(a[k-s] if s<=k<s+len(a) else 0);counts['shift_exact']+=1
  assert conv(a,b,2**64-1)==0;counts['large_index_zero']+=1
# Signed products assembled from four actual unsigned Cauchy coefficients.
# Each coefficient magnitude is one u16 digit. Arbitrary length in polynomial
# dimension; multi-limb coefficient multiplication remains separate.
for n,m in ((3,7),(17,13),(129,127)):
 for i in range(4):
  a=[R.randrange(-65535,65536) for _ in range(n)];b=[R.randrange(-65535,65536) for _ in range(m)]
  ap=[max(x,0) for x in a];an=[max(-x,0) for x in a];bp=[max(x,0) for x in b];bn=[max(-x,0) for x in b];ref=independent(a,b)
  for k,true in enumerate(ref):
   p=conv(ap,bp,k)+conv(an,bn,k);q=conv(ap,bn,k)+conv(an,bp,k)
   assert p-q==true and verify_signed(p,q,true);counts['signed_coefficients']+=1
   assert p-q!=true+1 and not verify_signed(p,q,true+1);counts['altered_signed_coefficients']+=1
out=(U*2)(1234,5678);assert co((H*1)(1),1,(H*1)(1),1,0,out,1)==0 and list(out)==[1234,5678];counts['bad_abi_no_write']+=1
print(json.dumps(dict(counts=counts,max_high=max_high,native_sha256=hashlib.sha256(Path('libpoly_conv.so').read_bytes()).hexdigest(),scope='actual native arbitrary-length u16 shift and two-word exact Cauchy coefficient; four-convolution signed assembly in Python + prior native signed verifier; full arbitrary-size coefficient/GCD driver outside scope'),sort_keys=True))
