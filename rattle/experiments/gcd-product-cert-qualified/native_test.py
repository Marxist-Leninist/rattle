import ctypes as C,random,json,hashlib,itertools
from pathlib import Path
R=random.Random(62506);B=65536;H=C.c_uint16;U=C.c_uint64
lib=C.CDLL('./libproduct_cert.so');verify=lib.sg_verify_product
verify.argtypes=[C.POINTER(H),C.c_size_t,C.POINTER(H),C.c_size_t,C.POINTER(H),C.c_size_t];verify.restype=U
def native(a,b,z):return verify((H*len(a))(*a),len(a),(H*len(b))(*b),len(b),(H*len(z))(*z),len(z))==1
def digits(x,n):return [(x>>(16*i))&(B-1) for i in range(n)]
def val(x):
 r=0
 for v in reversed(x):r=r*B+v
 return r
counts={'true_products':0,'altered_digits':0,'truncated':0,'appended':0,'native_signed_coefficient_products':0,'altered_signed_coefficient_products':0};max_bits=0
for n,m in ((0,0),(0,7),(7,0),(1,1),(2,3),(16,17),(63,65),(257,129),(1024,31)):
 for mode in range(5):
  a=[65535 if mode==0 else R.randrange(B) for _ in range(n)]
  b=[65535 if mode==0 else R.randrange(B) for _ in range(m)]
  prod=val(a)*val(b);z=digits(prod,n+m);assert val(z)==prod and native(a,b,z);counts['true_products']+=1;max_bits=max(max_bits,prod.bit_length())
  if z:
   for i in sorted({0,len(z)//2,len(z)-1}):
    bad=z[:];bad[i]^=1;assert not native(a,b,bad);counts['altered_digits']+=1
   assert not native(a,b,z[:-1]);counts['truncated']+=1
  assert not native(a,b,z+[0]);counts['appended']+=1
prior=Path('prior_signed_pack.so')
assert hashlib.sha256(prior.read_bytes()).hexdigest()=='348c2dc6e6fe55c02a579d0cab0ffa55c6ac8ae8087458c640e7b0164c034d3e'
signed=C.CDLL(str(prior.resolve()));pack=signed.sg_pack_digits;pack.argtypes=[H]*4;pack.restype=U
eq=signed.sg_equal_signed;eq.argtypes=[C.POINTER(U),C.c_size_t];eq.restype=U
def verify_signed(p,q,v):
 s,t=max(v,0),max(-v,0);n=max(1,(max(p,q,s,t).bit_length()+15)//16)
 rows=[pack(*[(x>>(16*i))&65535 for x in (p,q,s,t)]) for i in range(n)]
 return eq((U*n)(*rows),n)==1
# Actual signed coefficient products in polynomial Cauchy assembly: each
# Python arbitrary-size individual magnitude multiplication is checked
# through full native product certificate, then prior signed equality.
for n,m in ((3,4),(5,6),(8,7)):
 a=[R.getrandbits(128)*(1 if R.randrange(2) else -1) for _ in range(n)]
 b=[R.getrandbits(128)*(1 if R.randrange(2) else -1) for _ in range(m)]
 for k in range(n+m-1):
  p=q=0
  for i,x in enumerate(a):
   if not 0<=k-i<m:continue
   y=b[k-i];aa=digits(abs(x),8);bb=digits(abs(y),8);zz=digits(abs(x*y),16)
   assert native(aa,bb,zz);counts['native_signed_coefficient_products']+=1
   zz[0]^=1;assert not native(aa,bb,zz);counts['altered_signed_coefficient_products']+=1
   if x*y>=0:p+=abs(x*y)
   else:q+=abs(x*y)
  true=sum(x*b[k-i] for i,x in enumerate(a) if 0<=k-i<m)
  assert verify_signed(p,q,true) and not verify_signed(p,q,true+1)
print(json.dumps(dict(counts=counts,max_product_bits=max_bits,native_sha256=hashlib.sha256(Path('libproduct_cert.so').read_bytes()).hexdigest(),scope='actual whole arbitrary-length magnitude product certificate; Python limb production, signed accumulation and full polynomial/GCD driver outside scope'),sort_keys=True))
