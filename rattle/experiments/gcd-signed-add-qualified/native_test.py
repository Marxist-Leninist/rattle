import ctypes as C,random,json,hashlib
from pathlib import Path
R=random.Random(62507);H=C.c_uint16;U=C.c_uint64;B=65536
lib=C.CDLL('./libsigned_add.so');add=lib.sg_verify_add;sub=lib.sg_verify_sub
for f in (add,sub):
 f.argtypes=[C.POINTER(H),C.c_size_t,C.POINTER(H),C.c_size_t,C.POINTER(H),C.c_size_t,U,U,U];f.restype=U
def digits(v,n):return [(abs(v)>>(16*i))&(B-1) for i in range(n)]
def width(v):return (abs(v).bit_length()+15)//16
def call(f,a,b,c,na,nb,nc):return f((H*len(a))(*a),len(a),(H*len(b))(*b),len(b),(H*len(c))(*c),len(c),na,nb,nc)==1
def cert(f,a,b,c,alter=False,pad=0):
 m=width(a);n=width(b);k=max(m,n,width(c))+pad
 aa,bb,cc=digits(a,m),digits(b,n),digits(c,k)
 if alter:
  if not cc:cc=[1]
  else:cc[R.randrange(len(cc))]^=1
 return call(f,aa,bb,cc,int(a<0),int(b<0),int(c<0))
counts={'add_true':0,'sub_true':0,'altered':0,'negative_shape':0,'invalid_flags':0,'polynomial_accum_add':0,'polynomial_accum_altered':0,'prior_product_checks':0}
max_bits=0
for n in (0,1,2,8,64,257,1024):
 for i in range(24):
  a=R.getrandbits(16*n)*(1 if R.randrange(2) else -1);b=R.getrandbits(16*n)*(1 if R.randrange(2) else -1)
  for f,c,key in ((add,a+b,'add_true'),(sub,a-b,'sub_true')):
   assert cert(f,a,b,c,pad=i%3);counts[key]+=1;max_bits=max(max_bits,abs(c).bit_length())
   assert not cert(f,a,b,c,True,pad=i%3);counts['altered']+=1
# All independent sign corners including cancellation and negative zero.
for a in (-65536,-1,0,1,65536):
 for b in (-65536,-1,0,1,65536):
  assert cert(add,a,b,a+b) and cert(sub,a,b,a-b);counts['add_true']+=1;counts['sub_true']+=1
assert call(add,[0],[0],[0],1,1,1)
for f in (add,sub):
 assert not call(f,[1,1],[0],[],0,0,0);counts['negative_shape']+=1
 for flags in ((2,0,0),(0,2,0),(0,0,2)):
  assert not call(f,[0],[0],[0],*flags);counts['invalid_flags']+=1
# Actual polynomial coefficient accumulation: check every magnitude product
# with prior native whole-product certificate, then new signed addition.
p=Path('prior_product.so');assert hashlib.sha256(p.read_bytes()).hexdigest()=='63706f6e77a10e333c760bf0411b3bb36c4d6060e8195b0e9ef5b6e61fd7d684'
pl=C.CDLL(str(p.resolve()));pr=pl.sg_verify_product
pr.argtypes=[C.POINTER(H),C.c_size_t,C.POINTER(H),C.c_size_t,C.POINTER(H),C.c_size_t];pr.restype=U
for n,m in ((3,4),(6,7),(9,8)):
 a=[R.getrandbits(128)*(1 if R.randrange(2) else -1) for _ in range(n)]
 b=[R.getrandbits(128)*(1 if R.randrange(2) else -1) for _ in range(m)]
 for k in range(n+m-1):
  acc=0
  for i,x in enumerate(a):
   if not 0<=k-i<m:continue
   y=b[k-i];v=x*y;aa=digits(x,8);bb=digits(y,8);cc=digits(v,16)
   assert pr((H*8)(*aa),8,(H*8)(*bb),8,(H*16)(*cc),16)==1;counts['prior_product_checks']+=1
   new=acc+v
   assert cert(add,acc,v,new);counts['polynomial_accum_add']+=1
   assert not cert(add,acc,v,new,True);counts['polynomial_accum_altered']+=1
   acc=new
  assert acc==sum(x*b[k-i] for i,x in enumerate(a) if 0<=k-i<m)
# Concrete control witnesses: 5-2=3; subtraction sign mutant yields7;
# early mismatch and short result must reject even for cancellation.
assert cert(sub,5,2,3) and not cert(sub,5,2,7)
assert not cert(add,1,1,3)
assert not call(add,[1,1],[1,1],[],0,1,0)
print(json.dumps(dict(counts=counts,max_bits=max_bits,native_sha256=hashlib.sha256(Path('libsigned_add.so').read_bytes()).hexdigest(),scope='actual direct signed add/sub certificate and native product+accumulate composition; Python limb extraction, output production and full GCD driver outside proof'),sort_keys=True))
