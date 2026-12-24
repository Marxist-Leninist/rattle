"""Independent exact oracle and root certificates. No native claim."""
import ctypes as C,ctypes.util,random,math,json,hashlib,sys,pathlib
sys.set_int_max_str_digits(200000)
p=pathlib.Path(__file__).resolve().parent
P=[2013265921,1811939329]; G=[31,13]; B=10000
MAX_L=33554432;MAX_N=67108864;MAX_C=MAX_L*(B-1)**2
assert MAX_C==3354772144914432 and MAX_C<P[0]*P[1]
CARRY=335510765568
assert (MAX_C+CARRY)//B<=CARRY and MAX_C+CARRY<2**64
def prime_cert(q):
 assert q>2 and q%2
 for d in range(3,math.isqrt(q)+1,2):
    assert q%d
def factors(x):
 f=[];k=2
 while k*k<=x:
    if x%k==0:
      m=0
      while x%k==0:x//=k;m+=1
      f.append((k,m))
    k+=1
 if x>1:f.append((x,1))
 return f
cert=[]
for q,g in zip(P,G):
 prime_cert(q);fs=factors(q-1);assert pow(g,q-1,q)==1
 assert all(pow(g,(q-1)//r,q)!=1 for r,m in fs)
 roots=[]
 for k in range(27):
    n=1<<k;assert (q-1)%n==0
    w=pow(g,(q-1)//n,q);wi=pow(w,q-2,q)
    assert pow(w,n,q)==1 and (n==1 or pow(w,n//2,q)!=1)
    assert w*wi%q==1
    inv=pow(n,q-2,q);assert n*inv%q==1
    roots.append(dict(n=n,root=w,inv_root=wi,inv_n=inv))
 cert.append(dict(prime=q,primitive_root=g,factors=fs,primality_trial_division=True,roots=roots))
assert (P[0]*(-9))%P[1]==1
def as_decimal(a):
 return (str(a[-1])+''.join(f'{x:04d}' for x in reversed(a[:-1]))).lstrip('0') or '0'
def as_limbs(s):
 out=[int(s[max(0,i-4):i]) for i in range(len(s),0,-4)]
 return out or [0]
def schoolbook(a,b):
 v=[0]*(len(a)+len(b))
 for i,x in enumerate(a):
    for j,y in enumerate(b):v[i+j]+=x*y
 for i in range(len(v)-1):
    c,v[i]=divmod(v[i],B);v[i+1]+=c
 assert v[-1]<B
 while len(v)>1 and v[-1]==0:v.pop()
 return v
class MPZ(C.Structure):
 _fields_=[('alloc',C.c_int),('size',C.c_int),('limbs',C.POINTER(C.c_ulong))]
lib=C.CDLL(ctypes.util.find_library('gmp') or 'libgmp.so.10')
def sym(name,args,rest=None):
 f=getattr(lib,'__gmpz_'+name);f.argtypes=args;f.restype=rest;return f
Z=C.POINTER(MPZ)
init=sym('init',[Z]);clear=sym('clear',[Z]);setstr=sym('set_str',[Z,C.c_char_p,C.c_int],C.c_int)
mul=sym('mul',[Z,Z,Z]);getstr=sym('get_str',[C.c_void_p,C.c_int,Z],C.c_void_p)
size=sym('sizeinbase',[Z,C.c_int],C.c_size_t)
def gmp_product(a,b):
 x,y,z=MPZ(),MPZ(),MPZ()
 for v in (x,y,z):init(C.byref(v))
 try:
    assert setstr(C.byref(x),a.encode(),10)==0 and setstr(C.byref(y),b.encode(),10)==0
    mul(C.byref(z),C.byref(x),C.byref(y));out=C.create_string_buffer(size(C.byref(z),10)+2)
    assert getstr(out,10,C.byref(z));return out.value.decode()
 finally:
    for v in (x,y,z):clear(C.byref(v))
rng=random.Random(20261224)
cases=[('zero',[0],[0]),('zero_long',[0]*17,[9999]*8),('one',[1],[1]),('max_one',[9999],[9999]),('leading_zero',[1,0,0],[0,9,0]),('uneven',[9999],[9999]*129),('all_max',[9999]*64,[9999]*65),('all_max_257',[9999]*257,[9999]*256)]
for k in range(1,9):
 n=1<<k
 for conv in (n-1,n,n+1):
    a=max(1,conv//2);b=conv-a+1
    cases.append((f'powerboundary_{conv}',[rng.randrange(B) for _ in range(a)],[rng.randrange(B) for _ in range(b)]))
for i in range(50):
 a=rng.randrange(1,129);b=rng.randrange(1,129)
 cases.append((f'random_{i}',[rng.randrange(B) for _ in range(a)],[rng.randrange(B) for _ in range(b)]))
for n,m in [(513,128),(1024,1023),(4096,1025),(8192,8192)]:
 cases.append((f'big_{n}_{m}',[rng.randrange(B) for _ in range(n)],[rng.randrange(B) for _ in range(m)]))
rows=[]
for name,a,b in cases:
 da,db=as_decimal(a),as_decimal(b);ref=str(int(da)*int(db));gref=gmp_product(da,db);assert gref==ref
 limbs=as_limbs(ref)
 if max(len(a),len(b))<=257:assert schoolbook(a,b)==limbs
 conv=len(a)+len(b)-1;n=1<<(conv-1).bit_length()
 rows.append(dict(name=name,a=a,b=b,expected=limbs,conv=conv,n=n,workspace=8*n+4*conv,decimal_sha256=hashlib.sha256(ref.encode()).hexdigest()))
# Direct DFT oracle, not FFT code
transforms=[]
for prime,q in enumerate(P):
 for n in (1,2,4,8,16,32,64):
    a=[rng.randrange(q) for _ in range(n)];w=pow(G[prime],(q-1)//n,q)
    out=[sum(x*pow(w,(i*j)%n,q) for j,x in enumerate(a))%q for i in range(n)]
    transforms.append(dict(prime=prime,n=n,input=a,forward=out))
v=dict(base=B,max_limb_length=MAX_L,max_n=MAX_N,max_coefficient=MAX_C,crt_modulus=P[0]*P[1],carry_limit=CARRY,root_certificates=cert,product_cases=rows,transform_cases=transforms)
(p/'oracle.json').write_text(json.dumps(v,separators=(',',':')))
print('EXACT_ORACLE',len(rows),len(transforms),'PYTHON_GMP_SCHOOLBOOK_ROOT_CERT_PASS',hashlib.sha256((p/'oracle.json').read_bytes()).hexdigest())
