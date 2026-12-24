"""Native C ABI tests, independent frozen oracle. Requires actual Rattle DSO."""
import ctypes as C,pathlib,json,hashlib,sys,time,random
P=pathlib.Path(__file__).resolve().parent
o=json.loads((P/'oracle.json').read_text())
lib=C.CDLL(str(P/'libntt.so')); U=C.c_uint64; Ptr=C.c_void_p
def bind(name,args):
 f=getattr(lib,name);f.argtypes=args;f.restype=U;return f
mul=bind('rattle_ntt_mul',[Ptr,U,Ptr,U,Ptr,U,Ptr,Ptr,U,Ptr,U,U])
transform=bind('rattle_ntt_transform',[Ptr,U,U,U])
pointwise=bind('rattle_ntt_pointwise',[Ptr,Ptr,U,U])
merge=bind('rattle_ntt_merge',[Ptr,Ptr,Ptr,Ptr,U,U,U])
class Buf:
 def __init__(self,n,data=None):
  self.n=n;self.arr=(C.c_uint32*(n+2))();self.arr[0]=0xa55aa55a;self.arr[n+1]=0x5aa55aa5
  self.ptr=C.addressof(self.arr)+4
  if data is None:
    for i in range(n):self.arr[i+1]=0x9abcdef0
  else:
    assert len(data)==n
    for i,v in enumerate(data):self.arr[i+1]=v
 def values(self):return list(self.arr)[1:-1]
 def guard(self):assert self.arr[0]==0xa55aa55a and self.arr[self.n+1]==0x5aa55aa5
 def assign(self,data):
  assert len(data)==self.n
  for i,v in enumerate(data):self.arr[i+1]=v
def run_case(v):
 a,b=v['a'],v['b'];la,lb=len(a),len(b);n=v['n'];conv=v['conv'];cap=la+lb
 assert 1<=la<=33554432 and 1<=lb<=33554432 and conv==la+lb-1 and n==1<<(conv-1).bit_length() and n<=67108864
 assert v['workspace']==8*n+4*conv and v['workspace']+4*(la+lb+cap)<=64*2**20
 A,B=Buf(la,a),Buf(lb,b);X,Y,R,O=Buf(n),Buf(n),Buf(conv),Buf(cap)
 used=mul(A.ptr,la,B.ptr,lb,O.ptr,cap,X.ptr,Y.ptr,n,R.ptr,conv,v['workspace'])
 assert used==len(v['expected']) and O.values()==v['expected']+[0]*(cap-used),v['name']
 assert A.values()==a and B.values()==b
 for z in (A,B,X,Y,R,O):z.guard()
 return A,B,X,Y,R,O
for v in o['transform_cases']:
 a=Buf(v['n'],v['input'])
 assert transform(a.ptr,v['n'],v['prime'],0)==v['n']
 assert a.values()==v['forward']
 assert transform(a.ptr,v['n'],v['prime'],1)==v['n']
 assert a.values()==v['input'];a.guard()
print('DIRECT_DFT_AND_INVERSE_PASS',len(o['transform_cases']),flush=True)
# Runtime rejected preflight conditions: output and all scratch unchanged.
a,b=[3,5,9999],[7,9];la,lb=len(a),len(b);conv=4;n=4;cap=5;budget=8*n+4*conv
A,B=Buf(la,a),Buf(lb,b);X,Y,R,O=Buf(n),Buf(n),Buf(conv),Buf(cap)
args=[A.ptr,la,B.ptr,lb,O.ptr,cap,X.ptr,Y.ptr,n,R.ptr,conv,budget]
invalid=[]
for i,val in [(0,0),(1,0),(1,33554433),(3,0),(4,0),(4,O.ptr+1),(5,cap-1),(6,Y.ptr),(7,A.ptr),(8,2),(8,8),(9,X.ptr),(10,conv-1),(11,budget-1),(6,X.ptr+1)]:
 v=args.copy();v[i]=val;invalid.append(v)
before=[z.values() for z in (A,B,X,Y,R,O)]
for v in invalid:
 assert mul(*v)==0,v
 assert [z.values() for z in (A,B,X,Y,R,O)]==before
for z in (A,B,X,Y,R,O):z.guard()
A.arr[1]=10000;assert mul(*args)==0;assert O.values()==before[-1]
assert X.values()==before[2] and Y.values()==before[3] and R.values()==before[4]
# Transform invalid flags, non-power-of-two and residue overflow must preserve buffer.
T=Buf(4,[0,1,2,3]);t0=T.values()
for n,p,inv in ((3,0,0),(4,2,0),(4,0,2),(0,0,0)):
 assert transform(T.ptr,n,p,inv)==0 and T.values()==t0
T.arr[1]=2013265921;assert transform(T.ptr,4,0,0)==0 and T.arr[1]==2013265921
# CRT valid residues but reconstructed coefficient > admitted bound -> no output publication.
r0=Buf(1,[2013265920]);r1=Buf(1,[1811939328]);work=Buf(1);out=Buf(2);old=out.values()
assert merge(r0.ptr,r1.ptr,work.ptr,out.ptr,1,1,2)==0 and out.values()==old
for z in (r0,r1,work,out,T):z.guard()
print('INVALID_PREFLIGHT_AND_CRT_FAIL_CLOSED_PASS',len(invalid)+7,flush=True)
# All frozen products including uneven and full boundary lengths, independent Python/GMP exact.
start=time.perf_counter();h=hashlib.sha256()
for v in o['product_cases']:
 A,B,X,Y,R,O=run_case(v)
 h.update(bytes(O.arr))
 print('PRODUCT_PASS',v['name'],len(v['a']),len(v['b']),v['n'],v['workspace'],flush=True)
print('ALL_NATIVE_INTEGER_PRODUCTS_PASS',len(o['product_cases']),'output_fixture_sha256',h.hexdigest(),'elapsed_sec',time.perf_counter()-start,flush=True)
# Same-input readonly alias square (explicitly supported), independent Python integer result.
a=[9999,0,3,7];n=8;conv=7;cap=8
A=Buf(len(a),a);X,Y,R,O=Buf(n),Buf(n),Buf(conv),Buf(cap)
v=0
for x in reversed(a):v=v*10000+x
used=mul(A.ptr,len(a),A.ptr,len(a),O.ptr,cap,X.ptr,Y.ptr,n,R.ptr,conv,8*n+4*conv)
z=0
for x in reversed(O.values()[:used]):z=z*10000+x
assert used and z==v*v and A.values()==a
print('ALIAS_SQUARE_PASS')
