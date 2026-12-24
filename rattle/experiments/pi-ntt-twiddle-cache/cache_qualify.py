import ctypes as C,pathlib,json,hashlib
P=pathlib.Path(__file__).resolve().parent
o=json.loads((P/'oracle.json').read_text())
L=C.CDLL(str(P/'libntt.so'));CC=C.CDLL(str(P/'libc_ntt.so'));U=C.c_uint64;Ptr=C.c_void_p
def bind(lib,name,types):
 f=getattr(lib,name);f.argtypes=types;f.restype=U;return f
args=[Ptr,U,Ptr,U,Ptr,U,Ptr,Ptr,U,Ptr,U,U]
old=bind(L,'rattle_ntt_mul',args);cached=bind(L,'rattle_ntt_mul_cached',args[:-1]+[Ptr,U,U]);c=bind(CC,'c_ntt_mul',args)
tr=bind(L,'rattle_ntt_transform_cached',[Ptr,U,U,U,Ptr,U])
class Buf:
 def __init__(self,n,data=None):
  self.n=n;self.a=(C.c_uint32*(n+2))();self.a[0]=0xa55aa55a; self.a[n+1]=0x5aa55aa5;self.ptr=C.addressof(self.a)+4
  for i in range(n):self.a[i+1]=data[i] if data is not None else 0x9abcdef0
 def vals(self):return list(self.a)[1:-1]
 def guard(self):assert self.a[0]==0xa55aa55a and self.a[-1]==0x5aa55aa5
for v in o['transform_cases']:
 n=v['n'];tcap=max(1,n//8);T=Buf(tcap);A=Buf(n,v['input'])
 assert tr(A.ptr,n,v['prime'],0,T.ptr,tcap)==n and A.vals()==v['forward']
 assert tr(A.ptr,n,v['prime'],1,T.ptr,tcap)==n and A.vals()==v['input'];A.guard();T.guard()
print('CACHED_DFT_PASS',len(o['transform_cases']),flush=True)
for v in o['product_cases']:
 a,b=v['a'],v['b'];la,lb=len(a),len(b);n=v['n'];conv=v['conv'];cap=la+lb;tcap=max(1,n//8)
 assert 8*n+4*conv+4*tcap+4*(la+lb+cap)<=64*2**20
 A,B,X,Y,R,T,O=Buf(la,a),Buf(lb,b),Buf(n),Buf(n),Buf(conv),Buf(tcap),Buf(cap)
 args=[A.ptr,la,B.ptr,lb,O.ptr,cap,X.ptr,Y.ptr,n,R.ptr,conv]
 for name,f,extra in [('rattle_recur',old,[8*n+4*conv]),('rattle_cached',cached,[T.ptr,tcap,8*n+4*conv+4*tcap]),('c_recur',c,[8*n+4*conv])]:
  used=f(*args,*extra)
  assert used==len(v['expected']) and O.vals()==v['expected']+[0]*(cap-used),(name,v['name'])
  assert A.vals()==a and B.vals()==b
  for q in (A,B,X,Y,R,T,O):q.guard()
print('ALL_86_PRODUCTS_THREE_NATIVE_PATHS_PASS',flush=True)
# Additional cached exact cap/budget/alias failures must leave even scratch unchanged.
a,b=[4,5000,2],[1,9];la,lb=len(a),len(b);n=4;conv=4;cap=5;tcap=1
A,B,X,Y,R,T,O=Buf(la,a),Buf(lb,b),Buf(n),Buf(n),Buf(conv),Buf(tcap),Buf(cap)
args=[A.ptr,la,B.ptr,lb,O.ptr,cap,X.ptr,Y.ptr,n,R.ptr,conv,T.ptr,tcap,8*n+4*conv+4*tcap]
before=[q.vals() for q in (A,B,X,Y,R,T,O)]
for index,val in [(11,X.ptr),(11,A.ptr),(11,O.ptr),(11,0),(11,T.ptr+1),(12,0),(12,2),(13,args[-1]-1),(8,8),(10,3)]:
 s=args.copy();s[index]=val;assert cached(*s)==0
 assert [q.vals() for q in (A,B,X,Y,R,T,O)]==before
print('CACHE_EXTRA_GUARDS_PASS',10)
