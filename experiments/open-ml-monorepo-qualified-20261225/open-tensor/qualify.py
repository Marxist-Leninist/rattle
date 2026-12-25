"""Independent actual PyTorch CPU oracle, native Rattle .so required; no fallback."""
import ctypes as C,torch,random,json,pathlib
P=pathlib.Path(__file__).parent;A=C.c_void_p;U=C.c_uint64
lib=C.CDLL(str(P/'libbroadcast.so'))
for name,nptr in [('rattle_broadcast_forward',6),('rattle_broadcast_backward',8)]:
 f=getattr(lib,name);f.argtypes=[A]*nptr+[U]*4;f.restype=U
def ptr(x):
 assert x.device.type=='cpu' and x.dtype==torch.float32 and x.is_contiguous();return A(x.data_ptr())
def dims(shape):
 assert 0<len(shape)<=4
 return (U*4)(*([1]*(4-len(shape))+list(shape)))
def dp(x):return C.cast(x,A)
def rnd(shape,seed):
 g=torch.Generator().manual_seed(seed);return torch.randn(shape,generator=g)
def compare(a,b,atol=3e-5,rtol=3e-5):
 assert torch.allclose(a,b,atol=atol,rtol=rtol),(a-b).abs().max().item()
 return (a-b).abs().max().item(),a.numel(),torch.equal(a,b)
def run():
 torch.set_num_threads(1);r=random.Random(82025);cases=[([1],[1]),([2,1,4],[1,3,4]),([1,1,1,1],[32,32,32,32]),([32,32],[1,32]),([3],[2,4,3]),([32,1,2,1],[1,32,1,32])]
 for _ in range(96):
  shape=[r.randint(1,8) for k in range(r.randint(1,4))]
  a=[1 if r.getrandbits(1) else d for d in shape];b=[d if aa==1 else (1 if r.getrandbits(1) else d) for aa,d in zip(a,shape)]
  cases.append((a,b))
 stats={'cases':0,'words':0,'exact_tensors':0,'max_abs':0.0,'rejected':0}
 for n,(sa,sb) in enumerate(cases):
  so=torch.broadcast_shapes(sa,sb);pa,pb,po=dims(sa),dims(sb),dims(so)
  for op in [0,1]:
   a=rnd(sa,n*9+op).requires_grad_();b=rnd(sb,n*11+op).requires_grad_();y=torch.empty(so);da=torch.empty_like(a);db=torch.empty_like(b);dy=rnd(so,n*13+op)
   args=[dp(pa),dp(pb),dp(po),a.numel(),b.numel(),y.numel(),op]
   assert lib.rattle_broadcast_forward(ptr(a),ptr(b),ptr(y),*args)==1
   assert lib.rattle_broadcast_backward(ptr(a),ptr(b),ptr(dy),ptr(da),ptr(db),*args)==1
   ref=a+b if op==0 else a*b;ref.backward(dy)
   for x,z in [(y,ref),(da,a.grad),(db,b.grad)]:
    e,k,exact=compare(x,z.detach(),atol=0.003 if y.numel()>100000 else 3e-5,rtol=3e-5);stats['max_abs']=max(stats['max_abs'],e);stats['words']+=k;stats['exact_tensors']+=int(exact)
   stats['cases']+=1
 # Invalid shape or count must reject before modifying output; valid descriptors themselves always allocated.
 a=torch.ones(1);b=torch.ones(1);y=torch.full((1,),123.);z=dims([1]);bad=dims([2]);bad2=dims([33])
 for ia,ib,io,na,nb,no,op in [(bad,z,z,2,1,1,0),(z,z,bad,1,1,2,0),(bad2,z,bad2,33,1,33,0),(z,z,z,0,1,1,0),(z,z,z,1,1,1,2)]:
  assert lib.rattle_broadcast_forward(ptr(a),ptr(b),ptr(y),dp(ia),dp(ib),dp(io),na,nb,no,op)==0 and y.item()==123.;stats['rejected']+=1
 print(json.dumps(stats,indent=2))
if __name__=='__main__':run()
