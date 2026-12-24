import ctypes as C,pathlib,time,statistics,json,random,torch,hashlib
torch.set_num_threads(1);torch.set_num_interop_threads(1)
P=pathlib.Path(__file__).resolve().parent
lib=C.CDLL(str(P/'librattle_pair.so'));f=lib.rattle_bink_sign4;f.argtypes=[C.c_void_p,C.c_uint64,C.c_void_p,C.c_uint64,C.c_uint64];f.restype=C.c_uint64
def old(Q,k,dtype):
 # Independent equivalent of packed k=4 CPU fallback: unpack nibbles then select signs and convert.
 sh=torch.arange(0,8,k,dtype=torch.int32,device=Q.device)
 q=((Q.to(torch.int32)[:,None]>>sh)&((1<<k)-1)).reshape(-1)
 return torch.where(q>=(1<<(k-1)),1.0,-1.0).to(dtype)
def new(Q,kind,dtype):
 assert Q.dtype==torch.uint8 and Q.ndim==1 and Q.is_contiguous() and not Q.is_cuda
 out=torch.empty(Q.numel()*2,dtype=dtype);n=Q.numel()
 assert f(Q.data_ptr(),n,out.data_ptr(),out.numel()*out.element_size(),kind)==n
 return out
formats=[(0,torch.float32),(1,torch.bfloat16),(2,torch.float16)]
x=torch.arange(256,dtype=torch.int32).to(torch.uint8)
for kind,dt in formats:
 a=old(x,4,dt);b=new(x,kind,dt)
 assert torch.equal(a,b) and torch.equal(a.view(torch.uint8),b.view(torch.uint8))
print('EXHAUSTIVE_256_ALL_FORMATS',flush=True)
# Invalid destinations: length, kind, alignment, overlap, zero. No write.
o=torch.full((4096,),0xA5,dtype=torch.uint8);before=o.clone()
assert f(x.data_ptr(),256,o.data_ptr(),2047,0)==0
assert f(x.data_ptr(),256,o.data_ptr()+1,2048,0)==0
assert f(x.data_ptr(),256,o.data_ptr(),2048,3)==0
assert f(x.data_ptr(),0,o.data_ptr(),0,0)==0
assert f(o.data_ptr(),32,o.data_ptr(),256,0)==0
assert torch.equal(o,before)
print('REJECT_5_NO_WRITES',flush=True)
rows=[];gen=torch.Generator().manual_seed(9064)
for n in [4096,1048576,4194304]:
 q=torch.randint(0,256,(n,),dtype=torch.uint8,generator=gen)
 for kind,dt in formats:
  a=old(q,4,dt);b=new(q,kind,dt);assert torch.equal(a.view(torch.uint8),b.view(torch.uint8));del a,b
  old_s=[];new_s=[]
  for i in range(9):
   for label in (['old','new'] if i%2==0 else ['new','old']):
    t=time.perf_counter();y=old(q,4,dt) if label=='old' else new(q,kind,dt);elapsed=time.perf_counter()-t;del y
    (old_s if label=='old' else new_s).append(elapsed)
  a=statistics.median(old_s);b=statistics.median(new_s);row=dict(packed_bytes=n,output_values=2*n,dtype=str(dt),old_seconds=a,new_seconds=b,speedup=a/b,old_packed_MiB_s=n/a/2**20,new_packed_MiB_s=n/b/2**20,fixture_sha=hashlib.sha256(q.numpy().tobytes()).hexdigest())
  rows.append(row);print(json.dumps(row),flush=True)
(P/'bench.json').write_text(json.dumps(rows,indent=2))
print('TORCH_CPU_PARITY_AND_THROUGHPUT_PASS',flush=True)
