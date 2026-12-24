import ctypes as C,pathlib,time,statistics,json,torch,hashlib
# Release execution guard added after qualification: measured Rattle optimized artifact requires AVX2.
if not any("avx2" in line.split() for line in open("/proc/cpuinfo") if line.startswith("flags")):
    raise SystemExit("UNSUPPORTED_ISA")
torch.set_num_threads(1);torch.set_num_interop_threads(1)
P=pathlib.Path(__file__).resolve().parent
specs={'lut':('prior_lut.so','rattle_bink_sign4'),'direct':('librattle_pair.so','rattle_bink_sign4_direct'),'arith':('librattle_pair.so','rattle_bink_sign4_arith'),'c_native':('libopt_native.so','optimized_c'),'c_ivy':('libopt_ivy.so','optimized_c')}
libs={k:C.CDLL(str(P/lib)) for k,(lib,_) in specs.items()}
funcs={}
for k,(_,name) in specs.items():
 f=getattr(libs[k],name);f.argtypes=[C.c_void_p,C.c_uint64,C.c_void_p,C.c_uint64,C.c_uint64];f.restype=C.c_uint64;funcs[k]=f
def old(q,dt):
 sh=torch.tensor([0,4],dtype=torch.int32)
 z=((q.to(torch.int32)[:,None]>>sh)&15).reshape(-1)
 return torch.where(z>=8,1.,-1.).to(dt)
def run(name,q,kind,dt):
 if name=='torch':return old(q,dt)
 out=torch.empty(q.numel()*2,dtype=dt)
 assert funcs[name](q.data_ptr(),q.numel(),out.data_ptr(),out.numel()*out.element_size(),kind)==q.numel()
 return out
formats=[torch.float32,torch.bfloat16,torch.float16];q=torch.arange(256,dtype=torch.int32).to(torch.uint8)
for kind,dt in enumerate(formats):
 a=old(q,dt).view(torch.uint8)
 for name in funcs:assert torch.equal(a,run(name,q,kind,dt).view(torch.uint8))
for name in funcs:
 f=funcs[name];o=torch.full((4096,),0xa5,dtype=torch.uint8);before=o.clone()
 for args in [(q.data_ptr(),256,o.data_ptr(),2047,0),(q.data_ptr(),256,o.data_ptr()+1,2048,0),(q.data_ptr(),256,o.data_ptr(),2048,3),(q.data_ptr(),0,o.data_ptr(),0,0),(o.data_ptr(),32,o.data_ptr(),256,0)]:
  assert f(*args)==0
 assert torch.equal(o,before)
print('ALL_256_DTYPE_MALFORMED_PASS',flush=True)
g=torch.Generator().manual_seed(9064);names=['torch',*funcs]
rows=[]
for n in (16,256,4096,1048576,4194304):
 q=torch.randint(0,256,(n,),dtype=torch.uint8,generator=g)
 for kind,dt in enumerate(formats):
  a=old(q,dt).view(torch.uint8)
  for name in funcs:assert torch.equal(a,run(name,q,kind,dt).view(torch.uint8))
  del a
  ts={k:[] for k in names};repeat=100 if n<=4096 else 1
  for i in range(9):
   for name in names[i%len(names):]+names[:i%len(names)]:
    t=time.perf_counter()
    for _ in range(repeat):out=run(name,q,kind,dt);del out
    ts[name].append((time.perf_counter()-t)/repeat)
  row=dict(n=n,dtype=str(dt),seconds={k:statistics.median(v) for k,v in ts.items()})
  rows.append(row);print(json.dumps(row),flush=True)
(P/'bench.json').write_text(json.dumps(rows,indent=2))
