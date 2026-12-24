import ctypes as C,pathlib,time,statistics,json,torch
# Release execution guard added after qualification: measured Rattle optimized artifact requires AVX2.
if not any("avx2" in line.split() for line in open("/proc/cpuinfo") if line.startswith("flags")):
    raise SystemExit("UNSUPPORTED_ISA")
torch.set_num_threads(1);torch.set_num_interop_threads(1)
P=pathlib.Path(__file__).resolve().parent
specs={'lut':('prior_lut.so','rattle_bink_sign4'),'direct':('librattle_pair.so','rattle_bink_sign4_direct'),'arith':('librattle_pair.so','rattle_bink_sign4_arith'),'c_native':('libopt_native.so','optimized_c'),'c_ivy':('libopt_ivy.so','optimized_c')}
libs={k:C.CDLL(str(P/lib)) for k,(lib,_) in specs.items()};fns={}
for k,(_,name) in specs.items():
 f=getattr(libs[k],name);f.argtypes=[C.c_void_p,C.c_uint64,C.c_void_p,C.c_uint64,C.c_uint64];f.restype=C.c_uint64;fns[k]=f
libc=C.CDLL(None);memset=libc.memset;memset.argtypes=[C.c_void_p,C.c_int,C.c_size_t];memset.restype=C.c_void_p
g=torch.Generator().manual_seed(9064)
for n in (4096,1048576,4194304):
 q=torch.randint(0,256,(n,),dtype=torch.uint8,generator=g)
 for kind,dt in enumerate([torch.float32,torch.bfloat16,torch.float16]):
  out=torch.empty(n*2,dtype=dt);out.fill_(0);ref=torch.where(((q.to(torch.int32)[:,None]>>torch.tensor([0,4]))&15).reshape(-1)>=8,1.0,-1.0).to(dt).view(torch.uint8)
  outn=out.numel()*out.element_size();qptr=q.data_ptr();optr=out.data_ptr()
  for name,f in fns.items():
   assert f(qptr,n,optr,outn,kind)==n
   assert torch.equal(out.view(torch.uint8),ref)
  del ref
  arms=list(fns)+['memset'];times={x:[] for x in arms};rep=100 if n==4096 else 3
  for j in range(9):
   for name in arms[j%len(arms):]+arms[:j%len(arms)]:
    if name=='memset':
     t=time.perf_counter()
     for _ in range(rep):memset(optr,1,outn)
    else:
     f=fns[name];t=time.perf_counter()
     for _ in range(rep):assert f(qptr,n,optr,outn,kind)==n
    times[name].append((time.perf_counter()-t)/rep)
  row=dict(n=n,dtype=str(dt),logical_input_bytes=n,logical_output_bytes=outn,seconds={k:statistics.median(v) for k,v in times.items()})
  print(json.dumps(row),flush=True)
