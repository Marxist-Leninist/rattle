import ctypes as C, pathlib, sys, resource, hashlib, json, torch
# Release execution guard added after qualification: measured Rattle optimized artifact requires AVX2.
if not any("avx2" in line.split() for line in open("/proc/cpuinfo") if line.startswith("flags")):
    raise SystemExit("UNSUPPORTED_ISA")
torch.set_num_threads(1);torch.set_num_interop_threads(1)
p=pathlib.Path(__file__).resolve().parent
libs=[C.CDLL(str(p/x)) for x in ('prior_lut.so','librattle_pair.so','libopt_native.so','libopt_ivy.so')]
mode,kind=sys.argv[1],int(sys.argv[2])
f={'direct':libs[1].rattle_bink_sign4_direct,'arith':libs[1].rattle_bink_sign4_arith,'c_native':libs[2].optimized_c,'c_ivy':libs[3].optimized_c,'lut':libs[0].rattle_bink_sign4,'old':libs[0].rattle_bink_sign4}[mode]
f.argtypes=[C.c_void_p,C.c_uint64,C.c_void_p,C.c_uint64,C.c_uint64];f.restype=C.c_uint64
mode,kind=sys.argv[1],int(sys.argv[2])
dt=[torch.float32,torch.bfloat16,torch.float16][kind]
q=torch.randint(0,256,(4194304,),dtype=torch.uint8,generator=torch.Generator().manual_seed(9064))
def smaps():
    with open('/proc/self/smaps_rollup') as h:return {a.split(':')[0]:int(a.split()[1]) for a in h if a.startswith(('Rss:','Pss:','Private_Clean:','Private_Dirty:'))}
before=smaps();peak0=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
if mode=='old':
    sh=torch.arange(0,8,4,dtype=torch.int32)
    def old():
        z=((q.to(torch.int32)[:,None]>>sh)&15).reshape(-1)
        return torch.where(z>=8,1.0,-1.0).to(dt)
    out=old()
else:
    out=torch.empty(q.numel()*2,dtype=dt)
    assert f(q.data_ptr(),q.numel(),out.data_ptr(),out.numel()*out.element_size(),kind)==q.numel()
peak1=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;after=smaps()
view=memoryview(out.view(torch.uint8).numpy())
print(json.dumps(dict(mode=mode,kind=kind,dtype=str(dt),n=q.numel(),before=before,after=after,ru_maxrss_before_kib=peak0,ru_maxrss_after_kib=peak1,peak_delta_kib=peak1-peak0,sha256=hashlib.sha256(view).hexdigest())),flush=True)
