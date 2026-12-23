"""Tiny actual-device guard and exact transform fixture; no checkpoint required."""
import ctypes as c, hashlib, math, json, struct, sys
from pathlib import Path
path=Path(sys.argv[1]); b=path.read_bytes()
assert hashlib.sha256(b).hexdigest()=="1236a7dab1fb2e3404017c1e6c51fce9a584a44f7cd586f9e54f42a3643c9644"
cuda=c.WinDLL("nvcuda.dll")
ci,cu,cp,cq,cn=c.c_int,c.c_uint,c.c_void_p,c.c_uint64,c.c_size_t
cpp=c.POINTER(cp)
def call(name,types,*args):
 f=getattr(cuda,name);f.argtypes=types;f.restype=ci;rc=f(*args)
 if rc:
  n=c.c_char_p()
  try:cuda.cuGetErrorName(rc,c.byref(n))
  except Exception:pass
  raise RuntimeError(f"{name} rc={rc} {n.value}")
def f32(x):return struct.unpack("<f",struct.pack("<f",x))[0]
dev=ci();ctx=cp();mod=cp();fn=cp();version=ci();name=c.create_string_buffer(128);major=ci();minor=ci()
call("cuInit",[cu],0);call("cuDeviceGet",[c.POINTER(ci),ci],c.byref(dev),0)
call("cuDeviceGetName",[cp,ci,ci],name,128,dev);call("cuDriverGetVersion",[c.POINTER(ci)],c.byref(version))
call("cuDeviceGetAttribute",[c.POINTER(ci),ci,ci],c.byref(major),75,dev);call("cuDeviceGetAttribute",[c.POINTER(ci),ci,ci],c.byref(minor),76,dev)
assert "RTX 2060" in name.value.decode() and (major.value,minor.value)==(7,5)
call("cuCtxCreate_v2",[cpp,cu,ci],c.byref(ctx),0,dev)
alloc=[]
def gpu(n):
 d=cq();call("cuMemAlloc_v2",[c.POINTER(cq),cn],c.byref(d),n);alloc.append(d);return d
try:
 # Compile only the exact emitted module; keep a JIT diagnostic if compilation fails.
 image=c.create_string_buffer(b+b"\0")
 err=c.create_string_buffer(8192);info=c.create_string_buffer(8192)
 opts=(ci*4)(3,4,5,6)
 vals=(cp*4)(c.addressof(info),len(info),c.addressof(err),len(err))
 try:call("cuModuleLoadDataEx",[cpp,cp,cu,c.POINTER(ci),cpp],c.byref(mod),image,4,opts,vals)
 except RuntimeError as e:raise RuntimeError(str(e)+" JIT "+err.value.decode(errors="replace"))
 call("cuModuleGetFunction",[cpp,cp,c.c_char_p],c.byref(fn),mod,b"hadamard_explicit_post_f32")
 count=1024
 x=(c.c_float*count)();sign=(c.c_float*count)();out=(c.c_float*count)()
 dx,ds,dy=[gpu(count*4) for _ in range(3)]
 def run(n,valid):
  for j in range(count):
   x[j]=((j*17+3)%19-9)*0.25;sign[j]=-1.0 if j%3==0 else 1.0;out[j]=12345.25
  for d,h in [(dx,x),(ds,sign),(dy,out)]:call("cuMemcpyHtoD_v2",[cq,cp,cn],d,h,count*4)
  width=cu(n);scale=c.c_float(1/math.sqrt(n) if n else 1)
  args=(cp*5)(c.addressof(dx),c.addressof(ds),c.addressof(dy),c.addressof(width),c.addressof(scale))
  call("cuLaunchKernel",[cp,cu,cu,cu,cu,cu,cu,cu,cp,cpp,cpp],fn,2,1,1,256,1,1,0,None,args,None)
  call("cuCtxSynchronize",[]);call("cuMemcpyDtoH_v2",[cp,cq,cn],out,dy,count*4)
  if valid:
   for row in range(2):
    for j in range(n):
     expected=f32(sum((-1 if (i&j).bit_count()%2 else 1)*float(x[row*n+i]) for i in range(n))*scale.value)*float(sign[j])
     assert out[row*n+j]==expected, (n,row,j,out[row*n+j],expected)
   assert all(z==12345.25 for z in out[2*n:]),("tail canary",n)
  else:
   assert all(z==12345.25 for z in out),("invalid width wrote output",n)
  return 2*n if valid else count
 valid=[1,2,4,8,16,32,64,128,256];invalid=[0,3,6,12,255,257,512]
 vals=sum(run(n,True) for n in valid);guards=sum(run(n,False) for n in invalid)
 print(json.dumps({"gpu":name.value.decode(),"driver":version.value,"sm":[major.value,minor.value],"ptx_sha256":hashlib.sha256(b).hexdigest(),"valid_widths":valid,"exact_output_values":vals,"invalid_widths":invalid,"untouched_canary_values":guards,"pass":True}))
finally:
 for d in alloc:
  try:call("cuMemFree_v2",[cq],d)
  except Exception:pass
 if mod.value:
  try:call("cuModuleUnload",[cp],mod)
  except Exception:pass
 if ctx.value:
  try:call("cuCtxDestroy_v2",[cp],ctx)
  except Exception:pass
