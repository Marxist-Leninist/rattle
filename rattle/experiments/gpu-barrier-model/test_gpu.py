import ctypes as c, hashlib, random
from pathlib import Path
s=Path(__file__).with_name("sum.ptx").read_bytes().decode("ascii")
assert hashlib.sha256(s.encode()).hexdigest()=="d04932bd96b7b1c1c26443c424459052217b9af4d800c75a3f58eb029ca98175"
d=c.CDLL("libcuda.so.1")
i=c.c_int; u=c.c_uint; p=c.c_void_p; q=c.c_uint64; n=c.c_size_t; pp=c.POINTER(p)
def call(name, types, *args):
 f=getattr(d,name); f.argtypes=types; f.restype=i
 rc=f(*args)
 if rc:
  e=c.c_char_p()
  d.cuGetErrorName(rc,c.byref(e))
  raise RuntimeError((name,rc,e.value))
ctx=p(); dev=i(); mod=p(); fn=p(); a=q(); b=q()
call("cuInit",[u],0)
call("cuDeviceGet",[c.POINTER(i),i],c.byref(dev),0)
name=c.create_string_buffer(128)
call("cuDeviceGetName",[p,i,i],name,128,dev)
call("cuCtxCreate_v2",[pp,u,i],c.byref(ctx),0,dev)
try:
 call("cuModuleLoadData",[pp,c.c_char_p],c.byref(mod),s.encode())
 call("cuModuleGetFunction",[pp,p,c.c_char_p],c.byref(fn),mod,b"sum4_barrier")
 call("cuMemAlloc_v2",[c.POINTER(q),n],c.byref(a),16)
 call("cuMemAlloc_v2",[c.POINTER(q),n],c.byref(b),8)
 r=random.Random(24022)
 vec=[(0,0,0,0),(2**32-1,)*4,(1,2,3,4),(2**32-1,0,1,0)]
 vec += [tuple(r.getrandbits(32) for _ in range(4)) for k in range(124)]
 params=(p*2)(c.addressof(a),c.addressof(b))
 for k,v in enumerate(vec):
  inp=(u*4)(*v); out=q()
  call("cuMemcpyHtoD_v2",[q,p,n],a,inp,16)
  call("cuLaunchKernel",[p,u,u,u,u,u,u,u,p,pp,pp],fn,1,1,1,128,1,1,0,None,params,None)
  call("cuCtxSynchronize",[])
  call("cuMemcpyDtoH_v2",[p,q,n],c.byref(out),b,8)
  assert out.value==sum(v),(k,v,out.value)
 print("GPU="+name.value.decode(),"vector_matches="+str(len(vec)),"ptx_sha256="+hashlib.sha256(s.encode()).hexdigest(),flush=True)
finally:
 if b.value: call("cuMemFree_v2",[q],b)
 if a.value: call("cuMemFree_v2",[q],a)
 if mod.value: call("cuModuleUnload",[p],mod)
 call("cuCtxDestroy_v2",[p],ctx)
