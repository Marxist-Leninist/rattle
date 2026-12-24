#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CUDA Driver ABI smoke for the Rattle-emitted sm75 dyadic kernel; no torch/nvcc needed."""
import ctypes as C, hashlib, math, os, pathlib, struct, subprocess, sys, time
P=pathlib.Path
T,W,B=96,32,16
N=B*T*W; DELAYS=(1,2,4,8,16,32,64)
F32=struct.Struct('<f'); F32_ARRAY=struct.Struct('<'+'f'*N)

def f32(x):return F32.unpack(F32.pack(x))[0]
def reference(local,value,mix):
 out=[]
 for b in range(B):
  for t in range(T):
   for w in range(W):
    i=(b*T+t)*W+w;acc=0.;count=0
    for d in DELAYS:
     if d<=t:acc=f32(acc+value[(b*T+t-d)*W+w]);count+=1
    far=f32(acc/max(1,count));out.append(f32(f32(local[i]*f32(1-mix[i]))+f32(far*mix[i])))
 return F32_ARRAY.pack(*out)

def validate(n, ptrs, sizes):
 if not 0<n<=3145728 or n%3072:raise ValueError('invalid n')
 nbytes=n*4
 if len(ptrs)!=4 or len(sizes)!=4:raise ValueError('ABI arity')
 for p,s in zip(ptrs,sizes):
  if not 0<p<=2**64-1 or p%4 or s<nbytes or p+nbytes>2**64-1:raise ValueError('invalid declared pointer range')
 for i,p in enumerate(ptrs):
  for q in ptrs[i+1:]:
   if max(p,q)<min(p+nbytes,q+nbytes):raise ValueError('overlapping declared buffers')
 return n//256

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check_fixture(folder):
 receipt=(folder/'ACTIVATION_RECEIPTS.sha256').read_text(); expected={line.split()[1].split('/')[-1]:line.split()[0] for line in receipt.splitlines() if len(line.split())>=2}
 raw=[]
 for name in ('local','value','mix','u'):
  f=folder/f'activation-{name}.f32';assert f.stat().st_size==N*4;assert digest(f)==expected[f.name];raw.append(f.read_bytes())
 arrays=[F32_ARRAY.unpack(x) for x in raw];assert all(math.isfinite(v) for a in arrays for v in a);assert all(0<=x<=1 for x in arrays[2]);return raw,reference(*arrays[:3])

def compare(a,b):
 aa,bb=F32_ARRAY.unpack(a),F32_ARRAY.unpack(b);return {'bit_exact':sum(a[i:i+4]==b[i:i+4] for i in range(0,len(a),4)),'total':len(aa),'max_abs':max(abs(x-y) for x,y in zip(aa,bb))}

def gpu_idle():
 # No foreground window; query freshly immediately before any CUDA context.
 smi='nvidia-smi.exe' if os.name=='nt' else 'nvidia-smi';opts={'creationflags':0x08000000} if os.name=='nt' else {}
 row=subprocess.check_output([smi,'--query-gpu=utilization.gpu,memory.used,temperature.gpu','--format=csv,noheader,nounits'],timeout=4,text=True,**opts).strip().splitlines()
 if len(row)!=1:raise RuntimeError('expected precisely one GPU')
 util,mem,temp=map(int,row[0].split(','));print('fresh GPU admission',util,mem,temp,flush=True)
 if util>5 or mem>128 or temp>=70:raise RuntimeError('GPU not idle or too hot; no context opened')

def main():
 if len(sys.argv)!=3:raise SystemExit('usage: run_dyadic_cuda.py CUBIN FIXTURE_DIR (or --cpu FIXTURE_DIR)')
 if sys.argv[2]=='--synthetic':
  local=[((i*17)%257-128)/16 for i in range(N)]; value=[((i*31)%1021-510)/256 for i in range(N)]; mix=[(i%9)/8 for i in range(N)]
  raw=[F32_ARRAY.pack(*a) for a in (local,value,mix)];ref=reference(local,value,mix);raw.append(ref)
  print('synthetic CPU reference SHA',hashlib.sha256(ref).hexdigest(),flush=True)
 else:
  folder=P(sys.argv[2]);raw,ref=check_fixture(folder);print('CPU reference vs frozen framework',compare(ref,raw[3]),flush=True)
 if sys.argv[1]=='--cpu':return
 cubin=P(sys.argv[1]);assert digest(cubin)=='444a081d9d42c6a011c55aaea3846cf283e0fda6f795a68648735ddbfff4c1ef'
 gpu_idle();cuda=C.WinDLL('nvcuda.dll') if os.name=='nt' else C.CDLL('libcuda.so.1')
 I,U,V,Q,S=C.c_int,C.c_uint,C.c_void_p,C.c_uint64,C.c_size_t
 def call(name,types,*a):
  f=getattr(cuda,name);f.argtypes=types;f.restype=I;rc=f(*a)
  if rc:raise RuntimeError(f'{name} failed {rc}')
 dev=I();ctx=V();mod=V();fn=V();driver=I();maj=I();minor=I();name=C.create_string_buffer(128);ptrs=[]
 call('cuInit',[U],0);call('cuDeviceGet',[C.POINTER(I),I],C.byref(dev),0);call('cuDriverGetVersion',[C.POINTER(I)],C.byref(driver));call('cuDeviceGetName',[V,I,I],name,128,dev)
 for attr,out in [(75,maj),(76,minor)]:call('cuDeviceGetAttribute',[C.POINTER(I),I,I],C.byref(out),attr,dev)
 if (maj.value,minor.value)!=(7,5):raise RuntimeError('device is not SM75')
 print('DEVICE',name.value.decode(),driver.value,flush=True)
 call('cuCtxCreate_v2',[C.POINTER(V),U,I],C.byref(ctx),0,dev)
 try:
  image=C.create_string_buffer(cubin.read_bytes());call('cuModuleLoadData',[C.POINTER(V),V],C.byref(mod),image);call('cuModuleGetFunction',[C.POINTER(V),V,C.c_char_p],C.byref(fn),mod,b'dyadic_mixer_f32_t96_w32')
  for _ in range(4):
   q=Q();call('cuMemAlloc_v2',[C.POINTER(Q),S],C.byref(q),N*4);ptrs.append(q)
  grid=validate(N,[p.value for p in ptrs],[N*4]*4)
  def upload(ptr,data):call('cuMemcpyHtoD_v2',[Q,V,S],ptr,C.create_string_buffer(data),len(data))
  for ptr,data in zip(ptrs[:3],raw[:3]):upload(ptr,data)
  sentinel=struct.pack('<I',0x7f7fffff)*N
  def launch(n,blocks):
   upload(ptrs[3],sentinel);nn=U(n);args=(V*5)(*[C.cast(C.byref(x),V) for x in ptrs+[nn]])
   call('cuLaunchKernel',[V,U,U,U,U,U,U,U,V,C.POINTER(V),C.POINTER(V)],fn,blocks,1,1,256,1,1,0,None,args,None)
   call('cuCtxSynchronize',[]);dst=C.create_string_buffer(N*4);call('cuMemcpyDtoH_v2',[V,Q,S],dst,ptrs[3],N*4);return dst.raw
  start=time.monotonic();res=launch(N,grid);print('GPU vs independent CPU',compare(res,ref),'GPU vs fixture expected',compare(res,raw[3]),'elapsed_s',time.monotonic()-start,flush=True)
  assert res==ref, 'exact F32 control mismatch'
  for n in (0,N-1,3145729):assert launch(n,1)==sentinel,'invalid shape wrote output'
  # Last valid output plus one out-of-range block: bounds guard must leave valid result intact.
  assert launch(N,grid+1)==ref
  print('PASS invalid shape controls=3 plus extra grid block; output SHA',hashlib.sha256(res).hexdigest(),flush=True)
 finally:
  for q in reversed(ptrs):call('cuMemFree_v2',[Q],q)
  if mod:call('cuModuleUnload',[V],mod)
  call('cuCtxDestroy_v2',[V],ctx)
if __name__=='__main__':main()
