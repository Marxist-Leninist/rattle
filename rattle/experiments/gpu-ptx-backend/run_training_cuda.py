#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Synthetic bounded device test for real Rattle PTX backward and out-of-place AdamW.
Not full training; actual model fixture is checked separately on CPU.
"""
import ctypes as C, hashlib, math, os, pathlib, struct, subprocess, sys, time
P=pathlib.Path; B,T,W=16,96,32; N=B*T*W; A=16800; D=(1,2,4,8,16,32,64); F=struct.Struct('<f')
def f32(x):return F.unpack(F.pack(x))[0]
def pack(a):return struct.pack('<'+'f'*len(a),*a)
def unpack(b):return struct.unpack('<'+'f'*(len(b)//4),b)
def sha(b):return hashlib.sha256(b).hexdigest()
def compare(a,b):
 x,y=unpack(a),unpack(b);return {'exact':sum(a[i:i+4]==b[i:i+4] for i in range(0,len(a),4)),'total':len(x),'max_abs':max(abs(j-k) for j,k in zip(x,y))}
def backward(local,value,mix,du,reverse=True,wrong_gate=False):
 dl=[];dg=[];gf=[]
 for i in range(N):
  t=i//W%T;ds=[d for d in D if d<=t];far=0.
  for d in ds:far=f32(far+value[i-d*W])
  far=f32(far/max(1,len(ds)));one=f32(1-mix[i]);dl.append(f32(du[i]*one));gm=f32(f32(du[i]*far)-f32(du[i]*local[i]));dg.append(f32(f32(gm*mix[i])*one) if wrong_gate else f32(f32(gm*one)*mix[i]));gf.append(f32(f32(du[i]*mix[i])/max(1,len(ds))))
 dv=[]
 for i in range(N):
  t=i//W%T;acc=0.
  for d in (D[::-1] if reverse else D):
   if t+d<T:acc=f32(acc+gf[i+d*W])
  dv.append(acc)
 return list(map(pack,(dl,dv,dg)))
def adam(inputs,step,scalars):
 p,g,m,v=inputs;decay,b2,o1,o2,step_size,bias2,eps=scalars;out=[[],[],[]]
 for pi,gi,mi,vi in zip(p,g,m,v):
  mn=f32(mi+f32(f32(gi-mi)*o1));vn=f32(f32(vi*b2)+f32(f32(gi*gi)*o2));den=f32(f32(f32(math.sqrt(vn))/bias2)+eps);pn=f32(f32(pi*decay)-f32(f32(step_size*mn)/den));out[0].append(pn);out[1].append(mn);out[2].append(vn)
 return list(map(pack,out))
def scalar(step):return list(map(f32,(1-.002*.01,.999,1-.9,1-.999,.002/(1-.9**step),math.sqrt(1-.999**step),1e-8)))
def synthetic_back():return ([(i*17%257-128)/16 for i in range(N)],[(i*31%1021-510)/256 for i in range(N)],[(i%9)/8 for i in range(N)],[(i*19%1009-504)/65536 for i in range(N)])
def synthetic_adam(step):return ([(i*11%257-128)/64 for i in range(A)],[(i*29%4093-2046)/65536 for i in range(A)],[0. if step==1 else (i*37%257-128)/65536 for i in range(A)],[0. if step==1 else (i*13%129)/1048576 for i in range(A)])
def check_actual(folder):
 paths=['activation-local','activation-value','activation-mix','grad-u','grad-local','grad-value','grad-gate']; receipts={}
 for name in ('ACTIVATION_RECEIPTS.sha256','GRAD_ACTIVATIONS.sha256'):
  for line in (folder/name).read_text().splitlines():
   h,p=line.split(maxsplit=1);receipts[P(p.strip()).name]=h
 vals=[]
 for name in paths:
  p=folder/(name+'.f32');b=p.read_bytes();assert len(b)==N*4 and sha(b)==receipts[p.name];vals.append(b)
 inputs=list(map(unpack,vals[:4]));assert all(math.isfinite(x) for a in inputs for x in a);ref=backward(*inputs)
 print('actual frozen gradients', [compare(a,b) for a,b in zip(ref,vals[4:])],flush=True);assert ref==vals[4:]
 wrong=backward(*inputs,reverse=False,wrong_gate=True);print('negative arithmetic controls',compare(wrong[1],vals[5]),compare(wrong[2],vals[6]),flush=True);assert wrong[1]!=vals[5] and wrong[2]!=vals[6]
def validate(n,ptrs,sizes):
 if not ((n==N or n==A) and len(ptrs)==7 and len(sizes)==7):raise ValueError('shape/arity')
 size=n*4
 for i,p in enumerate(ptrs):
  if p<=0 or p%4 or p+size>2**64-1 or sizes[i]<size:raise ValueError('invalid range')
  for q in ptrs[:i]:
   if p<q+size and q<p+size:raise ValueError('overlap')
 return (n+255)//256

def gpu_idle():
 smi='nvidia-smi.exe' if os.name=='nt' else 'nvidia-smi';opts={'creationflags':0x08000000} if os.name=='nt' else {}
 row=subprocess.check_output([smi,'--query-gpu=utilization.gpu,memory.used,temperature.gpu','--format=csv,noheader,nounits'],timeout=4,text=True,**opts).strip().splitlines();assert len(row)==1
 u,m,t=map(int,row[0].split(','));print('fresh GPU admission',u,m,t,flush=True)
 if u>5 or m>128 or t>=70:raise RuntimeError('GPU not idle/hot; no context opened')

def main():
 if len(sys.argv)==3 and sys.argv[1]=='--actual-cpu':check_actual(P(sys.argv[2]));return
 if len(sys.argv)==2 and sys.argv[1]=='--synthetic-cpu':
  print('synthetic backward hashes',[sha(x) for x in backward(*synthetic_back())]);print('Adam hashes',[[sha(x) for x in adam(synthetic_adam(s),s,scalar(s))] for s in (1,17)]);return
 if len(sys.argv)!=3:raise SystemExit('usage: run_training_cuda.py backward.cubin adamw.cubin')
 back,adamfile=map(P,sys.argv[1:]);assert sha(back.read_bytes())=='7dce1af5ec44fa9349517e8dbd50e08ce7a9fa170d88084e670f0576757c51f3';assert sha(adamfile.read_bytes())=='01d8e504b4b51f28bb403cc3fba0d23589443a9cf655efc0ff6f340176d4f721'
 sb=synthetic_back();rb=backward(*sb);asyn=[(s,synthetic_adam(s),scalar(s)) for s in (1,17)];ra=[adam(v,s,q) for s,v,q in asyn]
 gpu_idle();cuda=C.WinDLL('nvcuda.dll') if os.name=='nt' else C.CDLL('libcuda.so.1');I,U,V,Q,S=C.c_int,C.c_uint,C.c_void_p,C.c_uint64,C.c_size_t
 def call(name,types,*a):
  fn=getattr(cuda,name);fn.argtypes=types;fn.restype=I;rc=fn(*a)
  if rc:raise RuntimeError(f'{name} failed {rc}')
 dev=I();ctx=V();driver=I();major=I();minor=I();name=C.create_string_buffer(128)
 call('cuInit',[U],0);call('cuDeviceGet',[C.POINTER(I),I],C.byref(dev),0);call('cuDriverGetVersion',[C.POINTER(I)],C.byref(driver));call('cuDeviceGetName',[V,I,I],name,128,dev)
 for attr,val in ((75,major),(76,minor)):call('cuDeviceGetAttribute',[C.POINTER(I),I,I],C.byref(val),attr,dev)
 if (major.value,minor.value)!=(7,5):raise RuntimeError('not sm75')
 print('DEVICE',name.value.decode(),driver.value,flush=True);call('cuCtxCreate_v2',[C.POINTER(V),U,I],C.byref(ctx),0,dev)
 def with_module(file,symbol,n,tests):
  mod=V();fn=V();ptrs=[]
  try:
   image=C.create_string_buffer(file.read_bytes());call('cuModuleLoadData',[C.POINTER(V),V],C.byref(mod),image);call('cuModuleGetFunction',[C.POINTER(V),V,C.c_char_p],C.byref(fn),mod,symbol)
   for _ in range(7):
    p=Q();call('cuMemAlloc_v2',[C.POINTER(Q),S],C.byref(p),n*4);ptrs.append(p)
   grid=validate(n,[p.value for p in ptrs],[n*4]*7);sentinel=struct.pack('<I',0x7fc12345)*n
   def upload(p,data):call('cuMemcpyHtoD_v2',[Q,V,S],p,C.create_string_buffer(data),len(data))
   def read(p):
    d=C.create_string_buffer(n*4);call('cuMemcpyDtoH_v2',[V,Q,S],d,p,n*4);return d.raw
   def launch(inputs,num=n,step=None,scalars=None,blocks=grid):
    for p,x in zip(ptrs[:4],inputs):upload(p,pack(x))
    for p in ptrs[4:]:upload(p,sentinel)
    tail=[U(num)] if step is None else [U(num),U(step),*[C.c_float(v) for v in scalars]]
    params=(V*(7+len(tail)))(*[C.cast(C.byref(x),V) for x in ptrs+tail]);call('cuLaunchKernel',[V,U,U,U,U,U,U,U,V,C.POINTER(V),C.POINTER(V)],fn,blocks,1,1,256,1,1,0,None,params,None);call('cuCtxSynchronize',[])
    return [read(p) for p in ptrs[4:]]
   tests(launch,read,ptrs,sentinel,grid)
  finally:
   for p in reversed(ptrs):call('cuMemFree_v2',[Q],p)
   if mod:call('cuModuleUnload',[V],mod)
 try:
  def back_test(launch,read,ptrs,s,grid):
   start=time.monotonic();got=launch(sb);print('back exact',[compare(a,b) for a,b in zip(got,rb)],'wall',time.monotonic()-start,flush=True);assert got==rb
   assert launch(sb,num=N-1,blocks=1)==[s]*3;assert launch(sb,num=0,blocks=1)==[s]*3;assert launch(sb,blocks=grid+1)==rb;print('back guard pass, hashes',[sha(x) for x in got],flush=True)
  with_module(back,b'dyadic_backward_f32_t96_w32',N,back_test)
  def adam_test(launch,read,ptrs,s,grid):
   for (step,v,q),expected in zip(asyn,ra):
    got=launch(v,step=step,scalars=q); print('adam step',step,[compare(a,b) for a,b in zip(got,expected)],flush=True);assert got==expected;assert [read(p) for p in ptrs[:4]]==list(map(pack,v));print('adam hashes',[sha(x) for x in got],flush=True)
   step,v,q=asyn[0];assert launch(v,step=0,scalars=q)==[s]*3;assert launch(v,num=A-1,step=step,scalars=q)==[s]*3
   qbad=q.copy();qbad[-1]=0.;assert launch(v,step=step,scalars=qbad)==[s]*3
   bad=[x.copy() for x in v];bad[3][7]=-1.;got=launch(bad,step=step,scalars=q);assert all(x[28:32]==s[28:32] for x in got);assert [read(p) for p in ptrs[:4]]==list(map(pack,bad));print('adam invalid shape/step/eps and negative variance lane guarded; state unchanged',flush=True)
  with_module(adamfile,b'adamw_step_f32_n16800',A,adam_test)
 finally:call('cuCtxDestroy_v2',[V],ctx)
if __name__=='__main__':main()
