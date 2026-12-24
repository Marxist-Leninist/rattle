# SPDX-License-Identifier: Apache-2.0
"""Optional PyTorch CUDA integration with the checked Rattle-emitted kernels.
No device installation, no CPU transfer for activations, no private data. This adapter
requires a CUDA-enabled torch build. Driver micro-smokes are verified separately;
this torch adapter has not been executed on MSI (CUDA torch was unavailable there).
"""
import ctypes as C,hashlib,math,os,pathlib
import torch
FWD='444a081d9d42c6a011c55aaea3846cf283e0fda6f795a68648735ddbfff4c1ef'
BACK='7dce1af5ec44fa9349517e8dbd50e08ce7a9fa170d88084e670f0576757c51f3'
ADAM='01d8e504b4b51f28bb403cc3fba0d23589443a9cf655efc0ff6f340176d4f721'
I,U,V,Q=C.c_int,C.c_uint,C.c_void_p,C.c_uint64
class Driver:
 def __init__(self,device,paths):
  self.device=torch.device(device);assert self.device.type=='cuda' and torch.cuda.is_available() and len(paths)==3;self.device=torch.device('cuda',torch.cuda.current_device() if self.device.index is None else self.device.index);self.cuda=C.WinDLL('nvcuda.dll') if os.name=='nt' else C.CDLL('libcuda.so.1');self.modules=[];self.functions={};self.closed=False
  with torch.cuda.device(self.device):
   assert torch.cuda.get_device_capability(self.device)==(7,5),'requires exact sm75 cubin target';torch.cuda.init();torch.empty(1,device=self.device,dtype=torch.float32)
   self.context=V();self.call('cuCtxGetCurrent',[C.POINTER(V)],C.byref(self.context));assert self.context.value,'PyTorch CUDA context missing'
   try:
    for path,sha,symbol in zip(paths,(FWD,BACK,ADAM),('dyadic_mixer_f32_t96_w32','dyadic_backward_f32_t96_w32','adamw_step_f32_n16800')):
     b=pathlib.Path(path).read_bytes();assert hashlib.sha256(b).hexdigest()==sha,'cubin mismatch';image=C.create_string_buffer(b);mod=V();fn=V();self.call('cuModuleLoadData',[C.POINTER(V),V],C.byref(mod),image);self.modules.append(mod);self.call('cuModuleGetFunction',[C.POINTER(V),V,C.c_char_p],C.byref(fn),mod,symbol.encode());self.functions[symbol]=fn
   except BaseException:
    self.close();raise
 def call(self,name,types,*args):
  f=getattr(self.cuda,name);f.argtypes=types;f.restype=I;rc=f(*args)
  if rc:raise RuntimeError(f'{name} failed CUDA driver rc={rc}')
 def launch(self,symbol,tensors,n,tail=()):
  assert not self.closed
  if symbol=='adamw_step_f32_n16800':assert n==16800 and len(tensors)==7 and len(tail)==8
  else:assert 0<n<=3145728 and n%3072==0 and len(tensors)==(4 if 'mixer' in symbol else 7) and not tail
  with torch.cuda.device(self.device):
   ctx=V();self.call('cuCtxGetCurrent',[C.POINTER(V)],C.byref(ctx));assert ctx.value==self.context.value,'CUDA context changed'
   spans=[]
   for t in tensors:
    assert t.device==self.device and t.dtype==torch.float32 and t.is_contiguous() and t.numel()==n
    p=t.data_ptr();end=p+4*n;assert p and p%4==0 and end<=2**64-1;assert all(end<=a or b<=p for a,b in spans),'overlapping CUDA buffers';spans.append((p,end))
   args=[Q(x[0]) for x in spans]+[U(n)]+list(tail);arr=(V*len(args))(*[C.cast(C.byref(x),V) for x in args]);stream=torch.cuda.current_stream(self.device)
   self.call('cuLaunchKernel',[V,U,U,U,U,U,U,U,V,C.POINTER(V),C.POINTER(V)],self.functions[symbol],(n+255)//256,1,1,256,1,1,0,V(stream.cuda_stream),arr,None)
   for t in tensors:t.record_stream(stream)
 def close(self):
  if self.closed:return
  with torch.cuda.device(self.device):
   torch.cuda.synchronize(self.device)
   for mod in reversed(self.modules):self.call('cuModuleUnload',[V],mod)
  self.modules.clear();self.closed=True
 def __enter__(self):return self
 def __exit__(self,*exc):self.close()

def _finite(*tensors):
 if not all(bool(torch.isfinite(t).all().item()) for t in tensors):raise FloatingPointError('nonfinite input or rejected kernel output; no optimizer commit')
def _outputs(t,count):return [torch.full_like(t,float('nan')) for _ in range(count)]
class DyadicMix(torch.autograd.Function):
 @staticmethod
 def forward(ctx,local,value,gate,runtime):
  assert local.ndim==3 and tuple(local.shape[1:])==(96,32) and local.shape==value.shape==gate.shape
  l,v,g=local.contiguous(),value.contiguous(),gate.contiguous();_finite(l,v,g);m=torch.sigmoid(g).contiguous();out=_outputs(l,1)[0]
  runtime.launch('dyadic_mixer_f32_t96_w32',[l,v,m,out],l.numel());_finite(out);ctx.save_for_backward(l,v,m);ctx.runtime=runtime;return out
 @staticmethod
 @torch.autograd.function.once_differentiable
 def backward(ctx,du):
  l,v,m=ctx.saved_tensors;d=du.contiguous();_finite(d);dl,dv,dg=_outputs(l,3);ctx.runtime.launch('dyadic_backward_f32_t96_w32',[l,v,m,d,dl,dv,dg],l.numel());_finite(dl,dv,dg);return dl,dv,dg,None

class AdamW16800:
 """Scoped out-of-place AdamW, explicit 1..160 step limit; no gradient clipping or AMSGrad.
 Only commits after all output arrays are validated. Caller manages checkpoint/state serialization.
 """
 def __init__(self,params,runtime,lr=.002,beta1=.9,beta2=.999,eps=1e-8,weight_decay=.01):
  self.params=list(params);assert len({id(x) for x in self.params})==len(self.params) and sum(x.numel() for x in self.params)==16800;self.rt=runtime;self.q=(lr,beta1,beta2,eps,weight_decay);self.t=0;self.m=torch.zeros(16800,device=runtime.device,dtype=torch.float32);self.v=torch.zeros_like(self.m)
  for p in self.params:assert p.device==runtime.device and p.dtype==torch.float32 and p.is_contiguous()
 def zero_grad(self):
  for p in self.params:p.grad=None
 @torch.no_grad()
 def step(self):
  t=self.t+1;assert t<=160 and all(p.grad is not None for p in self.params);lr,b1,b2,eps,wd=self.q
  p=torch.cat([x.detach().view(-1) for x in self.params]);g=torch.cat([x.grad.detach().contiguous().view(-1) for x in self.params]);_finite(p,g,self.m,self.v);assert bool((self.v>=0).all().item());po,mo,vo=_outputs(p,3)
  coeff=(1-lr*wd,b2,1-b1,1-b2,lr/(1-b1**t),math.sqrt(1-b2**t),eps);assert all(math.isfinite(x) and x>0 for x in coeff)
  self.rt.launch('adamw_step_f32_n16800',[p,g,self.m,self.v,po,mo,vo],16800,[U(t),*[C.c_float(x) for x in coeff]]);_finite(po,mo,vo);assert bool((vo>=0).all().item())
  # Every output checked before any model parameters are updated.
  start=0
  for x in self.params:k=x.numel();x.copy_(po[start:start+k].view_as(x));start+=k
  self.m,self.v,self.t=mo,vo,t
