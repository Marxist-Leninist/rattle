"""Isolated backend integration for original byte LM; no silent device fallback."""
import ctypes, pathlib, torch
from torch import nn
from torch.nn import functional as F
import baseline
P=pathlib.Path(__file__).parent
U=ctypes.c_uint64; PTR=ctypes.c_void_p
def ptr(t):
    if t.device.type!='cpu' or t.dtype!=torch.float32 or not t.is_contiguous():raise ValueError('CPU contiguous fp32 only; CUDA requires separate qualified backend')
    return PTR(t.data_ptr())
def init_lib():
    lib=ctypes.CDLL(str(P/'libkernels.so'))
    for n,np,nu in [('rattle_dyad_forward',5,4),('rattle_dyad_backward',8,4),('rattle_temporal_bias',2,2),('rattle_temporal_bias_backward',2,2)]:
        f=getattr(lib,n);f.argtypes=[PTR]*np+[U]*nu;f.restype=U
    return lib
LIB=None
def call(name,*a):
    if LIB is None:raise RuntimeError('Rattle native library not initialized')
    if getattr(LIB,name)(*a)!=1:raise RuntimeError('Rattle kernel rejected geometry')
class Dyad(torch.autograd.Function):
    @staticmethod
    def forward(ctx,en,gate,w):
        b,t,c=en.shape; assert gate.shape==en.shape and w.shape==(8,c)
        en,gate,w=[x.contiguous() for x in (en,gate,w)]
        mix=torch.empty_like(en);out=torch.empty_like(en)
        call('rattle_dyad_forward',*(ptr(x) for x in (en,gate,w,mix,out)),b,t,c,8)
        ctx.save_for_backward(en,gate,w,mix)
        return out
    @staticmethod
    def backward(ctx,grad):
        en,gate,w,mix=ctx.saved_tensors;b,t,c=en.shape;grad=grad.contiguous()
        de,dg,dw=torch.empty_like(en),torch.empty_like(gate),torch.empty_like(w)
        call('rattle_dyad_backward',*(ptr(x) for x in (en,gate,w,mix,grad,de,dg,dw)),b,t,c,8)
        return de,dg,dw
class Bias(torch.autograd.Function):
    @staticmethod
    def forward(ctx,slope,t):
        h=slope.numel();out=torch.empty((h,t,t),device=slope.device,dtype=slope.dtype)
        call('rattle_temporal_bias',ptr(slope.contiguous()),ptr(out),h,t)
        ctx.h=h;ctx.t=t
        return out
    @staticmethod
    def backward(ctx,grad):
        g=grad.contiguous();ds=torch.empty((ctx.h,),device=g.device,dtype=g.dtype)
        call('rattle_temporal_bias_backward',ptr(g),ptr(ds),ctx.h,ctx.t)
        return ds,None
class Block(baseline.Block):
    def forward(self,x):
        b,t,w=x.shape;q,k,v=self.qkv(self.ln1(x)).reshape(b,t,3,self.h,w//self.h).permute(2,0,3,1,4)
        ix=torch.arange(t,device=x.device);age=ix[:,None]-ix[None,:]
        mask=Bias.apply(F.softplus(self.decay),t).masked_fill(age<0,float('-inf'))
        o=F.scaled_dot_product_attention(q,k,v,attn_mask=mask)
        x=x+self.out(o.transpose(1,2).reshape(b,t,w));return x+self.ff(self.ln2(x))
class LM(baseline.LM):
    def __init__(self,w,h,l,t,hybrid,ff_widths):
        if not hybrid:raise ValueError('Rattle integration only for hybrid')
        super().__init__(w,h,l,t,hybrid,ff_widths)
        self.blocks=nn.ModuleList(Block(w,h,ff,hybrid) for ff in ff_widths)
    def forward(self,ids):
        t=ids.shape[1];x=self.emb(ids)+self.pos(torch.arange(t,device=ids.device));en=self.dyad_norm(x)
        x=x+Dyad.apply(en,torch.sigmoid(self.dyad_gate(en)),self.dyad_w)
        for b in self.blocks:x=b(x)
        return F.linear(self.final(x),self.emb.weight)
