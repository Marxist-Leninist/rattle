"""CUDA-only Rattle-emitted PTX integration. Requires independently assembled and qualified cubin."""
import ctypes as C,pathlib,hashlib,torch,baseline
from torch import nn
from torch.nn import functional as F
P=pathlib.Path(__file__).parent
A=C.c_void_p
class Driver:
    def __init__(self,cubin,arch,expected_sha256):
        if hashlib.sha256(pathlib.Path(cubin).read_bytes()).hexdigest()!=expected_sha256:raise RuntimeError("cubin qualification digest mismatch")
        if not torch.cuda.is_available():raise RuntimeError('GPU only; no fallback')
        if arch not in (75,86) or torch.cuda.get_device_capability()!=(arch//10,arch%10):raise RuntimeError('explicit matching sm75 or sm86 target required; distinct qualification mandatory')
        torch.cuda.init()
        self.api=C.CDLL('libcuda.so.1')
        self.api.cuModuleLoad.argtypes=[C.POINTER(A),C.c_char_p]
        self.api.cuModuleGetFunction.argtypes=[C.POINTER(A),A,C.c_char_p]
        self.api.cuLaunchKernel.argtypes=[A,C.c_uint,C.c_uint,C.c_uint,C.c_uint,C.c_uint,C.c_uint,C.c_uint,A,C.POINTER(A),C.POINTER(A)]
        self.mod=A();self.check(self.api.cuModuleLoad(C.byref(self.mod),str(cubin).encode()))
        self.f={}
        for name in ['dyad_fwd','dyad_back','dyad_dw','temporal_bias','temporal_back']:
            fn=A();self.check(self.api.cuModuleGetFunction(C.byref(fn),self.mod,name.encode()));self.f[name]=fn
    @staticmethod
    def check(rc):
        if rc!=0:raise RuntimeError('CUDA driver error '+str(rc))
    def launch(self,name,n,tensors):
        dev=torch.cuda.current_device()
        assert all(t.is_cuda and t.device.index==dev and t.dtype==torch.float32 and t.is_contiguous() for t in tensors)
        ptrs=[A(t.data_ptr()) for t in tensors]
        args=(A*len(ptrs))(*(C.cast(C.byref(p),A) for p in ptrs))
        self.check(self.api.cuLaunchKernel(self.f[name],(n+127)//128,1,1,128,1,1,0,A(torch.cuda.current_stream().cuda_stream),args,None))
DRIVER=None
class Dyad(torch.autograd.Function):
    @staticmethod
    def forward(ctx,en,gate,w):
        assert en.shape==(4,256,256) and gate.shape==en.shape and w.shape==(8,256)
        en,gate,w=[x.contiguous() for x in (en,gate,w)];mix=torch.empty_like(en);out=torch.empty_like(en)
        DRIVER.launch('dyad_fwd',en.numel(),(en,gate,w,mix,out));ctx.save_for_backward(en,gate,w,mix);return out
    @staticmethod
    def backward(ctx,grad):
        en,gate,w,mix=ctx.saved_tensors;grad=grad.contiguous();de,dg,dw=torch.empty_like(en),torch.empty_like(gate),torch.empty_like(w)
        DRIVER.launch('dyad_back',en.numel(),(gate,w,mix,grad,de,dg));DRIVER.launch('dyad_dw',w.numel(),(en,gate,grad,dw));return de,dg,dw
class Bias(torch.autograd.Function):
    @staticmethod
    def forward(ctx,slope,t):
        assert slope.shape==(4,) and t==256
        out=torch.empty((4,256,256),device=slope.device,dtype=slope.dtype);DRIVER.launch('temporal_bias',out.numel(),(slope.contiguous(),out));return out
    @staticmethod
    def backward(ctx,grad):
        grad=grad.contiguous();ds=torch.empty((4,),device=grad.device,dtype=grad.dtype);DRIVER.launch('temporal_back',4,(grad,ds));return ds,None
class Block(baseline.Block):
    def forward(self,x):
        b,t,w=x.shape;q,k,v=self.qkv(self.ln1(x)).reshape(b,t,3,self.h,w//self.h).permute(2,0,3,1,4)
        ix=torch.arange(t,device=x.device);age=ix[:,None]-ix[None,:]
        mask=Bias.apply(F.softplus(self.decay),t).masked_fill(age<0,float('-inf'))
        o=F.scaled_dot_product_attention(q,k,v,attn_mask=mask);x=x+self.out(o.transpose(1,2).reshape(b,t,w));return x+self.ff(self.ln2(x))
class LM(baseline.LM):
    def __init__(self,w,h,l,t,hybrid,ff_widths):
        assert (w,h,t,hybrid)==(256,4,256,True)
        super().__init__(w,h,l,t,hybrid,ff_widths);self.blocks=nn.ModuleList(Block(w,h,ff,hybrid) for ff in ff_widths)
    def forward(self,ids):
        assert ids.shape==(4,256)
        x=self.emb(ids)+self.pos(torch.arange(256,device=ids.device));en=self.dyad_norm(x);x=x+Dyad.apply(en,torch.sigmoid(self.dyad_gate(en)),self.dyad_w)
        for b in self.blocks:x=b(x)
        return F.linear(self.final(x),self.emb.weight)
