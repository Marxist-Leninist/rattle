"""Three-arm matched tiny decoder research, not a reproduction of Huginn.
All matrix projections use the native Rattle backend. Host Torch performs
embedding, normalization, attention softmax, CE/optim, tensor bookkeeping.
"""
import torch,math
from torch import nn
import torch.nn.functional as F
import native
class Block(nn.Module):
 def __init__(self,w,h,heads=4):
  super().__init__();self.heads=heads;self.w=w
  self.an=nn.LayerNorm(w);self.fn=nn.LayerNorm(w)
  self.qkv=native.Linear(w,3*w);self.out=native.Linear(w,w)
  self.up=native.Linear(w,h);self.down=native.Linear(h,w)
 def forward(self,x,mask):
  B,T,W=x.shape;h=self.heads;d=W//h
  q,k,v=self.qkv(self.an(x)).reshape(B,T,3,h,d).permute(2,0,3,1,4).unbind(0)
  # Dense attention matmul shape accounting; actual Torch CPU SDPA implementation can differ.
  native.COUNT['attention_matmul_fwd_mac']+=2*B*T*T*W
  if torch.is_grad_enabled() and q.requires_grad:native.COUNT['attention_matmul_bwd_est_mac']+=4*B*T*T*W
  scores=(q@k.transpose(-2,-1))/math.sqrt(d)
  scores=scores.masked_fill(~mask,-float('inf'))
  a=torch.softmax(scores,dim=-1)@v
  x=x+self.out(a.transpose(1,2).contiguous().reshape(B,T,W))
  return x+self.down(F.relu(self.up(self.fn(x))))
class Model(nn.Module):
 def __init__(self,arm,w,h,t,k,seed):
  super().__init__();self.arm=arm;self.w=w;self.t=t;self.k=k
  torch.manual_seed(seed)
  self.emb=nn.Embedding(256,w);nn.init.normal_(self.emb.weight,std=.02)
  self.pos=nn.Parameter(torch.empty(t,w));nn.init.normal_(self.pos,std=.02)
  self.blocks=nn.ModuleList(Block(w,h) for _ in range(k if arm=='standard' else 1))
  self.final=nn.LayerNorm(w);self.head=native.Linear(w,256)
  # Fixed, separate public synthetic token codebook, no learned collapse.
  g=torch.Generator().manual_seed(332211+w);cb=torch.randn((256,w),generator=g)
  cb=.5*math.sqrt(w)*F.normalize(cb,dim=-1)
  self.register_buffer('codebook',cb)
  self.register_buffer('time_direction',torch.linspace(-1,1,w))
  self.register_buffer('ar_mask',torch.ones(t,t,dtype=torch.bool).tril())
  self.register_buffer('db_mask',native.mask(t))
 def clean(self,x):return self.emb(x)+self.pos[:x.shape[1]]
 def mixed(self,x,z,tcond):
  T=x.shape[1];clean=self.clean(x)
  # Both streams have same positions. No noisy key may be used by any other row.
  noisy=z+self.pos[:T]+tcond[:,None,None]*self.time_direction
  return torch.cat([clean,noisy],dim=1)
 def ar(self,x):
  h=self.clean(x);T=x.shape[1]
  for b in self.blocks:h=b(h,self.ar_mask[:T,:T])
  return self.head(self.final(h))
 def loop(self,x,eps):
  h=self.mixed(x,.5*eps,torch.zeros(x.shape[0],device=x.device));T=x.shape[1]
  mask=self.db_mask if T==self.t else native.mask(T)
  for _ in range(self.k):h=self.blocks[0](h,mask)
  return self.head(self.final(h[:,T:]))
 def denoise(self,x,z,sigma):
  T=x.shape[1];s2=sigma*sigma;den=s2+.25
  cskip=.25/den;cout=sigma*.5/den.sqrt();cin=den.rsqrt();cnoise=sigma.log()/4
  zero=torch.zeros_like(z)
  scaled=native.blend(z,zero,cin,torch.zeros_like(cin))
  h=self.mixed(x,scaled,cnoise);mask=self.db_mask if T==self.t else native.mask(T)
  f=self.final(self.blocks[0](h,mask)[:,T:])
  return native.blend(z,f,cskip,cout)
 def diff_loss(self,x,y,sigma,eps):
  clean=self.codebook[y];z=native.blend(clean,eps,torch.ones_like(sigma),sigma)
  d=self.denoise(x,z,sigma);logits=self.head(d)
  # Per-example weighted CE, deliberately no cross-batch broadcasting.
  ce=F.cross_entropy(logits.transpose(1,2),y,reduction='none').mean(1)
  w=(sigma*sigma+.25)/((sigma*.5)**2)
  return (w*ce).mean()
 def two_first(self,x,y,sigma,eps):
  clean=self.codebook[y]
  z=native.blend(clean,eps,torch.ones_like(sigma),sigma)
  d=self.denoise(x,z,sigma)
  logits=self.head(d)
  ce=F.cross_entropy(logits.transpose(1,2),y,reduction='none').mean(1)
  loss=((sigma*sigma+.25)/((sigma*.5)**2)*ce).mean()
  next_sigma=torch.maximum(sigma*.5,torch.full_like(sigma,.002))
  alpha=next_sigma/sigma
  # Local first gradient is driven only by loss1. Second loss cannot
  # backpropagate into first denoising operation.
  with torch.no_grad():
   z2=native.blend(z.detach(),d.detach(),alpha,1-alpha)
  return loss,z2.detach(),next_sigma.detach()
 def two_second(self,x,y,z2,next_sigma):
  assert not z2.requires_grad and not next_sigma.requires_grad
  d2=self.denoise(x,z2,next_sigma)
  ce=F.cross_entropy(self.head(d2).transpose(1,2),y,reduction='none').mean(1)
  return ((next_sigma*next_sigma+.25)/((next_sigma*.5)**2)*ce).mean()
 def sample_logits(self,x,eps,steps):
  # EDM rho=7 schedule, corrected *descending* VE Euler (paper printed sign mismatch).
  B=x.shape[0];rho=7.;lo=.002;hi=80.
  sig=[(hi**(1/rho)+(lo**(1/rho)-hi**(1/rho))*i/max(1,steps-1))**rho for i in range(steps)]
  sig[0]=80.;sig.append(0.)
  z=80.*eps
  for a,b in zip(sig,sig[1:]):
   d=self.denoise(x,z,torch.full((B,),a,device=x.device))
   z=native.euler(z,d,a,b)
  return self.head(z)

