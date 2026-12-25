import math
"""Actual CUDA proof-aware oracle. Independent real FP64 CPU reference."""
import torch,ctypes as C,math,json,copy
import torch.nn.functional as F
import native
from model import Model
torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.manual_seed(117);torch.backends.cuda.matmul.allow_tf32=False;native.load('db_kernels.ptx')
def need(x,m):
 if not x:raise RuntimeError(m)
def close(a,b,label,rtol=2e-5,atol=3e-6):
 a=a.detach().cpu();b=b.detach().cpu()
 need(torch.isfinite(a).all() and torch.isfinite(b).all(),label+' finite')
 err=(a-b).abs().max().item();need(torch.allclose(a,b,rtol=rtol,atol=atol),label+' '+str(err));return err
rep={}
for r,di,do in [(1,3,4),(13,7,19),(32,32,256),(128,32,96)]:
 x=(torch.randn(r,di)*.1).cuda().requires_grad_();w=(torch.randn(do,di)*.2).cuda().requires_grad_();g=(torch.randn(r,do)*.1).cuda()
 y=native.RLinearFn.apply(x,w);dy=torch.autograd.grad(y,(x,w),g)
 xx=x.detach().cpu().double().requires_grad_();ww=w.detach().cpu().double().requires_grad_();yy=F.linear(xx,ww);ref=torch.autograd.grad(yy,(xx,ww),g.cpu().double())
 rep[f'linear-{r}-{di}-{do}']=[close(y,yy.float(),'linear'),close(dy[0],ref[0].float(),'dx'),close(dy[1],ref[1].float(),'dw')]
a=torch.randn(3,7,5,device='cuda',requires_grad=True);b=torch.randn_like(a,requires_grad=True);wa=torch.tensor([.1,.3,.7],device='cuda');wb=torch.tensor([.9,.2,.1],device='cuda');g=torch.randn_like(a)
o=native.blend(a,b,wa,wb);da,db=torch.autograd.grad(o,(a,b),g)
rep['blend']=[close(o,a*wa[:,None,None]+b*wb[:,None,None],'blend'),close(da,g*wa[:,None,None],'da'),close(db,g*wb[:,None,None],'db')]
for t in (1,2,3,32,128):
 m=native.mask(t).cpu();expected=torch.zeros(2*t,2*t,dtype=torch.bool)
 for i in range(2*t):
  for j in range(2*t):expected[i,j]=(i<t and j<t and j<=i) or (i>=t and (j==i or (j<t and j<=i-t)))
 need(torch.equal(m,expected),'mask')
rep['masks']=sum(4*t*t for t in (1,2,3,32,128))
y=torch.randn(2,8,16,device='cuda');eps=torch.randn_like(y)
for s,n in [(80.,10.),(1.,.5),(.002,0.)]:
 z=y+s*eps;out=native.euler(z,y,s,n);rep[f'euler-{s}-{n}']=close(out,y+n*eps,'Euler',rtol=2e-5,atol=3e-5)
 need((out-y).square().sum() <= (z-y).square().sum()+1e-4,'contract')
bad=0
x=torch.randn(4,4,device='cuda');w=torch.randn(4,4,device='cuda');o=torch.full((4,4),123.,device='cuda')
native.launch('db_gpu_fwd',16,[native.ptr(x),native.ptr(w),native.ptr(o)]+[native.u(v) for v in (4,4,4,15,16,16)])
need((o==123).all(),'invalid capacity unchanged');bad+=1
for sig,ne in [(0.,0.),(1.,2.),(1.,-1.),(float('nan'),0.)]:
 native.launch('db_gpu_euler',16,[native.ptr(x),native.ptr(w),native.ptr(o),native.u(16),native.f(sig),native.f(ne)])
 need((o==123).all(),'bad schedule unchanged');bad+=1
m=torch.full((4,4),77,dtype=torch.uint8,device='cuda')
native.launch('db_gpu_mask',16,[C.c_uint64(m.data_ptr()),native.u(2),native.u(15)])
need((m==77).all(),'invalid mask capacity');bad+=1
orig=native.Linear.forward;ob=native.blend;oe=native.euler
def host_linear(self,x):return F.linear(x,self.weight)
def host_blend(a,b,wa,wb):return a*wa[:,None,None]+b*wb[:,None,None]
def host_euler(z,d,s,n):return (n/s)*z+(1-n/s)*d
def run(m,x,y,e,s):
 if m.arm=='standard':return F.cross_entropy(m.ar(x).transpose(1,2),y,reduction='none').mean()
 if m.arm=='loop':return F.cross_entropy(m.loop(x,e).transpose(1,2),y,reduction='none').mean()
 return m.diff_loss(x,y,s,e)
for arm,W,H,T in [('standard',32,64,32),('loop',32,64,32),('diffusion',32,64,32),('standard',12,24,32)]:
 m=Model(arm,W,H,T,16,222).cuda();ref=copy.deepcopy(m);x=torch.randint(0,256,(2,T),device='cuda');y=torch.randint(0,256,(2,T),device='cuda');e=torch.randn(2,T,W,device='cuda');s=torch.tensor([.3,1.2],device='cuda')
 loss=run(m,x,y,e,s);loss.backward();native.Linear.forward=host_linear;native.blend=host_blend;native.euler=host_euler
 try:lref=run(ref,x,y,e,s);lref.backward()
 finally:native.Linear.forward=orig;native.blend=ob;native.euler=oe
 errs=[]
 for (k,p),(kk,q) in zip(m.named_parameters(),ref.named_parameters()):
  need(k==kk and (p.grad is None)==(q.grad is None),'param scope')
  if p.grad is not None:errs.append(close(p.grad,q.grad,arm+' grad '+k,rtol=3e-4,atol=3e-5))
 rep[f'graph-{arm}-w{W}']={'loss_error':close(loss,lref,'loss'),'max_grad_abs':max(errs)}
 m.eval();xx=x.clone();xx[:,5:]=(xx[:,5:]+17)%256;ee=e.clone();ee[:,5:]+=2
 with torch.no_grad():
  if arm=='standard':o=m.ar(x);oo=m.ar(xx)
  elif arm=='loop':o=m.loop(x,e);oo=m.loop(xx,ee)
  else:o=m.sample_logits(x,e,16);oo=m.sample_logits(xx,ee,16)
 need(torch.equal(o[:,:5],oo[:,:5]),arm+' leakage')
# Physical GPU numerator implementation parity and malformed controls.
vals=torch.logspace(math.log10(.002),math.log10(80.),512,device='cuda',dtype=torch.float32);vals[0]=.002;vals[-1]=80.
raw=native.sigma_raw(vals);ref=torch.clamp(4+1/(vals*vals),max=64.)
rep['sigma-cap-max-abs']=close(raw,ref,'sigma cap',rtol=2e-6,atol=2e-6)
n=vals.numel();out=torch.full_like(vals,123.)
native.launch('db_gpu_sigma_cap',n,[native.ptr(vals),native.ptr(out),native.u(n),native.u(n-1),native.u(n)])
need((out==123.).all(),'malformed sigma size unchanged');bad+=1
badvals=torch.tensor([0.,-1.,float('nan'),float('inf'),81.],device='cuda');out=torch.full_like(badvals,123.)
native.launch('db_gpu_sigma_cap',5,[native.ptr(badvals),native.ptr(out),native.u(5),native.u(5),native.u(5)])
need((out==123.).all(),'invalid sigma unchanged');bad+=5
torch.cuda.synchronize();rep['bad_controls']=bad;rep['actual_device']=torch.cuda.get_device_name(0);print(json.dumps(rep,sort_keys=True))

