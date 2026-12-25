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

# Two local passes: sequential half-weight backwards, fixed detached transition.
m=Model('diffusion',32,64,32,16,333).cuda();ref=copy.deepcopy(m);mut=copy.deepcopy(m)
x=torch.randint(0,256,(2,32),device='cuda');y=torch.randint(0,256,(2,32),device='cuda');e=torch.randn(2,32,32,device='cuda');s=torch.tensor([.3,1.2],device='cuda')
inv={'fwd':0,'bwd':0}
def hf(*args):inv['fwd']+=1
def hb(*args):inv['bwd']+=1
h1=m.blocks[0].register_forward_hook(hf);h2=m.blocks[0].register_full_backward_hook(hb)
l1,z2,s2=m.two_first(x,y,s,e);need(not z2.requires_grad and z2.grad_fn is None,'detach true');(.5*l1).backward();v1=l1.detach();del l1
l2=m.two_second(x,y,z2,s2);(.5*l2).backward();lm=(v1+l2.detach())*.5;need(inv=={'fwd':2,'bwd':2},'exact calls')
h1.remove();h2.remove()
def stock(m,attached):
 z=m.codebook[y]+s[:,None,None]*e;d=m.denoise(x,z,s)
 ce=F.cross_entropy(m.head(d).transpose(1,2),y,reduction='none').mean(1);l1=((s*s+.25)/((s*.5)**2)*ce).mean()
 ns=torch.maximum(s*.5,torch.full_like(s,.002));a=ns/s
 zz=a[:,None,None]*z+(1-a[:,None,None])*(d if attached else d.detach())
 if not attached:zz=zz.detach()
 d2=m.denoise(x,zz,ns);ce2=F.cross_entropy(m.head(d2).transpose(1,2),y,reduction='none').mean(1);l2=((ns*ns+.25)/((ns*.5)**2)*ce2).mean()
 return .5*(l1+l2)
native.Linear.forward=host_linear;native.blend=host_blend;native.euler=host_euler
try:
 lr=stock(ref,False);lr.backward();la=stock(mut,True);la.backward()
finally:native.Linear.forward=orig;native.blend=ob;native.euler=oe
errs=[];wrong=[]
for (k,p),(kk,r),(km,u) in zip(m.named_parameters(),ref.named_parameters(),mut.named_parameters()):
 need(k==kk==km,'param match');errs.append(close(p.grad,r.grad,'two local grad '+k,rtol=3e-4,atol=3e-5));wrong.append(float((r.grad-u.grad).abs().max()))
need(max(wrong)>1e-5,'attached mutant distinguishable')
rep['two-pass-detach']={'loss_error':close(lm,lr,'two-pass loss'),'mutant_forward_loss_error':close(lr,la,'same mutant forward'),'max_grad_abs':max(errs),'attached_mutant_gradient_difference':max(wrong),'training_calls':inv}
torch.cuda.synchronize();rep['bad_controls']=bad;rep['actual_device']=torch.cuda.get_device_name(0);print(json.dumps(rep,sort_keys=True))

