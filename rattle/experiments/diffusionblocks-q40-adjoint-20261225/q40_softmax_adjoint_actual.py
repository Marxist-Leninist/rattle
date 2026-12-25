"""Actual W128 graph with Q31 mass softmax and exact-rational Q40 surrogate adjoint.
Backward is a surrogate for underlying continuous normalized mass, NOT derivative of discrete floors."""
import pathlib,sys,json,hashlib,random,math
import numpy as np
import torch
import torch.nn.functional as F
P=pathlib.Path('/mnt/geth-vol1/dot-w128-k32-recovery-20261225');sys.path.insert(0,str(P))
import native_v2 as native
from model_v2 import ModelV2
native.Linear.forward=lambda self,x:F.linear(x,self.weight,getattr(self,'bias',None))
native.mask=lambda t:torch.tensor([[(k<t and k<=q) if q<t else ((k<t and k<=q-t) or k==q) for k in range(2*t)] for q in range(2*t)],dtype=torch.bool)
native.blend=lambda a,b,wa,wb:a*wa[:,None,None]+b*wb[:,None,None]
native.stable_edm_weight=lambda s,w_cap,sigma_data_sq:((s*s+sigma_data_sq)/(sigma_data_sq*s*s)).clamp(max=w_cap)
torch.set_num_threads(1);torch.set_num_interop_threads(1)
Q=1<<31;G=1<<24;Y=1<<40;BIAS=1<<48;MAXGRAD=(1<<49)-1
stats={'rows':0,'entries':0,'zero_masked':0,'zero_tail':0,'max_incoming_grad_abs':0.,'max_adjoint_exact_ratio_error':0.,'max_row_true_numerator_imbalance':0,'max_quotient_row_sum_abs':0.,'wrong_missing_dot_elements':0,'whole_model':[]}
def masses(a):
 x=a.detach().double().numpy();finite=np.isfinite(x);gap=x.max(-1,keepdims=True)-x
 valid=finite&(gap<=16);g=np.rint(np.where(valid,gap,0)*G).astype(np.uint64)
 y=g*8;t=np.full(g.shape,Q,dtype=np.uint64);s=np.full(g.shape,Q,dtype=np.int64)
 for k in range(1,13):
  t=(t*y)//(Q*k);s+=(-1 if k%2 else 1)*t.astype(np.int64)
 assert s.min()>=0 and s.max()<=Q
 s=s.astype(np.uint64)
 for k in range(4):s=s*s//Q
 w=np.where(valid,s,0);z=w.sum(-1,keepdims=True,dtype=np.uint64);assert z.min()>=Q
 return w,z,finite
class Q31Softmax(torch.autograd.Function):
 @staticmethod
 def forward(ctx,a):
  w,z,finite=masses(a);ctx.w=w;ctx.z=z;ctx.finite=finite
  q=(w*Q//z).astype(np.float64)/Q
  return torch.from_numpy(q.astype(np.float32))
 @staticmethod
 def backward(ctx,dy):
  go=dy.detach().double().numpy();shape=go.shape;n=shape[-1];W=ctx.w.reshape(-1,n);Z=ctx.z.reshape(-1);GO=go.reshape(-1,n);F=ctx.finite.reshape(-1,n)
  out=np.zeros_like(GO)
  for i,(ww,zz,gg,ff) in enumerate(zip(W,Z,GO,F)):
   w=list(map(int,ww));z=int(zz);q=list(map(int,np.rint(gg*Y)));o=[v+BIAS for v in q]
   assert z==sum(w) and all(0<=v<=MAXGRAD for v in o)
   S=sum(a*b for a,b in zip(w,o));assert S<=z*MAXGRAD
   nums=[a*(z*b-S) for a,b in zip(w,o)]
   assert sum(nums)==0
   den=z*z
   ds=[(abs(v)//den)*(-1 if v<0 else 1)/Y for v in nums];out[i]=ds
   p=np.asarray(w,dtype=np.float64)/z;gq=np.asarray(q,dtype=np.float64)/Y
   exact=p*(gq-np.sum(p*gq));err=np.abs(np.asarray(ds)-exact)
   stats['max_adjoint_exact_ratio_error']=max(stats['max_adjoint_exact_ratio_error'],float(err.max()))
   stats['max_quotient_row_sum_abs']=max(stats['max_quotient_row_sum_abs'],abs(sum(ds)))
   stats['max_incoming_grad_abs']=max(stats['max_incoming_grad_abs'],float(np.abs(gg).max()))
   stats['wrong_missing_dot_elements']+=int(np.count_nonzero(np.abs(p*gq-exact)>1e-15))
   stats['zero_masked']+=int((~ff).sum());stats['zero_tail']+=int((ff&(ww==0)).sum())
   assert np.all(np.asarray(ds)[~ff]==0)
   stats['rows']+=1;stats['entries']+=n
  return torch.from_numpy(out.reshape(shape).astype(np.float32))
def qsoft(a,dim=-1,*args,**kwargs):
 return Q31Softmax.apply(a) if a.ndim==4 and dim==-1 else realsoft(a,dim,*args,**kwargs)
realsoft=torch.softmax
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
data=pathlib.Path('/mnt/geth-vol1/dot-sakana-subword-k32-20261225/source_data');raw=(data/'validation.bin').read_bytes();assert hashlib.sha256(raw).hexdigest()=='8ef749789ca0693435d20b3f81d5638c19edcebc5a68586dcf09bdf47ef9542f'
man=json.loads((data/'manifest.json').read_bytes());docs=[d for d in man['splits']['validation']['documents'] if d['length']>=33];r=random.Random(7711);xx=[];yy=[]
for _ in range(2):
 d=r.choice(docs);off=d['offset']+r.randrange(d['length']-32);row=raw[off:off+33];xx.append(list(row[:-1]));yy.append(list(row[1:]))
x=torch.tensor(xx);y=torch.tensor(yy)
for arm in ('standard','diffusion_1pass_stable'):
 cp=P/'results_w128'/f'w128-k32-{arm}-6201.final.pt';j=json.loads(cp.with_name(cp.name.replace('.final.pt','.json')).read_text());assert sha(cp)==j['final_ckpt_sha256']
 c=torch.load(cp,map_location='cpu',weights_only=True)
 def model_run(candidate):
  m=ModelV2('standard' if arm=='standard' else 'diffusion',128,256,32,32,6201);m.load_state_dict(c['model'])
  torch.softmax=qsoft if candidate else realsoft
  if arm=='standard':
   h=m.clean(x)
   for blk in m.blocks:h=blk(h,m.ar_mask)
   logits=m.head(m.final(h));loss=F.cross_entropy(logits.reshape(-1,256),y.reshape(-1))
  else:
   eps=torch.randn((2,32,128),generator=torch.Generator().manual_seed(10831));sig=torch.tensor([.5,5.]);loss=m.stable_diff_loss(x,y,sig,eps,snr_norm=True)
  loss.backward();torch.softmax=realsoft;return float(loss.detach()),{k:v.grad.detach().clone() for k,v in m.named_parameters() if v.grad is not None}
 a,ga=model_run(False);b,gb=model_run(True);assert ga.keys()==gb.keys()
 err=sum(float((ga[k].double()-gb[k].double()).square().sum()) for k in ga);ref=sum(float(ga[k].double().square().sum()) for k in ga);rel=math.sqrt(err/ref)
 mx=max(float((ga[k]-gb[k]).abs().max()) for k in ga);count=sum(x.numel() for x in ga.values())
 assert rel<1e-3
 rec={'arm':arm,'checkpoint_sha256':sha(cp),'loss_original':a,'loss_q31_q40':b,'parameter_gradient_elements':count,'gradient_rel_l2':rel,'max_gradient_abs_error':mx};stats['whole_model'].append(rec);print(rec,flush=True)
assert stats['wrong_missing_dot_elements']>0 and stats['max_adjoint_exact_ratio_error']<=1/Y+1e-14
stats['scope']='Actual recovered CPU W128 graph and validation bytes. Q31 forward mass approximation, exact rational Q40 surrogate adjoint of continuous probabilities, not derivative of quantized floors. No GPU or Rattle theorem yet, no replacement deployed.'
stats['source_model_sha256']=sha(P/'model_v2.py');stats['source_native_sha256']=sha(P/'native_v2.py')
pathlib.Path('/mnt/geth-vol1/dot-w128-repair-confirm-20261225/q40_softmax_adjoint_actual_receipt.json').write_text(json.dumps(stats,indent=2,sort_keys=True)+'\n');print(json.dumps(stats),flush=True)

