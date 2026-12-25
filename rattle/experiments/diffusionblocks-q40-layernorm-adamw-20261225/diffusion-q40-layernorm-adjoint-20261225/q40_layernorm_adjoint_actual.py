"""Actual W128 Q24/Q31 LayerNorm forward and exact-rational Q40 surrogate adjoint CPU replay.
Not derivative of integer quantization floors; no Rattle/GPU execution."""
import pathlib,sys,json,hashlib,random,math,decimal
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
XQ=1<<24;ZQ=1<<31;Y=1<<40
with decimal.localcontext() as con:
 con.prec=80;SQ=int((decimal.Decimal(100000).sqrt()*XQ).to_integral_value(rounding=decimal.ROUND_HALF_EVEN))
def trunc(a,b):return (abs(a)//b)*(-1 if a<0 else 1)
stats={'rows':0,'entries':0,'max_input_abs':0.,'max_incoming_grad_abs':0.,'max_surrogate_adj_error_vs_float64':0.,'max_dgamma_error_vs_float64':0.,'max_dbeta_error_vs_float64':0.,'wrong_missing_center_entries':0,'wrong_missing_covariance_entries':0,'whole_model':[]}
class FixedLN(torch.autograd.Function):
 @staticmethod
 def forward(ctx,a,w,b):
  x=a.detach().double().numpy();n=x.shape[-1];assert n==128 and np.max(np.abs(x))<128
  rows=x.reshape(-1,n);zint=[];roots=[]
  for row in rows:
   q=list(map(int,np.rint(row*XQ)));S=sum(q);U=sum(v*v for v in q);V=n*U-S*S;assert V>=0
   D=100000*V+n*n*XQ*XQ;assert 0<D<1<<128;r=math.isqrt(D);assert r*r<=D<(r+1)*(r+1);roots.append(r)
   zint.append([trunc((n*v-S)*SQ*ZQ,r*XQ) for v in q])
  z=np.asarray(zint,dtype=np.int64);ctx.z=z;ctx.roots=roots;ctx.shape=x.shape;ctx.w=w.detach().double().numpy().copy()
  stats['max_input_abs']=max(stats['max_input_abs'],float(np.abs(x).max()))
  out=torch.from_numpy((z.astype(np.float64)/ZQ).reshape(x.shape).astype(np.float32))
  return out*w+b
 @staticmethod
 def backward(ctx,dy):
  shape=ctx.shape;n=shape[-1];go=dy.detach().double().numpy().reshape(-1,n);grad=go*ctx.w;dx=np.zeros_like(go)
  dw_num=[0]*n;db_num=[0]*n;dwref=np.zeros(n);dbref=np.zeros(n)
  for i,(gg,dyrow,zz,root) in enumerate(zip(grad,go,ctx.z,ctx.roots)):
   g=list(map(int,np.rint(gg*Y)));z=list(map(int,zz));dyy=list(map(int,np.rint(dyrow*Y)))
   assert all(abs(q)<1<<48 for q in g+dyy)
   A=sum(g);B=sum(a*b for a,b in zip(g,z));den=n*ZQ*ZQ
   N=[(n*a-A)*ZQ*ZQ-b*B for a,b in zip(g,z)]
   assert all(abs(v)<1<<128 for v in N)
   center=[trunc(v,den) for v in N];q=[trunc(v*n*SQ,root) for v in center];dx[i]=np.asarray(q,dtype=np.float64)/Y
   zf=np.asarray(z,dtype=np.float64)/ZQ;gf=np.asarray(g,dtype=np.float64)/Y;inv=n*SQ/root
   exact=inv*(gf-gf.mean()-zf*(gf*zf).mean());err=np.abs(exact-dx[i])
   stats['max_surrogate_adj_error_vs_float64']=max(stats['max_surrogate_adj_error_vs_float64'],float(err.max()))
   stats['wrong_missing_center_entries']+=int(np.count_nonzero(np.abs(inv*(gf-zf*(gf*zf).mean())-exact)>1e-15))
   stats['wrong_missing_covariance_entries']+=int(np.count_nonzero(np.abs(inv*(gf-gf.mean())-exact)>1e-15))
   stats['max_incoming_grad_abs']=max(stats['max_incoming_grad_abs'],float(np.abs(gg).max()))
   for k in range(n):dw_num[k]+=dyy[k]*z[k];db_num[k]+=dyy[k]
   dwref+=np.asarray(dyy,dtype=np.float64)/Y*zf;dbref+=np.asarray(dyy,dtype=np.float64)/Y
   stats['rows']+=1;stats['entries']+=n
  dw=np.asarray(dw_num,dtype=np.float64)/(Y*ZQ);db=np.asarray(db_num,dtype=np.float64)/Y
  stats['max_dgamma_error_vs_float64']=max(stats['max_dgamma_error_vs_float64'],float(np.abs(dw-dwref).max()))
  stats['max_dbeta_error_vs_float64']=max(stats['max_dbeta_error_vs_float64'],float(np.abs(db-dbref).max()))
  return torch.from_numpy(dx.reshape(shape).astype(np.float32)),torch.from_numpy(dw.astype(np.float32)),torch.from_numpy(db.astype(np.float32))
real_ln=F.layer_norm
def fixed(a,normalized_shape,weight=None,bias=None,eps=1e-5):
 assert tuple(normalized_shape)==(128,) and eps==1e-5
 return FixedLN.apply(a,weight,bias)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
data=pathlib.Path('/mnt/geth-vol1/dot-sakana-subword-k32-20261225/source_data');raw=(data/'validation.bin').read_bytes();assert hashlib.sha256(raw).hexdigest()=='8ef749789ca0693435d20b3f81d5638c19edcebc5a68586dcf09bdf47ef9542f'
man=json.loads((data/'manifest.json').read_bytes());docs=[d for d in man['splits']['validation']['documents'] if d['length']>=33];r=random.Random(7711);xx=[];yy=[]
for _ in range(2):
 d=r.choice(docs);off=d['offset']+r.randrange(d['length']-32);row=raw[off:off+33];xx.append(list(row[:-1]));yy.append(list(row[1:]))
x=torch.tensor(xx);y=torch.tensor(yy)
for arm in ('standard','diffusion_1pass_stable'):
 cp=P/'results_w128'/f'w128-k32-{arm}-6201.final.pt';j=json.loads(cp.with_name(cp.name.replace('.final.pt','.json')).read_text());assert sha(cp)==j['final_ckpt_sha256']
 c=torch.load(cp,map_location='cpu',weights_only=True)
 def run(candidate):
  m=ModelV2('standard' if arm=='standard' else 'diffusion',128,256,32,32,6201);m.load_state_dict(c['model']);F.layer_norm=fixed if candidate else real_ln
  if arm=='standard':
   h=m.clean(x)
   for blk in m.blocks:h=blk(h,m.ar_mask)
   logits=m.head(m.final(h));loss=F.cross_entropy(logits.reshape(-1,256),y.reshape(-1))
  else:
   eps=torch.randn((2,32,128),generator=torch.Generator().manual_seed(10831));sig=torch.tensor([.5,5.]);loss=m.stable_diff_loss(x,y,sig,eps,snr_norm=True)
  loss.backward();F.layer_norm=real_ln;return float(loss.detach()),{k:v.grad.detach().clone() for k,v in m.named_parameters() if v.grad is not None}
 a,ga=run(False);b,gb=run(True);assert ga.keys()==gb.keys()
 err=sum(float((ga[k].double()-gb[k].double()).square().sum()) for k in ga);ref=sum(float(ga[k].double().square().sum()) for k in ga);rel=math.sqrt(err/ref);mx=max(float((ga[k]-gb[k]).abs().max()) for k in ga)
 assert rel<1e-3
 rec={'arm':arm,'checkpoint_sha256':sha(cp),'loss_original':a,'loss_fixed':b,'parameter_gradient_elements':sum(v.numel() for v in ga.values()),'gradient_rel_l2':rel,'max_gradient_abs_error':mx};stats['whole_model'].append(rec);print(rec,flush=True)
assert stats['wrong_missing_center_entries']>0 and stats['wrong_missing_covariance_entries']>0
stats['scope']='Actual recovered CPU W128 graph, Q24/Q31 forward approximation and Q40 exact rational two-stage quotient surrogate adjoint, gamma/beta reductions. Not derivative of integer floors or actual GPU/Rattle theorem. No deployment.'
stats['source_model_sha256']=sha(P/'model_v2.py');stats['source_native_sha256']=sha(P/'native_v2.py')
pathlib.Path('/mnt/geth-vol1/dot-w128-repair-confirm-20261225/q40_layernorm_adjoint_actual_receipt.json').write_text(json.dumps(stats,indent=2,sort_keys=True)+'\n');print(json.dumps(stats),flush=True)

