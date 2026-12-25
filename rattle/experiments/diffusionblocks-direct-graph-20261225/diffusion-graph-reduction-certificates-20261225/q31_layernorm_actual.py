"""Exact Q24 signed integer row variance + integer sqrt-based Q31 LayerNorm candidate.
Independent actual W128 CPU graph comparison, no CUDA/Rattle execution or deployment."""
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
torch.set_num_threads(1);torch.set_num_interop_threads(1)
XQ=1<<24;NQ=1<<31
with decimal.localcontext() as con:
 con.prec=80;SQ=int((decimal.Decimal(100000).sqrt()*XQ).to_integral_value(rounding=decimal.ROUND_HALF_EVEN))
real_ln=F.layer_norm
stats={'rows':0,'entries':0,'max_input_abs':0.,'max_abs':0.,'max_analytic_normalized_error':0.,'max_normalized_abs':0.,'whole_logits':[],'sqrt100000_q24':SQ}
def q31_ln(a,normalized_shape,weight=None,bias=None,eps=1e-5):
 actual=real_ln(a,normalized_shape,weight,bias,eps)
 assert normalized_shape==(128,) and eps==1e-5
 x=a.detach().double().numpy();n=x.shape[-1];assert np.isfinite(x).all() and np.max(np.abs(x))<128
 rows=x.reshape(-1,n);out=[]
 for row in rows:
  q=list(map(int,np.rint(row*XQ)));S=sum(q);U=sum(v*v for v in q)
  var_num=n*U-S*S;assert var_num>=0
  D=100000*var_num+n*n*XQ*XQ;assert 0<D<1<<128
  root=math.isqrt(D);assert root*root<=D<(root+1)*(root+1)
  norm=[]
  for v in q:
   d=n*v-S;num=abs(d)*SQ*NQ;den=root*XQ;value=(num//den)*(-1 if d<0 else 1);assert num<1<<128 and den<1<<128
   norm.append(value/NQ)
  norm=np.asarray(norm)
  zq=np.asarray(q)/XQ;center=zq-zq.mean();truth=center/np.sqrt(np.mean(center*center)+eps)
  stats['max_analytic_normalized_error']=max(stats['max_analytic_normalized_error'],float(np.max(np.abs(norm-truth))))
  stats['max_normalized_abs']=max(stats['max_normalized_abs'],float(np.max(np.abs(norm))))
  out.append(norm)
 b=torch.from_numpy(np.asarray(out).reshape(x.shape).astype(np.float32))
 if weight is not None:b=b*weight
 if bias is not None:b=b+bias
 e=(b-actual).detach().abs()
 stats['rows']+=len(rows);stats['entries']+=x.size;stats['max_input_abs']=max(stats['max_input_abs'],float(np.max(np.abs(x))));stats['max_abs']=max(stats['max_abs'],float(e.max()))
 return b
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
data=pathlib.Path('/mnt/geth-vol1/dot-sakana-subword-k32-20261225/source_data');raw=(data/'validation.bin').read_bytes()
assert hashlib.sha256(raw).hexdigest()=='8ef749789ca0693435d20b3f81d5638c19edcebc5a68586dcf09bdf47ef9542f'
man=json.loads((data/'manifest.json').read_bytes());docs=[d for d in man['splits']['validation']['documents'] if d['length']>=33];r=random.Random(7711);xx=[];yy=[]
for _ in range(2):
 d=r.choice(docs);off=d['offset']+r.randrange(d['length']-32);row=raw[off:off+33];xx.append(list(row[:-1]));yy.append(list(row[1:]))
x=torch.tensor(xx);yt=torch.tensor(yy)
for arm in ('standard','diffusion_1pass_stable'):
 cp=P/'results_w128'/f'w128-k32-{arm}-6201.final.pt';j=json.loads(cp.with_name(cp.name.replace('.final.pt','.json')).read_text());assert sha(cp)==j['final_ckpt_sha256']
 ck=torch.load(cp,map_location='cpu',weights_only=True);m=ModelV2('standard' if arm=='standard' else 'diffusion',128,256,32,32,6201);m.load_state_dict(ck['model']);m.eval()
 eps=torch.randn((2,32,128),generator=torch.Generator().manual_seed(10831));sig=torch.tensor([.5,5.])
 def full():
  if arm=='standard':
   h=m.clean(x)
   for b in m.blocks:h=b(h,m.ar_mask)
   return m.head(m.final(h))
  return m.head(m.denoise(x,eps*sig[:,None,None],sig))
 with torch.no_grad():
  a=full();F.layer_norm=q31_ln;b=full();F.layer_norm=real_ln
  ce1=float(F.cross_entropy(a.reshape(-1,256),yt.reshape(-1)));ce2=float(F.cross_entropy(b.reshape(-1,256),yt.reshape(-1)))
  stats['whole_logits'].append({'arm':arm,'checkpoint_sha256':sha(cp),'max_abs':float((a-b).abs().max()),'relative_l2':float((a-b).norm()/a.norm()),'argmax_mismatches':int((a.argmax(-1)!=b.argmax(-1)).sum()),'ce_original':ce1,'ce_q31':ce2})
 print(arm,stats['whole_logits'][-1],flush=True)
stats['scope']='Actual recovered CPU graph weights/validation sample, Q24 input quantization and exact integer rational variance/root certificate, Q31 normalized values. Float32 affine operations, no GPU/gradient or Rattle theorem. Not bit-identical; no deployment.'
stats['source_model_sha256']=sha(P/'model_v2.py');stats['source_native_sha256']=sha(P/'native_v2.py')
pathlib.Path('/mnt/geth-vol1/dot-w128-repair-confirm-20261225/q31_layernorm_actual_receipt.json').write_text(json.dumps(stats,indent=2,sort_keys=True)+'\n');print(json.dumps(stats),flush=True)

