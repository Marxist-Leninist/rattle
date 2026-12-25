"""Actual recovered W128 attention graph CPU replay with Q31 approximation candidate.
No Rattle GPU execution or exact-output claim."""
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
torch.set_num_threads(1);torch.set_num_interop_threads(1)
Q=1<<31;G=1<<24;MAX=16*G
exp_bound=16*(22/Q+1/math.factorial(13))+15/Q
delta=max(exp_bound+1/(2*G),math.exp(-16))
real_softmax=torch.softmax
stats={'attention_entries':0,'rows':0,'max_l1':0.,'max_abs':0.,'masked_zero_entries':0,'tails_zero_entries':0,'whole_logits':[]}
def q31_softmax(a,dim=-1,*args,**kwargs):
 actual=real_softmax(a,dim,*args,**kwargs)
 if a.ndim!=4:return actual
 assert dim==-1
 x=a.detach().double().numpy();finite=np.isfinite(x);gap=x.max(-1,keepdims=True)-x
 valid=finite&(gap<=16);g=np.rint(np.where(valid,gap,0)*G).astype(np.uint64)
 y=g*8;t=np.full(g.shape,Q,dtype=np.uint64);s=np.full(g.shape,Q,dtype=np.int64)
 for k in range(1,13):
  t=(t*y)//(Q*k);s+=(-1 if k%2 else 1)*t.astype(np.int64)
 assert s.min()>=0 and s.max()<=Q
 s=s.astype(np.uint64)
 for k in range(4):s=s*s//Q
 w=np.where(valid,s,0);z=w.sum(-1,keepdims=True,dtype=np.uint64);assert z.min()>=Q
 q=(w*Q//z).astype(np.float64)/Q
 ap=actual.detach().double().numpy();err=np.abs(q-ap)
 assert np.all(q[~finite]==0)
 # Bound is for exact normalized real exp; FP32 Torch error is an extra measured residual.
 assert err.sum(-1).max()<=2*x.shape[-1]*delta+x.shape[-1]/Q+2e-6
 stats['attention_entries']+=q.size;stats['rows']+=int(np.prod(q.shape[:-1]))
 stats['max_l1']=max(stats['max_l1'],float(err.sum(-1).max()));stats['max_abs']=max(stats['max_abs'],float(err.max()))
 stats['masked_zero_entries']+=int((~finite).sum());stats['tails_zero_entries']+=int((finite&~valid).sum())
 return torch.from_numpy(q.astype(np.float32))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
data=pathlib.Path('/mnt/geth-vol1/dot-sakana-subword-k32-20261225/source_data');raw=(data/'validation.bin').read_bytes()
assert hashlib.sha256(raw).hexdigest()=='8ef749789ca0693435d20b3f81d5638c19edcebc5a68586dcf09bdf47ef9542f'
man=json.loads((data/'manifest.json').read_bytes());docs=[d for d in man['splits']['validation']['documents'] if d['length']>=33];r=random.Random(7711);xx=[];yy=[]
for _ in range(2):
 d=r.choice(docs);off=d['offset']+r.randrange(d['length']-32);row=raw[off:off+33];xx.append(list(row[:-1]));yy.append(list(row[1:]))
x=torch.tensor(xx);yt=torch.tensor(yy)
for arm in ('standard','diffusion_1pass_stable'):
 cp=P/'results_w128'/f'w128-k32-{arm}-6201.final.pt';j=json.loads(cp.with_name(cp.name.replace('.final.pt','.json')).read_text());assert sha(cp)==j['final_ckpt_sha256']
 c=torch.load(cp,map_location='cpu',weights_only=True);m=ModelV2('standard' if arm=='standard' else 'diffusion',128,256,32,32,6201);m.load_state_dict(c['model']);m.eval()
 eps=torch.randn((2,32,128),generator=torch.Generator().manual_seed(10831));sig=torch.tensor([.5,5.])
 def full():
  if arm=='standard':
   h=m.clean(x)
   for b in m.blocks:h=b(h,m.ar_mask)
   return m.head(m.final(h))
  return m.head(m.denoise(x,eps*sig[:,None,None],sig))
 with torch.no_grad():
  a=full();torch.softmax=q31_softmax;b=full();torch.softmax=real_softmax
  ce1=float(F.cross_entropy(a.reshape(-1,256),yt.reshape(-1)));ce2=float(F.cross_entropy(b.reshape(-1,256),yt.reshape(-1)))
  stats['whole_logits'].append({'arm':arm,'checkpoint_sha256':sha(cp),'max_abs':float((a-b).abs().max()),'relative_l2':float((a-b).norm()/a.norm()),'argmax_mismatches':int((a.argmax(-1)!=b.argmax(-1)).sum()),'ce_original':ce1,'ce_q31':ce2})
 print(arm,stats['whole_logits'][-1],flush=True)
stats['scope']='CPU graph replay actual recovered weights and real validation bytes; Q31 candidate only, no gradient/CUDA/Rattle theorem, no deployed substitution.'
stats['source_model_sha256']=sha(P/'model_v2.py');stats['source_native_sha256']=sha(P/'native_v2.py')
pathlib.Path('/mnt/geth-vol1/dot-w128-repair-confirm-20261225/q31_actual_graph_receipt.json').write_text(json.dumps(stats,indent=2,sort_keys=True)+'\n')
print(json.dumps(stats),flush=True)

