"""Actual W128 checkpoint CPU graph readback. Independent float64 analytic adjoints vs PyTorch CPU.
No claims about actual proprietary CUDA numerical implementation or whole-model theorem."""
import pathlib,sys,json,math,hashlib,random
import numpy as np
import torch
import torch.nn.functional as F
P=pathlib.Path('/mnt/geth-vol1/dot-w128-k32-recovery-20261225')
sys.path.insert(0,str(P))
import native_v2 as native
from model_v2 import ModelV2
torch.set_num_threads(1);torch.set_num_interop_threads(1)
# Same native-source graph, replace unavailable CUDA kernels only with transparent CPU reference.
native.Linear.forward=lambda self,x:F.linear(x,self.weight,getattr(self,"bias",None))
native.mask=lambda t:torch.tensor([[(k<t and k<=q) if q<t else ((k<t and k<=q-t) or k==q) for k in range(2*t)] for q in range(2*t)],dtype=torch.bool)
native.blend=lambda a,b,wa,wb:a*wa[:,None,None]+b*wb[:,None,None]
native.stable_edm_weight=lambda s,w_cap,sigma_data_sq:((s*s+sigma_data_sq)/(sigma_data_sq*s*s)).clamp(max=w_cap)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
stats={}
def compare(key,actual,expected):
 a=np.asarray(actual,dtype=np.float64);b=np.asarray(expected,dtype=np.float64)
 assert a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all(),key
 u=stats.setdefault(key,{'elements':0,'max_abs':0.,'err_sq':0.,'ref_sq':0.})
 u['elements']+=a.size;u['max_abs']=max(u['max_abs'],float(np.max(np.abs(a-b))))
 u['err_sq']+=float(np.sum((a-b)**2));u['ref_sq']+=float(np.sum(b*b))
def np64(x):return x.detach().cpu().double().numpy().copy()
real_softmax=torch.softmax;ln_records={};mut={'softmax_no_mask_wrong_elements':0,'layernorm_no_center_wrong_elements':0,'adamw_no_weight_decay_wrong_elements':0,'adamw_drop_grad_wrong_elements':0}
def softmax(a,dim=-1,*args,**kwargs):
 out=real_softmax(a,dim,*args,**kwargs)
 if a.ndim!=4:return out
 assert dim==-1
 x=np64(a);z=x-np.max(x,axis=-1,keepdims=True);e=np.exp(z);p=e/e.sum(axis=-1,keepdims=True)
 compare('attention_softmax_forward',np64(out),p)
 assert np.all(p[~np.isfinite(x)]==0)
 un=np.where(np.isfinite(x),x,0.);un=np.exp(un-un.max(-1,keepdims=True));un/=un.sum(-1,keepdims=True)
 mut['softmax_no_mask_wrong_elements']+=int(np.count_nonzero(np.abs(p-un)>1e-8))
 if out.requires_grad:
  grad={}
  out.register_hook(lambda g:(grad.update(go=np64(g)) or g))
  def input_grad(g):
   go=grad['go'];expected=p*(go-(go*p).sum(-1,keepdims=True))
   compare('attention_softmax_backward',np64(g),expected);return g
  a.register_hook(input_grad)
 return out
def lnfw(module,ins,out):
 x=np64(ins[0]);w=np64(module.weight);b=np64(module.bias);center=x-x.mean(-1,keepdims=True);iv=1/np.sqrt((center*center).mean(-1,keepdims=True)+module.eps)
 y=center*iv*w+b;compare('layernorm_forward',np64(out),y)
 bad=x/np.sqrt((x*x).mean(-1,keepdims=True)+module.eps)*w+b
 mut['layernorm_no_center_wrong_elements']+=int(np.count_nonzero(np.abs(y-bad)>1e-8))
 ln_records[id(module)]=(center,iv,w,x)
def lnbw(module,gi,go):
 c,iv,w,x=ln_records.pop(id(module));dy=np64(go[0]);dw=dy*w;zh=c*iv
 dx=iv*(dw-dw.mean(-1,keepdims=True)-zh*(dw*zh).mean(-1,keepdims=True))
 compare('layernorm_backward_dx',np64(gi[0]),dx)
 # retain actual parameter gradient comparisons via registered parameter hooks
 dims=tuple(range(dy.ndim-1));want_w=(dy*zh).sum(dims);want_b=dy.sum(dims)
 module._oracle_w=want_w;module._oracle_b=want_b
def adam_compare(m,opt):
 pre={}
 for g in opt.param_groups:
  for p in g['params']:
   if p.grad is None:continue
   s=opt.state[p];t=float(s['step'])+1;w=np64(p);grad=np64(p.grad);m0=np64(s['exp_avg']);v0=np64(s['exp_avg_sq'])
   b1,b2=g['betas'];lr=g['lr'];decay=g['weight_decay'];eps=g['eps']
   m1=b1*m0+(1-b1)*grad;v1=b2*v0+(1-b2)*grad*grad
   upd=lr*(m1/(1-b1**t))/(np.sqrt(v1/(1-b2**t))+eps)
   new=w*(1-lr*decay)-upd
   no_decay=w-upd;m_bad=b1*m0;v_bad=b2*v0;drop=w*(1-lr*decay)-lr*(m_bad/(1-b1**t))/(np.sqrt(v_bad/(1-b2**t))+eps)
   mut['adamw_no_weight_decay_wrong_elements']+=int(np.count_nonzero(np.abs(new-no_decay)>1e-10))
   mut['adamw_drop_grad_wrong_elements']+=int(np.count_nonzero(np.abs(new-drop)>1e-10))
   pre[p]=(m1,v1,new)
 opt.step()
 for p,(m1,v1,w) in pre.items():
  compare('adamw_first_moment',np64(opt.state[p]['exp_avg']),m1);compare('adamw_second_moment',np64(opt.state[p]['exp_avg_sq']),v1);compare('adamw_parameter_step',np64(p),w)
def run(arm,seed=6201):
 p=P/'results_w128'/f'w128-k32-{arm}-{seed}.final.pt';j=json.loads(p.with_name(p.name.replace('.final.pt','.json')).read_text());assert sha(p)==j['final_ckpt_sha256']
 c=torch.load(p,map_location='cpu',weights_only=True);m=ModelV2('standard' if arm=='standard' else 'diffusion',128,256,32,32,seed);m.load_state_dict(c['model'])
 opt=torch.optim.AdamW(m.parameters(),lr=.0003,weight_decay=.01);opt.load_state_dict(c['optimizer'])
 hooks=[]
 for mod in m.modules():
  if isinstance(mod,torch.nn.LayerNorm):hooks.extend([mod.register_forward_hook(lnfw),mod.register_full_backward_hook(lnbw)])
 # Actual heldout validation bytes were staged privately in exact prior dataset; sample raw source, not random logits.
 data=pathlib.Path('/mnt/geth-vol1/dot-sakana-subword-k32-20261225/source_data')
 raw=(data/'validation.bin').read_bytes();assert hashlib.sha256(raw).hexdigest()=='8ef749789ca0693435d20b3f81d5638c19edcebc5a68586dcf09bdf47ef9542f'
 man=json.loads((data/'manifest.json').read_bytes());docs=man['splits']['validation']['documents'];rng=random.Random(7711);xx=[];yy=[]
 for _ in range(2):
  ds=rng.choice([d for d in docs if d['length']>=33]);off=ds['offset']+rng.randrange(ds['length']-32);row=raw[off:off+33];xx.append(list(row[:-1]));yy.append(list(row[1:]))
 x=torch.tensor(xx);y=torch.tensor(yy)
 opt.zero_grad(set_to_none=True);torch.softmax=softmax
 if arm=='standard':
  h=m.clean(x)
  for blk in m.blocks:h=blk(h,m.ar_mask)
  logits=m.head(m.final(h));loss=F.cross_entropy(logits.reshape(-1,256),y.reshape(-1))
 else:
  eps=torch.randn((2,32,128),generator=torch.Generator().manual_seed(10831));sig=torch.tensor([.5,5.])
  loss=m.stable_diff_loss(x,y,sig,eps,snr_norm=True)
 loss.backward();torch.softmax=real_softmax
 for mod in m.modules():
  if isinstance(mod,torch.nn.LayerNorm):
   compare('layernorm_backward_dgamma',np64(mod.weight.grad),mod._oracle_w);compare('layernorm_backward_dbeta',np64(mod.bias.grad),mod._oracle_b)
 for hook in hooks:hook.remove()
 # Match trainer clip exactly only conceptually; use norm clip CPU and update on resulting gradients.
 torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
 adam_compare(m,opt)
 print(arm,sha(p),float(loss.detach()),flush=True)
 return {'arm':arm,'checkpoint_sha256':sha(p),'source_result_sha256':sha(p.with_name(p.name.replace('.final.pt','.json'))),'loss':float(loss.detach())}
rows=[run('standard'),run('diffusion_1pass_stable')]
for k,v in stats.items():v['relative_l2']=math.sqrt(v.pop('err_sq')/max(1e-300,v.pop('ref_sq')))
# Empirical parity threshold, not theorem. Exact scope reported.
assert all(x['relative_l2']<1e-4 for x in stats.values()),stats
assert all(x>0 for x in mut.values())
out={'source_sha256':sha(P/'model_v2.py'),'native_source_sha256':sha(P/'native_v2.py'),'actual_checkpoint_rows':rows,'qualified_cpu_graph_reference':True,'statistics':stats,'mutant_counterexamples':mut,'scope':'Actual CPU replay with CPU substitutes for CUDA-native linear/blend/mask and optimization; independent float64 analytic operations vs actual PyTorch CPU. Does not establish actual GPU FP32 bit equivalence, proprietary driver, compiler or complete model theorem.'}
pathlib.Path('/mnt/geth-vol1/dot-w128-repair-confirm-20261225/actual_graph_cpu_receipt.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
print(json.dumps(out),flush=True)

