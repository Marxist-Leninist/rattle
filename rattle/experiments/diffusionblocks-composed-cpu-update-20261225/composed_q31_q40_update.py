"""Combined candidate Q31 softmax/LayerNorm + Q40 adjoints + fixed AdamW CPU one-step replay.
Actual recovered W128 native-source model, exact frozen data; no claim of fully proved GPU graph."""
import pathlib,sys,json,hashlib,random,math,types,copy
import numpy as np,torch
import torch.nn.functional as F
P=pathlib.Path('/mnt/geth-vol1/dot-w128-k32-recovery-20261225');D=pathlib.Path('/mnt/geth-vol1/dot-w128-repair-confirm-20261225')
sys.path.insert(0,str(P))
# Import only tested operation definitions, not their standalone repeated replay.
def defs(name,marker):
 s=(D/name).read_text();i=s.index(marker);ns={'__name__':'composition_component'};prefix=s[:i].replace('torch.set_num_threads(1);torch.set_num_interop_threads(1)','');exec(compile(prefix,str(D/name),'exec'),ns);return ns
torch.set_num_threads(1);torch.set_num_interop_threads(1)
soft=defs('q40_softmax_adjoint_actual.py','def sha(p):')
ln=defs('q40_layernorm_adjoint_actual.py','def sha(p):')
from model_v2 import ModelV2
import native_v2 as native
native.euler=lambda z,d,a,b:z*(b/a)+d*(1-b/a)
orig_soft=soft['realsoft'];orig_ln=ln['real_ln']
# Retain exact candidate optimizer function from already qualified stronger-domain oracle.
src=(D/'q40_adamw_actual.py').read_text();a=src.index('def fixed_update(');b=src.index('def adam_compare(',a);ns={'math':math};exec(compile(src[a:b],str(D/'q40_adamw_actual.py'),'exec'),ns);fixed_update=ns['fixed_update']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def relstat(a,b):
 errs=0.;refs=0.;mx=0.;n=0;diff=0
 for k in a:
  assert a[k].shape==b[k].shape
  aa=a[k].double();bb=b[k].double();e=(aa-bb).abs();errs+=float(e.square().sum());refs+=float(aa.square().sum());mx=max(mx,float(e.max()));n+=aa.numel()
  diff+=int((a[k]!=b[k]).sum())
 return {'elements':n,'relative_L2':math.sqrt(errs/max(refs,1e-300)),'max_abs':mx,'not_bit_identical_elements':diff}
data=pathlib.Path('/mnt/geth-vol1/dot-sakana-subword-k32-20261225/source_data');raw=(data/'validation.bin').read_bytes();assert hashlib.sha256(raw).hexdigest()=='8ef749789ca0693435d20b3f81d5638c19edcebc5a68586dcf09bdf47ef9542f'
man=json.loads((data/'manifest.json').read_bytes());docs=[d for d in man['splits']['validation']['documents'] if d['length']>=33];r=random.Random(7711);xx=[];yy=[]
for _ in range(2):
 d=r.choice(docs);off=d['offset']+r.randrange(d['length']-32);row=raw[off:off+33];xx.append(list(row[:-1]));yy.append(list(row[1:]))
x=torch.tensor(xx);y=torch.tensor(yy)
eps=torch.randn((2,32,128),generator=torch.Generator().manual_seed(10831));sig=torch.tensor([.5,5.])
def step_model(arm,ck,candidate):
 m=ModelV2('diffusion',128,256,32,32,6201);m.load_state_dict(ck['model']);opt=torch.optim.AdamW(m.parameters(),lr=.0003,weight_decay=.01);opt.load_state_dict(copy.deepcopy(ck['optimizer']))
 opt.zero_grad(set_to_none=True);torch.softmax=soft['qsoft'] if candidate else orig_soft;F.layer_norm=ln['fixed'] if candidate else orig_ln
 if arm=='diffusion_1pass_stable':
  loss=m.stable_diff_loss(x,y,sig,eps,snr_norm=True);loss.backward();loss_val=float(loss.detach())
 else:loss_val=m.detached_twopass_step(x,y,sig,eps,snr_norm=True,step_ratio=.5)
 torch.softmax=orig_soft;F.layer_norm=orig_ln
 grad={k:v.grad.detach().clone() for k,v in m.named_parameters() if v.grad is not None}
 norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
 if not candidate:opt.step()
 else:
  with torch.no_grad():
   for grp in opt.param_groups:
    for p in grp['params']:
     if p.grad is None:continue
     st=opt.state[p];t=float(st['step'])+1;w=p.detach().double().numpy().ravel();g=p.grad.detach().double().numpy().ravel();mm=st['exp_avg'].detach().double().numpy().ravel();v=st['exp_avg_sq'].detach().double().numpy().ravel()
     b1,b2=grp['betas'];lr=grp['lr'];decay=grp['weight_decay'];e=grp['eps'];assert (b1,b2,lr,decay,e)==(.9,.999,.0003,.01,1e-8)
     out=[fixed_update(a,b,c,d,t,b1,b2,lr,decay,e) for a,b,c,d in zip(w,mm,v,g)];assert all(q is not None for q in out)
     q=np.asarray(out,dtype=np.float64)
     p.copy_(torch.from_numpy(q[:,0].astype(np.float32).copy()).reshape(p.shape));st['exp_avg'].copy_(torch.from_numpy(q[:,1].astype(np.float32).copy()).reshape(p.shape));st['exp_avg_sq'].copy_(torch.from_numpy(q[:,2].astype(np.float32).copy()).reshape(p.shape));st['step'].add_(1)
 # Match source head cap CPU substitute, no actual CUDA arithmetic assertion.
 with torch.no_grad():
  wn=m.head.weight.norm()
  if float(wn)>10.:m.head.weight.mul_(10./wn)
 weights={k:v.detach().clone() for k,v in m.named_parameters()}
 moments={k+'/m':opt.state[v]['exp_avg'].detach().clone() for k,v in m.named_parameters() if v in opt.state}
 moments.update({k+'/v':opt.state[v]['exp_avg_sq'].detach().clone() for k,v in m.named_parameters() if v in opt.state})
 return loss_val,float(norm),grad,weights,moments
rows=[]
for arm in ('diffusion_1pass_stable','diffusion_2pass_stable'):
 cp=P/'results_w128'/f'w128-k32-{arm}-6201.final.pt';j=json.loads(cp.with_name(cp.name.replace('.final.pt','.json')).read_text());assert sha(cp)==j['final_ckpt_sha256'];ck=torch.load(cp,map_location='cpu',weights_only=True)
 a=step_model(arm,ck,False);b=step_model(arm,ck,True)
 rec={'arm':arm,'checkpoint_sha256':sha(cp),'loss_baseline':a[0],'loss_candidate':b[0],'clip_norm_baseline':a[1],'clip_norm_candidate':b[1],'all_parameter_gradients':relstat(a[2],b[2]),'all_updated_parameters':relstat(a[3],b[3]),'all_moment_states':relstat(a[4],b[4])}
 print('CONTROL',json.dumps(rec),flush=True); assert rec['all_parameter_gradients']['relative_L2']<1e-3 and rec['all_updated_parameters']['relative_L2']<1e-5 and rec['all_moment_states']['relative_L2']<1e-3
 rows.append(rec);print(json.dumps(rec),flush=True)
out={'rows':rows,'component_source_sha256':{f:sha(D/f) for f in ('q40_softmax_adjoint_actual.py','q40_layernorm_adjoint_actual.py','q40_adamw_actual.py')},'source_model_sha256':sha(P/'model_v2.py'),'source_native_sha256':sha(P/'native_v2.py'),'scope':'One full composed CPU update for each recovered W128 diffusion 1pass and detached2pass. Q31/Q40 surrogate forward/back and fixed-point optimizer, all parameter and moment states checked. Native GEMM/blend/euler/mask, clipping and affine/activation use transparent CPU substitutes; no complete GPU or whole-program theorem; no live deployment. Quantized surrogate not derivative of floors.'}
(D/'composed_q31_q40_update_receipt.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
print(json.dumps(out),flush=True)

