#!/usr/bin/env python3
import argparse,hashlib,json,math,os,pathlib,random,statistics,subprocess,time
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
P=pathlib.Path
def sha(p):return hashlib.sha256(P(p).read_bytes()).hexdigest()
class Block(nn.Module):
 def __init__(self,w,h,ff,hybrid):
    super().__init__(); self.h=h;self.hybrid=hybrid
    self.ln1=nn.LayerNorm(w);self.qkv=nn.Linear(w,3*w,bias=False);self.out=nn.Linear(w,w,bias=False)
    self.ln2=nn.LayerNorm(w);self.ff=nn.Sequential(nn.Linear(w,ff),nn.GELU(),nn.Linear(ff,w))
    if hybrid:self.decay=nn.Parameter(torch.linspace(-6,-3,h))
 def forward(self,x):
    b,t,w=x.shape; q,k,v=self.qkv(self.ln1(x)).reshape(b,t,3,self.h,w//self.h).permute(2,0,3,1,4)
    if self.hybrid:
      ix=torch.arange(t,device=x.device);age=ix[:,None]-ix[None,:]
      mask=(-F.softplus(self.decay)[:,None,None]*age.clamp_min(0)).masked_fill(age<0,float('-inf'))
      o=F.scaled_dot_product_attention(q,k,v,attn_mask=mask)
    else:o=F.scaled_dot_product_attention(q,k,v,is_causal=True)
    x=x+self.out(o.transpose(1,2).reshape(b,t,w));return x+self.ff(self.ln2(x))
class LM(nn.Module):
 def __init__(self,w,h,l,t,hybrid,ff_widths):
    super().__init__();self.hybrid=hybrid;self.emb=nn.Embedding(256,w);self.pos=nn.Embedding(t,w)
    self.offsets=tuple(1<<i for i in range((t-1).bit_length()))
    if hybrid:
      self.dyad_norm=nn.LayerNorm(w);self.dyad_gate=nn.Linear(w,w)
      self.dyad_w=nn.Parameter(torch.zeros(len(self.offsets),w))
    self.blocks=nn.ModuleList(Block(w,h,ff,hybrid) for ff in ff_widths)
    self.final=nn.LayerNorm(w)
 def forward(self,ids):
    t=ids.shape[1];x=self.emb(ids)+self.pos(torch.arange(t,device=ids.device))
    if self.hybrid:
      en=self.dyad_norm(x);mix=torch.zeros_like(en)
      for i,d in enumerate(self.offsets):
        if d<t:mix=mix+F.pad(en[:,:-d],(0,0,d,0))*self.dyad_w[i]
      x=x+torch.sigmoid(self.dyad_gate(en))*mix
    for b in self.blocks:x=b(x)
    return F.linear(self.final(x),self.emb.weight)
def configs(w,h,l,t):
 hybrid=[4*w]*l
 extra=w*w+3*w+(t-1).bit_length()*w+l*h
 whole=round(extra/(2*w+1)); plain=[4*w+whole//l+(i<whole%l) for i in range(l)]
 return plain,hybrid
def count(m):return sum(p.numel() for p in m.parameters())
def init(m,seed,layers):
    # GPT-style small initialization. Shared names get the same independent random stream.
    with torch.no_grad():
      for name,p in m.named_parameters():
        if name.endswith('decay') or name=='dyad_w':continue
        if p.ndim==1:
           if name.endswith('weight'):p.fill_(1.)
           else:p.zero_()
           continue
        g=torch.Generator(device='cpu')
        g.manual_seed(int.from_bytes(hashlib.sha256(f'{seed}:{name}'.encode()).digest()[:8],'little')%(2**63-1))
        std=.02/(math.sqrt(2*layers) if name.endswith('out.weight') or name.endswith('ff.2.weight') else 1.)
        p.normal_(0,std,generator=g)

class Data:
 def __init__(self,root,t,b):
    self.t=t;self.b=b;self.root=P(root);self.m=json.loads((self.root/'manifest.json').read_text());self.docs={};self.buf={}
    seen=set()
    for k,s in self.m['splits'].items():
      p=self.root/(k+'.bin');assert sha(p)==s['sha256'];self.buf[k]=np.memmap(p,dtype=np.uint8,mode='r')
      self.docs[k]=[]
      for q in s['documents']:
        assert q['sha256'] not in seen;seen.add(q['sha256'])
        if q['length']>t:self.docs[k].append((q['offset'],q['length']))
      assert self.docs[k]
 def batch(self,k,seed,step):
    r=random.Random(seed*10000019+step);docs=self.docs[k];rows=[]
    for j in range(self.b):
      lo,n=docs[r.randrange(len(docs))];o=lo+r.randrange(n-self.t);rows.append(self.buf[k][o:o+self.t+1])
    return torch.from_numpy(np.stack(rows).astype(np.int64))
def eval_loss(m,data,device,split,seed,batches):
    m.eval();vals=[]
    with torch.no_grad():
      for i in range(batches):
        z=data.batch(split,seed,i).to(device);vals.append(float(F.cross_entropy(m(z[:,:-1]).flatten(0,1),z[:,1:].flatten())))
    m.train();nll=statistics.mean(vals);return {'nats':nll,'byte_perplexity':math.exp(nll),'bits_per_byte':nll/math.log(2),'targets':batches*data.b*data.t}
def guard_gpu(a,startup=False,min_host_kib=8388608):
 if os.name=='nt':
    # Driver-process list must be checked by operator before launching; this monitors thermal/VRAM while running.
    cmd=['nvidia-smi.exe','--query-gpu=memory.used,memory.total,temperature.gpu','--format=csv,noheader,nounits'];opt={'creationflags':0x08000000}
 else:
    cmd=['nvidia-smi','--query-gpu=memory.used,memory.total,temperature.gpu','--format=csv,noheader,nounits'];opt={}
 x=subprocess.check_output(cmd,text=True,timeout=5,**opt).strip().splitlines();assert len(x)==1
 used,total,temp=map(int,x[0].split(','))
 assert temp<(65 if startup else 72) and used<total-512 and used<=a.gpu_budget_mib,(used,total,temp,a.gpu_budget_mib)
 if startup:assert used<=64,('not idle',used)
 apps=subprocess.check_output([cmd[0],'--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True,timeout=5,**opt)
 for row in apps.strip().splitlines():
    if not row.strip():continue
    pid,mem=[z.strip() for z in row.split(',')]
    # Only own CUDA process, or explicitly pre-verified inactive GUI with N/A memory.
    assert int(pid)==os.getpid() or (int(pid)==a.allow_gui_pid and mem=='[N/A]'),('foreign GPU process',pid)

 if os.name=='nt':
    import ctypes as C
    class M(C.Structure):_fields_=[('len',C.c_ulong),('load',C.c_ulong)]+[(k,C.c_ulonglong) for k in ('total','avail','ptotal','pavail','vtotal','vavail','ext')]
    q=M();q.len=C.sizeof(q);assert C.windll.kernel32.GlobalMemoryStatusEx(C.byref(q));free=q.avail//1024
 else:
    free=int(next(z for z in open('/proc/meminfo') if z.startswith('MemAvailable:')).split()[1])
 assert free>=min_host_kib,(free,min_host_kib)
def run(a,kind):
 device=torch.device(a.device);plain,hybrid=configs(a.width,a.heads,a.layers,a.context)
 torch.manual_seed(a.seed)
 model=LM(a.width,a.heads,a.layers,a.context,kind=='hybrid',hybrid if kind=='hybrid' else plain)
 # Match parameter budgets within 0.1%; no unused padding parameters.
 probe=LM(a.width,a.heads,a.layers,a.context,kind!='hybrid',plain if kind=='hybrid' else hybrid)
 params=count(model);other=count(probe);del probe
 assert abs(params-other)/max(params,other)<.001,(params,other)
 init(model,a.seed,a.layers);torch.manual_seed(a.seed);model.to(device)
 data=Data(a.data,a.context,a.batch)
 z=data.batch('train',a.seed,0).to(device)[:1,:-1]
 with torch.no_grad():
   model.eval();changed=z.clone();changed[:,a.context//2:]=(changed[:,a.context//2:]+77)%256
   assert torch.allclose(model(z)[:,:a.context//2],model(changed)[:,:a.context//2],rtol=1e-5,atol=1e-5),'future leakage';model.train()
 opt=torch.optim.AdamW(model.parameters(),lr=a.lr,betas=(.9,.95),weight_decay=.01)
 if device.type=='cuda':torch.cuda.reset_peak_memory_stats()
 initial=eval_loss(model,data,device,'validation',11117,a.eval_batches)
 start=time.monotonic();receipts=[];best=None
 out=P(a.out)/kind;out.mkdir(exist_ok=False,parents=True)
 for i in range(a.steps):
   if time.monotonic()-start>a.max_seconds:raise TimeoutError('self deadline')
   if device.type=='cuda' and i%8==0:guard_gpu(a)
   z=data.batch('train',a.seed,i).to(device)
   lr=a.lr*min(1.,(i+1)/max(1,a.warmup))* (.1+.9*.5*(1+math.cos(math.pi*max(0,i-a.warmup)/max(1,a.steps-a.warmup))))
   for g in opt.param_groups:g['lr']=lr
   opt.zero_grad(set_to_none=True);loss=F.cross_entropy(model(z[:,:-1]).flatten(0,1),z[:,1:].flatten());assert torch.isfinite(loss)
   loss.backward();norm=nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
   if (i+1)%a.eval_every==0 or i+1==a.steps:
      val=eval_loss(model,data,device,'validation',11117,a.eval_batches);row={'step':i+1,'train_nats':float(loss.detach()),'grad_norm':float(norm.detach()),'lr':lr,'validation':val};receipts.append(row);print(kind,row,flush=True)
      # Dev-only selection, heldout evaluated only after all training.
      if best is None or val['nats']<best:
       best=val['nats'];tmp=out/'best.tmp';torch.save({'model':model.state_dict(),'optim':opt.state_dict(),'step':i+1,'args':vars(a),'kind':kind},tmp);tmp.replace(out/'best.pt')
 if device.type=='cuda':torch.cuda.synchronize()
 elapsed=time.monotonic()-start;peak=torch.cuda.max_memory_allocated() if device.type=='cuda' else None
 ck=out/'best.pt';digest=sha(ck)
 # Reload actual saved parameters and optimizer state into fresh model and compare exact output/state.
 val_before=eval_loss(model,data,device,'validation',11117,a.eval_batches)
 del model,opt; state=torch.load(ck,map_location=device,weights_only=True)
 loaded=LM(a.width,a.heads,a.layers,a.context,kind=='hybrid',hybrid if kind=='hybrid' else plain).to(device);loaded.load_state_dict(state['model']);oo=torch.optim.AdamW(loaded.parameters());oo.load_state_dict(state['optim'])
 assert all(torch.equal(x,state['model'][k]) for k,x in loaded.state_dict().items())
 restored=oo.state_dict()
 for k,v in state['optim']['state'].items():
    for name,x in v.items():
       y=restored['state'][k][name];assert torch.equal(x,y) if isinstance(x,torch.Tensor) else x==y
 del state['model'],state['optim']
 
 val=eval_loss(loaded,data,device,'validation',11117,a.eval_batches);assert abs(val['nats']-best)<1e-6
 test=eval_loss(loaded,data,device,'test',11987,a.eval_batches)
 loaded.eval();prompt=b'The history of';ids=torch.tensor([list(prompt)],device=device)
 with torch.no_grad():
   for _ in range(64):
      pred=loaded(ids[:,-a.context:])[:,-1,:].argmax(-1,keepdim=True);ids=torch.cat((ids,pred),1)
 generated=bytes(ids[0].cpu().tolist()).decode('utf-8',errors='replace')
 result={'kind':kind,'device':str(device),'params':params,'matched_control_params':other,'steps':a.steps,'train_targets':a.steps*a.context*a.batch,'elapsed_s':elapsed,'peak_gpu_allocated':peak,'initial_validation':initial,'best_checkpoint_step':state['step'],'best_checkpoint_sha256':digest,'checkpoint_reload_exact':True,'best_validation':val,'heldout_test':test,'curve':receipts,'generation':generated}
 (out/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
def main():
 p=argparse.ArgumentParser()
 for name,val in [('width',256),('heads',4),('layers',6),('context',256),('batch',4),('steps',1024),('seed',62011),('eval-batches',16),('eval-every',128),('warmup',64),('max-seconds',1800)]:p.add_argument('--'+name,type=int,default=val)
 p.add_argument('--gpu-budget-mib',type=int,default=2048);p.add_argument('--allow-gui-pid',type=int,default=-1);p.add_argument('--lr',type=float,default=.0007);p.add_argument('--device',choices=['cpu','cuda'],required=True);p.add_argument('--data',required=True);p.add_argument('--out',required=True);p.add_argument('--kind',choices=['both','plain','hybrid'],default='both');a=p.parse_args()
 assert a.context>=32 and a.width%a.heads==0 and a.steps>0
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 if a.device=='cuda':
   guard_gpu(a,startup=True);assert torch.cuda.is_available() and torch.cuda.device_count()==1
 for k in ('plain','hybrid') if a.kind=='both' else (a.kind,):run(a,k)
if __name__=='__main__':main()
