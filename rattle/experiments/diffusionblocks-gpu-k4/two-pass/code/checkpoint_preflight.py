"""One-step actual checkpoint save and deterministic recovery smoke on CUDA.
Off-node copy/restore is performed by reviewed SG transfer, not this program.
"""
import argparse,pathlib,os,hashlib,json,torch
import native
from model import Model
import torch.nn.functional as F
def need(x,m):
 if not x:raise RuntimeError(m)
def digest_state(m):
 h=hashlib.sha256()
 for k,v in sorted(m.state_dict().items()):
  h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
def train(m,opt,x,y,e,s):
 opt.zero_grad(set_to_none=True);l1,z2,s2=m.two_first(x,y,s,e);need(torch.isfinite(l1),'loss1');(l1*.5).backward();v1=l1.detach();del l1;l2=m.two_second(x,y,z2,s2);need(torch.isfinite(l2),'loss2');(l2*.5).backward();loss=(v1+l2.detach())*.5;torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();torch.cuda.synchronize();return float(loss.detach())
a=argparse.ArgumentParser();a.add_argument('--save');a.add_argument('--restore');args=a.parse_args();need(bool(args.save)!=bool(args.restore),'one action')
torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;native.load('db_kernels.ptx')
m=Model('diffusion',32,64,32,16,222).cuda();opt=torch.optim.AdamW(m.parameters(),lr=3e-4)
rng=torch.Generator().manual_seed(909)
x=torch.randint(0,256,(2,32),generator=rng).cuda();y=torch.randint(0,256,(2,32),generator=rng).cuda();e=torch.randn((2,32,32),generator=rng).cuda();s=torch.tensor([.3,1.2],device='cuda')
if args.save:
 loss=train(m,opt,x,y,e,s);state=digest_state(m);p=pathlib.Path(args.save)
 with p.open('xb') as out:torch.save({'schema':'db-checkpoint-v1','step':1,'model':m.state_dict(),'optimizer':opt.state_dict(),'state_sha256':state},out);out.flush();os.fsync(out.fileno())
 fd=os.open(p.parent,os.O_RDONLY|os.O_DIRECTORY);os.fsync(fd);os.close(fd)
else:
 p=pathlib.Path(args.restore);o=torch.load(p,map_location='cuda',weights_only=True);need(o['schema']=='db-checkpoint-v1' and o['step']==1,'schema')
 m.load_state_dict(o['model']);opt.load_state_dict(o['optimizer']);need(digest_state(m)==o['state_sha256'],'restore model digest')
 # Independent uninterrupted same deterministic first step and next-step match.
 ref=Model('diffusion',32,64,32,16,222).cuda();ropt=torch.optim.AdamW(ref.parameters(),lr=3e-4)
 train(ref,ropt,x,y,e,s);need(digest_state(ref)==digest_state(m),'step1 replay')
 l1=train(m,opt,x,y,e,s);l2=train(ref,ropt,x,y,e,s);need(l1==l2 and digest_state(m)==digest_state(ref),'step2 recovery')
print(json.dumps({'action':'save' if args.save else 'restore','sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size,'state_sha256':digest_state(m),'device':torch.cuda.get_device_name(0)},sort_keys=True))

