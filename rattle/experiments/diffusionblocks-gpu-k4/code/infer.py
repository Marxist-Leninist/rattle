"""New convenience CLI: safe tensor load, target-free tiny byte generation.
GPU only; no CPU fallback, no external retrieval or prompt transmission.
Training and GPU qualification receipts cover the underlying primitives;
this convenience CLI has syntax/metadata validation, not a new hardware run.
"""
import argparse, pathlib, os, math
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file
from model import Model
import native
def main():
 p=argparse.ArgumentParser();p.add_argument('--weights',required=True);p.add_argument('--prompt',required=True);p.add_argument('--new-bytes',type=int,default=64);p.add_argument('--noise-seed',type=int,default=9001);a=p.parse_args()
 if not 1<=a.new_bytes<=128 or not 0<len(a.prompt.encode('utf-8'))<=4096:raise ValueError('bounded input/generation')
 with safe_open(a.weights,framework='pt',device='cpu') as f:meta=f.metadata()
 if not meta or meta.get('experiment')!='rattle-diffusionblocks-gpu-k4' or meta.get('arm') not in {'standard','loop','diffusion','param'} or meta.get('seed') not in {'6201','6202','6203'}:raise ValueError('unknown checkpoint scope')
 label=meta['arm'];arm='standard' if label=='param' else label
 w,h=(20,51) if label=='param' else (32,64)
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
 native.load(pathlib.Path(__file__).resolve().parent/'db_kernels.ptx')
 m=Model(arm,w,h,32,4,int(meta['seed'])).cuda()
 m.load_state_dict(load_file(a.weights,device='cpu'),strict=True);m.eval()
 g=torch.Generator().manual_seed(a.noise_seed);buf=list(a.prompt.encode('utf-8'));out=[]
 with torch.no_grad():
  for _ in range(a.new_bytes):
   x=torch.tensor([buf[-32:]],dtype=torch.long,device='cuda')
   if arm=='standard':lp=F.log_softmax(m.ar(x),dim=-1)
   else:
    lps=[]
    for _ in range(4):
     e=torch.randn((1,x.shape[1],w),generator=g).cuda()
     logits=m.loop(x,e) if arm=='loop' else m.sample_logits(x,e,4)
     lps.append(F.log_softmax(logits,dim=-1))
    lp=torch.logsumexp(torch.stack(lps),dim=0)-math.log(4)
   b=int(lp[0,-1].argmax());out.append(b);buf.append(b)
 print(bytes(out).decode('utf-8',errors='replace'))
if __name__=='__main__':main()
