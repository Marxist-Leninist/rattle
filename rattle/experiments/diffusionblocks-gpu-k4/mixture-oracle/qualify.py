"""Source-only qualification harness. Actual native .so required; optional physical GPU via explicit gate."""
import ctypes as C,hashlib,json,pathlib,math,torch,random,argparse,time
P=pathlib.Path(__file__).parent;A=C.c_void_p;U=C.c_uint64
def libcheck(path):
 lib=C.CDLL(str(path)); 
 for name in ('rattle_predict_mixture','rattle_rational4'):
  f=getattr(lib,name);f.argtypes=[A,A,U,U,U];f.restype=U
 return lib
def addr(z):assert z.is_contiguous() and z.device.type=='cpu';return A(z.data_ptr())
def cpu(lib,z):
 assert z.shape[0]==4 and z.shape[-1]==256 and z.dtype==torch.float32
 p=torch.empty((z.shape[1],256));assert lib.rattle_predict_mixture(addr(z),addr(p),z.shape[1],z.numel(),p.numel())==1
 return p
def ref(z):
 return torch.softmax(z.double(),dim=-1).mean(dim=0)
def check(z,p):
 q=ref(z);x=p.double()
 assert torch.isfinite(x).all() and (x>0).all()
 rel=((x-q).abs()/q).max().item();mass=(x.sum(-1)-1.).abs().max().item();err=(x-q).abs().max().item()
 assert rel<=3e-5 and mass<=3e-5 and err<=3e-5,(rel,mass,err)
 return {'relative':rel,'mass':mass,'max_abs':err,'words':p.numel()}
def calibration(p,targets):
 # Targets provided separately *after* inference. No labels used by operator.
 p=p.double();assert targets.shape==(p.shape[0],)
 pp=p[torch.arange(p.shape[0]),targets];conf,top=p.max(-1);correct=top==targets
 acc=correct.double().mean().item();nll=-pp.log().mean().item()
 brier=(p.square().sum(-1)-2*pp+1).mean().item();ece=0.
 for k in range(10):
  keep=(conf>=k/10)&(conf<((k+1)/10) if k!=9 else conf<=1.)
  if keep.any():ece+=keep.double().mean().item()*abs(conf[keep].mean().item()-correct[keep].double().mean().item())
 return dict(nll_nats=nll,brier=brier,ece10=ece,top1=acc)
def corpus_report(logit_draws,targets,run):
 # Inputs independently frozen from target-free actual model; explicit caller-provided data.
 assert logit_draws.shape[0]==4 and logit_draws.shape[-1]==256
 t=time.perf_counter();p=run(logit_draws);elapsed=time.perf_counter()-t
 q=ref(logit_draws);mean_logits=torch.softmax(logit_draws.double().mean(0),-1)
 single=torch.softmax(logit_draws[0].double(),-1)
 # Jensen NLL inequality for same sampled draws and target, not dominance over single draw.
 draw_logp=torch.log_softmax(logit_draws.double(),-1)[:,torch.arange(targets.numel()),targets]
 jensen=(-draw_logp.mean(0)+q[torch.arange(targets.numel()),targets].log()).min().item()
 assert jensen>=-1e-12
 return {'mixture':calibration(p,targets),'fp64_mixture':calibration(q,targets),'first_draw':calibration(single,targets),'mean_logits_different_rule':calibration(mean_logits,targets),'jensen_min_gap':jensen,'aggregation_seconds':elapsed}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--lib',required=True);ap.add_argument('--fixture');ap.add_argument('--out',required=True);a=ap.parse_args()
 torch.set_num_threads(1);lib=libcheck(a.lib);rs=[];g=torch.Generator().manual_seed(20261225)
 for rows in (1,2,7,32,128,512):
  for span in (0.,0.001,1.,8.,16.,31.99):
   z=torch.rand(4,rows,256,generator=g)*span;z[0]+=4.;z[1]-=6.;z[2]+=12.;z[3]-=4.
   rs.append(check(z,cpu(lib,z)))
 # Exact rational input distributions, integer multinomial counts Q=65536.
 rng=random.Random(6400);rq=[]
 for rows in (1,8,64):
  vals=[]
  for d in range(4):
   for r in range(rows):
    cuts=[0]+sorted(rng.randrange(65537) for _ in range(255))+[65536]
    vals.extend([b-a for a,b in zip(cuts,cuts[1:])])
  x=(C.c_uint32*len(vals))(*vals);out=(C.c_uint32*(rows*256))()
  assert lib.rattle_rational4(C.cast(x,A),C.cast(out,A),rows,len(vals),len(out))==1
  oracle=[sum(vals[(d*rows+r)*256+v] for d in range(4)) for r in range(rows) for v in range(256)]
  assert list(out)==oracle and all(sum(out[r*256:(r+1)*256])==262144 for r in range(rows))
  rq.append(len(out))
 # Wrong domain must reject without modifying CPU output.
 z=torch.zeros((4,1,256));o=torch.full((1,256),123.)
 for val in (float('nan'),float('inf'),-float('inf'),32.01):
  z[0,0,0]=val;assert lib.rattle_predict_mixture(addr(z),addr(o),1,z.numel(),o.numel())==0;assert (o==123).all()
 z.zero_();assert lib.rattle_predict_mixture(addr(z),addr(o),1,z.numel()-1,o.numel())==0 and (o==123).all()
 result={'synthetic_float_cases':len(rs),'words':sum(q['words'] for q in rs),'max_relative':max(q['relative'] for q in rs),'max_mass':max(q['mass'] for q in rs),'max_abs':max(q['max_abs'] for q in rs),'rational_words':sum(rq),'rejected_float_cases':5}
 if a.fixture:
  f=torch.load(a.fixture,map_location='cpu',weights_only=True);result['heldout']=corpus_report(f['logits'],f['targets'],lambda z:cpu(lib,z))
 P(a.out).write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
