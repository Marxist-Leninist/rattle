"""Compare exact existing 4.93M model/checkpoint end to end; CPU reference only."""
import argparse,copy,json,hashlib,torch
from torch.nn import functional as F
import baseline,integrate
def check(a,b,lab,rtol=3e-4,atol=3e-6):
    a,b=a.detach(),b.detach()
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():raise RuntimeError(lab+' nonfinite')
    delta=(a-b).abs();mx=delta.max().item();rel=(delta.norm()/max(a.norm().item(),1e-20)).item()
    if not torch.allclose(a,b,rtol=rtol,atol=atol):raise RuntimeError(f'{lab}: max {mx} relative {rel}')
    return dict(words=a.numel(),max_abs=mx,relative_l2=rel,bit_exact=torch.equal(a,b))
def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--data',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);integrate.LIB=integrate.init_lib()
    st=torch.load(a.checkpoint,map_location='cpu',weights_only=True);args=st['args'];w,h,l,t=[args[k] for k in ('width','heads','layers','context')]
    _,ff=baseline.configs(w,h,l,t);assert t==256 and w==256
    m=baseline.LM(w,h,l,t,True,ff);r=integrate.LM(w,h,l,t,True,ff);m.load_state_dict(st['model']);r.load_state_dict(st['model'])
    opt1=torch.optim.AdamW(m.parameters());opt2=torch.optim.AdamW(r.parameters());opt1.load_state_dict(copy.deepcopy(st['optim']));opt2.load_state_dict(copy.deepcopy(st['optim']))
    data=baseline.Data(a.data,t,4)
    # Actual deterministic valid corpus examples, separate endpoint check using short prefix.
    z=data.batch('train',987654,0)
    assert tuple(z.shape)==(4,257)
    out={}
    for nt in [17,256]:
        x=z[:,:nt];y=z[:,1:nt+1];m.zero_grad();r.zero_grad()
        q=m(x);p=r(x);out[str(nt)]={'logits':check(q,p,'logits')}
        f=F.cross_entropy(q.flatten(0,1),y.flatten());g=F.cross_entropy(p.flatten(0,1),y.flatten());out[str(nt)]['loss']=check(f,g,'loss')
        f.backward();g.backward()
        out[str(nt)]['gradients']={n:check(x.grad,y.grad,n) for (n,x),(nn,y) in zip(m.named_parameters(),r.named_parameters()) if n==nn}
    torch.nn.utils.clip_grad_norm_(m.parameters(),1.);torch.nn.utils.clip_grad_norm_(r.parameters(),1.)
    opt1.step();opt2.step();out['step']={n:check(x,y,n) for (n,x),(nn,y) in zip(m.named_parameters(),r.named_parameters()) if n==nn}
    open(a.out,'w').write(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
