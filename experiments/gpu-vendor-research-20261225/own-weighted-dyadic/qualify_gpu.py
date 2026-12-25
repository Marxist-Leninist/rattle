"""Actual same-device qualification; no allocation until operator admission; no CPU fallback."""
import argparse,copy,json,torch,time,pathlib
from torch.nn import functional as F
import baseline,gpu_integrate as gi
from qualify import check
def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--data',required=True);p.add_argument('--cubin',required=True);p.add_argument('--cubin-sha256',required=True);p.add_argument('--arch',type=int,choices=[75,86],required=True);p.add_argument('--out',required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);assert torch.cuda.is_available()
    gi.DRIVER=gi.Driver(pathlib.Path(a.cubin).resolve(),a.arch,a.cubin_sha256);dev='cuda'
    st=torch.load(a.checkpoint,map_location='cpu',weights_only=True);args=st['args'];w,h,l,t=[args[k] for k in ('width','heads','layers','context')]
    _,ff=baseline.configs(w,h,l,t);assert (w,h,t)==(256,4,256)
    m=baseline.LM(w,h,l,t,True,ff).to(dev);r=gi.LM(w,h,l,t,True,ff).to(dev);m.load_state_dict(st['model']);r.load_state_dict(st['model'])
    opt1=torch.optim.AdamW(m.parameters());opt2=torch.optim.AdamW(r.parameters());opt1.load_state_dict(copy.deepcopy(st['optim']));opt2.load_state_dict(copy.deepcopy(st['optim']))
    data=baseline.Data(a.data,t,4);out={'device':torch.cuda.get_device_name(),'cc':torch.cuda.get_device_capability(),'checkpoint_step':st['step'],'comparison':[]}
    for step in range(3):
        z=data.batch('train',987654,step).to(dev);x=z[:,:-1];y=z[:,1:]
        m.zero_grad();r.zero_grad();torch.cuda.synchronize()
        t0=time.perf_counter();q=m(x);f=F.cross_entropy(q.flatten(0,1),y.flatten());f.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);torch.cuda.synchronize();t1=time.perf_counter()
        p=r(x);g=F.cross_entropy(p.flatten(0,1),y.flatten());g.backward();torch.nn.utils.clip_grad_norm_(r.parameters(),1.);torch.cuda.synchronize();t2=time.perf_counter()
        row={'logits':check(q,p,'logits'),'loss':check(f,g,'loss'),'baseline_s':t1-t0,'rattle_partial_s':t2-t1,'gradients':{n:check(x.grad,y.grad,n) for (n,x),(nn,y) in zip(m.named_parameters(),r.named_parameters()) if n==nn}}
        opt1.step();opt2.step();torch.cuda.synchronize()
        row['updated']={n:check(x,y,n) for (n,x),(nn,y) in zip(m.named_parameters(),r.named_parameters()) if n==nn}
        out['comparison'].append(row);pathlib.Path(a.out).write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
