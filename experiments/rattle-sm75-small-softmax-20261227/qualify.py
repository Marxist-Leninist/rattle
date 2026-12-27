# SPDX-License-Identifier: Apache-2.0
"""sm_75 correctness and preallocated CUDA event comparisons."""
import argparse, json, statistics, random
import numpy as np
import torch
from driver import Driver, ROOT, require


def reference(x,g,period):
    b,n=x.shape
    visible=np.isfinite(x)
    if period:
        visible &= np.arange(n)[None,:] <= np.arange(b)[:,None]%period
    a=np.where(visible,x.astype(np.float64),-np.inf)
    m=a.max(1,keepdims=True)
    e=np.exp(a-np.where(np.isfinite(m),m,0))
    p=e/np.maximum(e.sum(1,keepdims=True),1)
    return p,p*(g-(p*g).sum(1,keepdims=True))


def check(driver):
    rng=np.random.default_rng(270126)
    cases=rows=elems=0
    peak_p=peak_dx=largest_sum=0.
    for n in range(1,65):
        for b,period in [(1,0),(7,0),(8,0),(9,3),(17,n),(65,0),(257,0),(129,2**32-1)]:
            x=rng.uniform(-32,32,(b,n)).astype('f')
            g=rng.uniform(-1,1,(b,n)).astype('f')
            x[rng.random(x.shape)<.25]=-np.inf
            if b>1:
                x[0,:]=-np.inf
                x[1,:]=0
                x[2,:]=-80
                x[2,-1]=80
                x[3,:]=-np.inf
                x[3,0]=-0.
                x[4,:]=-1e30
                x[4,-1]=1e30
                x[5,:]=rng.uniform(-1,1,n)
            p0,d0=reference(x,g,period)
            X,G=[torch.from_numpy(v).cuda() for v in (x,g)]
            outputs=[torch.full((b*n+128,),-9876.25,device='cuda') for _ in range(4)]
            P,D,Q,E=[v[64:-64].view(b,n) for v in outputs]
            driver.bind('forward',X,P,causal=period)()
            driver.bind('backward',P,G,D)()
            driver.bind('joint',X,G,Q,E,causal=period)()
            torch.cuda.synchronize()
            for v in outputs:
                c=v.cpu().numpy()
                require(np.all(c[:64]==-9876.25) and np.all(c[-64:]==-9876.25),'write outside extent')
            for p,d in ((P,D),(Q,E)):
                p,d=p.cpu().numpy(),d.cpu().numpy()
                require(np.all(np.isfinite(p)) and np.all(np.isfinite(d)),'not finite')
                require(np.all(p[p0==0]==0) and np.all(d[p0==0]==0),'masked')
                peak_p=max(peak_p,float(np.abs(p-p0).max()))
                peak_dx=max(peak_dx,float(np.abs(d-d0).max()))
                largest_sum=max(largest_sum,float(np.abs(p.astype('d').sum(1)-p0.sum(1)).max()))
                require(max(peak_p,peak_dx,largest_sum)<2e-6,f'precision B={b} N={n} c={period}')
            cases+=1
            rows+=b
            elems+=b*n
    bad=torch.zeros(9,32,device='cuda')
    valid=bad.clone()
    bad[0,0]=torch.nan
    inf=bad.clone()
    inf[0,0]=torch.inf
    rejected=0
    for args in [(bad,valid),(inf,valid),(valid,valid),(valid.T,bad.T),(valid.double(),bad),
                 (valid,bad[:1]),(valid.cpu(),bad)]:
        try:
            driver.bind('forward',*args)
        except ValueError:
            rejected+=1
        else:
            raise RuntimeError('prelaunch guard failure')
    return dict(cases=cases,rows=rows,elements=elems,paths=['split','joint'],max_p=peak_p,max_dx=peak_dx,
                max_row_sum_error=largest_sum,canary_errors=0,invalid_input_rejections=rejected)


def measure(driver,n,trials=13,reps=80):
    b=4096
    x,g=[torch.randn((b,n),device='cuda') for _ in range(2)]
    outs=[torch.empty_like(x) for _ in range(7)]
    p,d,qp,qd,op,od,gd=outs
    f=driver.bind('forward',x,p)
    f()
    bw=driver.bind('backward',p,g,d)
    j=driver.bind('joint',x,g,qp,qd)
    old=driver.bind('forward',x,op,old=True)
    old()
    oldbw=driver.bind('backward',op,g,od,old=True)
    pf=torch.empty_like(x)
    def tf():
        torch.ops.aten._softmax.out(x,-1,False,out=pf)
    def tb():
        torch.ops.aten._softmax_backward_data.out(g,pf,-1,torch.float32,grad_input=gd)
    tf()
    tb()
    def pair(a,b):
        def go():
            a()
            b()
        return go
    funcs={'new_f':f,'new_b':bw,'new_pair':pair(f,bw),'joint':j,
           'v1_f':old,'v1_b':oldbw,'v1_pair':pair(old,oldbw),
           'torch_f':tf,'torch_b':tb,'torch_pair':pair(tf,tb)}
    if n==32:
        generic=driver.bind('forward',x,p,generic=True)
        generic_b=driver.bind('backward',p,g,d,generic=True)
        funcs['generic_pair']=pair(generic,generic_b)
    for run in funcs.values():
        for _ in range(16):
            run()
    torch.cuda.synchronize()
    for t,r in [(p,pf),(d,gd),(qp,pf),(qd,gd),(op,pf),(od,gd)]:
        torch.testing.assert_close(t,r,rtol=2.e-5,atol=2.e-6)
    samples={k:[] for k in funcs}
    ev0,ev1=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    rnd=random.Random(20261227+n)
    keys=list(funcs)
    for _ in range(trials):
        rnd.shuffle(keys)
        for key in keys:
            run=funcs[key]
            ev0.record()
            for _ in range(reps):
                run()
            ev1.record()
            ev1.synchronize()
            samples[key].append(round(ev0.elapsed_time(ev1)*1000/reps,5))
    m={k:statistics.median(v) for k,v in samples.items()}
    return dict(rows=b,columns=n,median_us=m,samples_us=samples)


def main():
    a=argparse.ArgumentParser()
    a.add_argument('legacy',help='Directory of two original v1 images')
    a.add_argument('--bench-only',action='store_true')
    a.add_argument('--output',default='gpu.json')
    args=a.parse_args()
    torch.manual_seed(270126)
    drv=Driver(args.legacy)
    info=dict(device=torch.cuda.get_device_name(),torch=torch.__version__,driver=drv.version)
    try:
        if not args.bench_only:
            info['accuracy']=check(drv)
            print(info['accuracy'],flush=True)
        info['benchmark']=[]
        for n in (32,64,1,7,16,31,33,48):
            s=measure(drv,n)
            info['benchmark'].append(s)
            print(n,s['median_us'],flush=True)
        info['modules']=drv.records
    finally:
        drv.close()
    (ROOT/args.output).write_text(json.dumps(info,indent=2)+'\n')


if __name__=='__main__':
    main()
