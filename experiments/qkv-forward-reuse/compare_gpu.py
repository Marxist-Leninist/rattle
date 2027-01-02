# SPDX-License-Identifier: Apache-2.0
"""Paired SM75 operator timing, first-order gradient parity and scratch lifetime check."""
import json, os, statistics, time
import torch
from reuse import SavedProjection,paired_trial
from rattle_vast_gpu_driver import RattleVastSM75TrainDriver,RattleFP16QKV

def one(drv,n):
    x=torch.randn(1,n,1024,device='cuda',requires_grad=True)
    ws=[(.015*torch.randn(1024,1024,device='cuda')).half().requires_grad_()for i in range(3)]
    grad=[torch.randn_like(x)*.02 for _ in ws]
    old=RattleFP16QKV.apply
    new=SavedProjection.apply
    def run(fn,check=False):
        out=fn(x,*ws,drv)
        if check:
            # Exercise a second use of the transient kernel buffer.
            drv.fp16_to_fp32_qkv_transpose(*reversed(ws))
        return out+torch.autograd.grad(out,(x,*ws),grad)
    ref,candidate=run(old,True),run(new,True)
    errors=[]
    for a,b in zip(ref,candidate):
        diff=(a.detach().float()-b.detach().float()).abs()
        errors.append([float(diff.max()),float(diff.mean())])
        tol=.002 if a.dtype==torch.float16 else 3e-5
        torch.testing.assert_close(a,b,atol=tol,rtol=1e-4)
    del ref,candidate
    def timed(fn):
        torch.cuda.synchronize()
        t=time.perf_counter_ns()
        for j in range(3): run(fn)
        torch.cuda.synchronize()
        return (time.perf_counter_ns()-t)//3
    pairs=paired_trial(old,new,timed,13)
    a,b=map(sorted,zip(*pairs))
    return dict(rows=n,paired_ns=pairs,max_mean_abs_forward_then_grad=errors,
        median_ns=[a[6],b[6]],median_ratio=round(a[6]/b[6],4),adverse_ns=[a[2],b[-3]],
        timing_pass=100*b[-3]<=98*a[2],paired_wins=sum(i>j for i,j in pairs))

if __name__=='__main__':
    torch.manual_seed(3971)
    assert torch.cuda.get_device_capability()==(7,5)
    torch.cuda.set_per_process_memory_fraction(.046)
    torch.cuda.reset_peak_memory_stats()
    driver=RattleVastSM75TrainDriver()
    assert driver.available
    results=[one(driver,n) for n in (512,1024,2048)]
    print(json.dumps(dict(arch='sm75',gpu=torch.cuda.get_device_name(0),torch=str(torch.__version__),
       cubin=driver.cubin_sha256,seed=3971,peak_reserved=torch.cuda.max_memory_reserved(),
       peak_allocated=torch.cuda.max_memory_allocated(),kernel_launches=driver.launches,tests=results),separators=(',',':')))
