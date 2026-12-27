#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Physical sm_75 integration check, to run only in an owned GPU window.

This checks the launch wrapper against pinned V1 kernels. It is not a V2 kernel
speed benchmark or a proof of CUDA. No compiler or GPU rental is invoked.
"""
from pathlib import Path
import argparse, hashlib, json, time
from checked_launch import BoundImage, Buffer, LaunchRejected, NativeContracts, load_registry
from cuda_checked_runtime import CheckedCudaKernel

EXPECTED_REGISTRY = 'a81dc4627e57f37b7a582af1946f29ed78e6a223c9ba7a77045511ef5436581c'


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--library',type=Path,required=True)
    ap.add_argument('--receipt',type=Path,required=True)
    ap.add_argument('--fixtures-dir',type=Path,required=True)
    ap.add_argument('--registry',type=Path,default=Path(__file__).with_name('kernel_registry.json'))
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    if args.output.exists():ap.error('receipt already exists')
    kernels={}
    primary_error=None
    result={'schema':'rattle.softmax.launch.physical-integration.v1','status':'running',
            'cases':[],'invalid_launch_rejections':0,'gpu_launches':0,
            'completed_launch_pairs':0,'started_at_unix':time.time(),
            'scope':'Physical V1 kernel/checked-host integration, not V2 performance or whole-driver proof'}
    def buf(t):
        if not t.is_cuda or t.dtype!=torch.float32 or not t.is_contiguous():
            raise LaunchRejected('Expected a contiguous CUDA FP32 tensor')
        return Buffer(t.data_ptr(),t.numel()*t.element_size(),t)
    cases=[(1,1,0),(1,31,0),(7,32,0),(8,33,0),(9,63,0),(17,64,0),
           (9,65,0),(7,128,0),(9,255,0),(1,256,0),(9,257,0),(1,4096,0),
           (9,32,32),(17,64,64),(9,65,65),(7,256,256)]
    try:
        native=NativeContracts(args.library,args.receipt)
        specs=load_registry(args.registry,EXPECTED_REGISTRY)
        images={k:BoundImage.verify(specs['v1-'+k],(args.fixtures_dir/(k+'.cubin')).read_bytes()) for k in ('fwd','bwd')}
        result['native_sha256']=hashlib.sha256(args.library.read_bytes()).hexdigest()
        result['registry_sha256']=hashlib.sha256(args.registry.read_bytes()).hexdigest()
        result['harness_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        import torch
        torch.cuda.init()
        seed=torch.empty(1,device='cuda')
        stream=torch.cuda.current_stream().cuda_stream
        result.update({'device':torch.cuda.get_device_name(),
                       'capability':list(torch.cuda.get_device_capability()),
                       'torch':torch.__version__,'torch_cuda':torch.version.cuda})
        for name in ('fwd','bwd'):
            try:
                kernels[name]=CheckedCudaKernel(images[name],native)
            except BaseException as exc:
                if getattr(exc,'kernel',None) is not None:
                    kernels[name]=exc.kernel
                raise
        result['driver_observations']={k:v.driver_observations for k,v in kernels.items()}
        torch.manual_seed(20261227)
        for rows,cols,causal in cases:
            x=torch.randn((rows,cols),device='cuda',dtype=torch.float32)*3
            g=torch.randn_like(x)
            if rows>1:x[0,:]=float('-inf')
            pfull=torch.full((rows*cols+128,),12345.25,device='cuda',dtype=torch.float32)
            dfull=torch.full_like(pfull,12345.25)
            p=pfull[64:-64].view(rows,cols);dx=dfull[64:-64].view(rows,cols)
            fp=kernels['fwd'].prepare(rows,cols,(buf(x),buf(p)),causal=causal,stream=stream)
            bp=kernels['bwd'].prepare(rows,cols,(buf(p),buf(g),buf(dx)),stream=stream)
            fp.launch(synchronize=False)
            result['gpu_launches']+=1
            bp.launch(synchronize=False)
            result['gpu_launches']+=1
            bp.synchronize();fp.synchronize()
            result['completed_launch_pairs']+=1
            xd=x.to(dtype=torch.float64)
            if causal:
                visible=torch.arange(cols,device='cuda')[None,:]<(torch.arange(rows,device='cuda')[:,None]%causal+1)
                xd=xd.masked_fill(~visible,float('-inf'))
            pref=torch.softmax(xd,dim=-1)
            pref=torch.where(torch.isneginf(xd).all(dim=-1,keepdim=True),torch.zeros_like(pref),pref)
            gd=g.to(dtype=torch.float64);dref=pref*(gd-(pref*gd).sum(dim=-1,keepdim=True))
            ep=float((p.to(dtype=torch.float64)-pref).abs().max().item())
            ed=float((dx.to(dtype=torch.float64)-dref).abs().max().item())
            canary=all(bool(torch.all(t==12345.25).item()) for t in (pfull[:64],pfull[-64:],dfull[:64],dfull[-64:]))
            finite=bool(torch.isfinite(p).all().item() and torch.isfinite(dx).all().item())
            ok=finite and canary and ep<=1e-5 and ed<=1e-5
            result['cases'].append({'rows':rows,'columns':cols,'causal':causal,'max_abs_p':ep,'max_abs_dx':ed,'canaries_intact':canary,'finite':finite,'pass':ok})
            fp.close();bp.close()
            if not ok:raise RuntimeError('physical parity or canary failure')
        # These must fail during host planning, before any kernel submission.
        good=(buf(x),buf(p))
        invalid=[lambda:kernels['fwd'].prepare(rows,cols,(good[0],Buffer(good[1].address,4,p)),stream=stream),
                 lambda:kernels['fwd'].prepare(rows,cols,(good[0],good[0]),stream=stream),
                 lambda:kernels['fwd'].prepare(rows,cols,good,grid_x=rows+1,stream=stream),
                 lambda:kernels['fwd'].prepare(rows,cols,good,block=(32,1,1),stream=stream),
                 lambda:kernels['fwd'].prepare(1048576,4096,good,stream=stream)]
        for call in invalid:
            try:call()
            except LaunchRejected:result['invalid_launch_rejections']+=1
            else:raise RuntimeError('invalid launch accepted')
        empty=kernels['fwd'].prepare(0,32,(),stream=stream);empty.launch();empty.close()
        result['empty_batch_no_kernel']=True
        result['status']='passed'
    except BaseException as exc:
        result['status']='failed';result['error']=f'{type(exc).__name__}: {exc}'
        primary_error=exc
    finally:
        cleanup_errors=[]
        for name,kernel in reversed(list(kernels.items())):
            try:kernel.close()
            except BaseException as exc:
                cleanup_errors.append({'kernel':name,'type':type(exc).__name__,'error':str(exc)})
        if cleanup_errors:
            result['status']='failed';result['cleanup_errors']=cleanup_errors
        result['finished_at_unix']=time.time()
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.output.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    if primary_error is not None:raise primary_error
    if cleanup_errors:raise RuntimeError('CUDA cleanup failed; see the preserved integration receipt')
    print(json.dumps({'status':result['status'],'cases':len(result['cases']),'gpu_launches':result['gpu_launches'],'invalid_launch_rejections':result['invalid_launch_rejections']}))

if __name__=='__main__':main()
