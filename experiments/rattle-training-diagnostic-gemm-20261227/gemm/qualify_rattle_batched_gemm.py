#!/usr/bin/env python3
"""Finite layout and physical GPU qualification for the Rattle GEMM composition."""
from __future__ import annotations
import argparse
import ctypes as C
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import statistics
import sys
import time
import traceback
import numpy as np
from rattle_batched_gemm import (View,GemmPlan,GemmBackwardPlan,LayoutError,CUDA_MEMCPY2D,
                                shape3,compatible,tiles,MAX_ELEMENTS,K_TILE,ROW_TILE)

CASES=[(1,3,5,7),(2,5,7,3),(3,1,1,1),(2,17,33,9),
       (1,7,1024,3),(1,3,1025,5),(2,3,2051,3),(1,1025,7,3)]
TIMING_CASES=[(2,8,16,16),(2,16,32,24),(1,32,64,32)]
SEEDS=[101,202,303]
ATOL=3e-4
RTOL=3e-4
SOURCE_SHA='5508627718287f619278b205c9714e4e2de978ef1f4ace8465f74751047d2895'


def json_write(path,data):
    p=Path(path);tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');tmp.replace(p)


def comparison(actual,expected):
    a=np.asarray(actual,dtype=np.float64);b=np.asarray(expected,dtype=np.float64)
    return {'passed':bool(np.isfinite(a).all() and np.allclose(a,b,atol=ATOL,rtol=RTOL)),
            'max_absolute_difference':float(np.max(np.abs(a-b))),
            'relative_l2_difference':float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30)),
            'elements':int(a.size),'atol':ATOL,'rtol':RTOL}


class FakeBuffer:
    def __init__(self,driver,shape,data=None):
        self.driver,self.shape=driver,tuple(shape);self.size=math.prod(shape)
        self.ptr=driver.next_ptr;driver.next_ptr+=(self.size+64)*4
        self.data=np.zeros(self.size,np.float32) if data is None else np.asarray(data,np.float32).reshape(-1).copy()
        if self.data.size!=self.size:raise ValueError('mock upload mismatch')
        driver.buffers.append(self)
    def read(self):return self.data.reshape(self.shape).copy()


class FakeDriver:
    def __init__(self):
        self.buffers=[];self.next_ptr=4096;self.calls={};self.stream=None;self.device=0
        class API:pass
        self.cu=API()
        def capability(major,minor,device):major._obj.value=7;minor._obj.value=5;return 0
        def copy2d(pointer,stream):
            p=pointer._obj
            for row in range(p.Height):
                self.resolve(p.dstDevice+row*p.dstPitch,p.WidthInBytes//4)[:]=self.resolve(p.srcDevice+row*p.srcPitch,p.WidthInBytes//4)
            return 0
        self.cu.cuDeviceComputeCapability=capability;self.cu.cuMemcpy2DAsync_v2=copy2d
    def resolve(self,ptr,count):
        for b in self.buffers:
            if b.ptr<=ptr and ptr+count*4<=b.ptr+b.size*4 and (ptr-b.ptr)%4==0:
                offset=(ptr-b.ptr)//4;return b.data[offset:offset+count]
        raise LayoutError('mock out-of-bounds pointer')
    def check(self,rc,message):
        if rc:raise RuntimeError(message)
    def run(self,mode,dst,x,z,a,b,n):
        assert 1<=n<=65536
        if mode==12:
            assert type(a) is int and 1<=a<=1024
            m=self.resolve(x,n*a).reshape(n,a).astype(np.float64)
            v=self.resolve(z,a).astype(np.float64)
            self.resolve(dst,n)[:]=(m@v).astype(np.float32)
        elif mode==0:
            self.resolve(dst,n)[:]=(self.resolve(x,n).copy()*a+self.resolve(z,n).copy()*b).astype(np.float32)
        else:raise AssertionError('Unexpected numerical mode')
        self.calls[str(mode)]=self.calls.get(str(mode),0)+1
    def sync(self):pass


def build(driver,Buffer,shape,seed):
    batch,m,k,n=shape;rng=np.random.default_rng(seed)
    # Scaling keeps long reductions well conditioned without excluding negatives.
    a=(rng.normal(size=(batch,m,k))/math.sqrt(k)).astype(np.float32)
    b=(rng.normal(size=(batch,k,n))/math.sqrt(k)).astype(np.float32)
    g=rng.normal(size=(batch,m,n)).astype(np.float32)
    va=View(Buffer(driver,a.shape,a),a.shape);vb=View(Buffer(driver,b.shape,b),b.shape)
    vg=View(Buffer(driver,g.shape,g),g.shape)
    vc=View(Buffer(driver,g.shape),g.shape);da=View(Buffer(driver,a.shape),a.shape);db=View(Buffer(driver,b.shape),b.shape)
    forward=GemmPlan(driver,Buffer,va,vb,vc)
    backward=GemmBackwardPlan(driver,Buffer,va,vb,vg,da,db)
    return a,b,g,(va,vb,vg,vc,da,db),forward,backward


def negative_checks():
    checks=[]
    def reject(name,fn):
        try:fn()
        except (ValueError,TypeError):checks.append({'name':name,'rejected':True})
        else:checks.append({'name':name,'rejected':False})
    reject('zero_dimension',lambda:shape3((1,0,3)))
    reject('boolean_dimension',lambda:shape3((True,2,3)))
    reject('fractional_dimension',lambda:shape3((1,2.0,3)))
    reject('too_many_elements',lambda:shape3((1,MAX_ELEMENTS,2)))
    reject('broadcast_batch',lambda:compatible((2,3,4),(1,4,5),(2,3,5)))
    reject('inner_dimension',lambda:compatible((1,3,4),(1,5,5),(1,3,5)))
    reject('output_shape',lambda:compatible((1,3,4),(1,4,5),(1,5,3)))
    d=FakeDriver();a=View(FakeBuffer(d,(1,3,3)),(1,3,3));b=View(FakeBuffer(d,(1,3,3)),(1,3,3))
    reject('alias_output',lambda:GemmPlan(d,FakeBuffer,a,b,a))
    short=View(FakeBuffer(d,(1,3,2)),(1,3,3))
    reject('short_storage',lambda:GemmPlan(d,FakeBuffer,short,b,a))
    c=View(FakeBuffer(d,(1,3,3)),(1,3,3));plan=GemmPlan(d,FakeBuffer,a,b,c)
    reject('out_of_bounds_copy',lambda:plan.copies.rect(c.ptr,12,a.ptr,12,12,3,32,36))
    reject('pitch_smaller_than_width',lambda:plan.copies.rect(c.ptr,8,a.ptr,12,12,1,36,36))
    reject('unaligned_copy',lambda:plan.copies.rect(c.ptr+1,12,a.ptr,12,12,1,36,36))
    return {'passed':all(x['rejected'] for x in checks),'checks':checks,'numerical_launches_during_rejections':sum(d.calls.values())}


def cpu_qualification():
    report={'kind':'CPU layout simulation; not GPU execution or formal proof','cases':[], 'negative':negative_checks()}
    for shape in CASES:
        for seed in SEEDS:
            d=FakeDriver();a,b,g,views,fwd,bwd=build(d,FakeBuffer,shape,seed)
            fwd.execute();bwd.execute()
            va,vb,vg,vc,da,db=views
            expected=[a.astype(np.float64)@b.astype(np.float64),g.astype(np.float64)@b.astype(np.float64).transpose(0,2,1),a.astype(np.float64).transpose(0,2,1)@g.astype(np.float64)]
            checks={name:comparison(v.buffer.read(),e) for name,v,e in zip(['forward','da','db'],[vc,da,db],expected)}
            unchanged=all(np.array_equal(v.buffer.read(),x) for v,x in zip([va,vb,vg],[a,b,g]))
            report['cases'].append({'shape':shape,'seed':seed,'comparisons':checks,'inputs_unchanged':unchanged,'passed':unchanged and all(x['passed'] for x in checks.values()),'kernel_calls':d.calls})
    # Structural coverage includes both sides of each dispatch boundary.
    report['tile_partition_checks']=[]
    for length in [1,127,128,129,1023,1024,1025,2048,2051,8192,65535,65536,65537]:
        for tile in [ROW_TILE,K_TILE]:
            partition=tiles(length,tile)
            ok=partition[0][0]==0 and sum(n for _,n in partition)==length and all(0<n<=tile for _,n in partition)
            ok=ok and all(a+n==b for (a,n),(b,_) in zip(partition,partition[1:]))
            report['tile_partition_checks'].append({'length':length,'tile':tile,'passed':ok})
    report['passed']=report['negative']['passed'] and all(r['passed'] for r in report['cases']) and all(r['passed'] for r in report['tile_partition_checks'])
    return report


def gpu_qualification(args,report):
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    class NoTorchArithmetic(TorchDispatchMode):
        def __torch_dispatch__(self,func,types,args=(),kwargs=None):
            raise RuntimeError('Unexpected PyTorch numerical fallback: '+str(func))
    raw=args.driver_source.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=SOURCE_SHA:raise ValueError('Pinned driver source differs')
    spec=importlib.util.spec_from_file_location('pinned_affine_driver',args.driver_source)
    original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    d=original.Driver(args.cubins)
    report['device']={'name':torch.cuda.get_device_name(0),'torch':str(torch.__version__),'cuda':torch.version.cuda}
    report['kernel_identities']=d.identities
    try:
        report['cases']=[]
        for shape in CASES:
            for seed in SEEDS:
                start=len(d.buffers)
                a,b,g,views,fwd,bwd=build(d,original.Buffer,shape,seed)
                with NoTorchArithmetic():fwd.execute();bwd.execute();d.sync()
                va,vb,vg,vc,da,db=views
                ta=torch.tensor(a,device='cuda',requires_grad=True);tb=torch.tensor(b,device='cuda',requires_grad=True);tg=torch.tensor(g,device='cuda')
                out=torch.bmm(ta,tb);(out*tg).sum().backward();torch.cuda.synchronize()
                checks={name:comparison(v.buffer.read(),e.detach().cpu().numpy()) for name,v,e in zip(['forward','da','db'],[vc,da,db],[out,ta.grad,tb.grad])}
                fp64={name:comparison(v.buffer.read(),e) for name,v,e in zip(['forward','da','db'],[vc,da,db],
                    [a.astype(np.float64)@b.astype(np.float64),g.astype(np.float64)@b.astype(np.float64).transpose(0,2,1),a.astype(np.float64).transpose(0,2,1)@g.astype(np.float64)])}
                unchanged=all(np.array_equal(v.buffer.read(),x) for v,x in zip([va,vb,vg],[a,b,g]))
                canaries=d.check_canaries()
                passed=all(x['passed'] for x in list(checks.values())+list(fp64.values())) and unchanged and canaries
                report['cases'].append({'shape':shape,'seed':seed,'vs_torch':checks,'vs_fp64':fp64,'inputs_unchanged':unchanged,'canaries':canaries,
                                        'no_pytorch_arithmetic_in_candidate':True,'scratch_bytes':fwd.scratch_bytes+bwd.scratch_bytes,'passed':passed})
                d.release_buffers(start)
                if not passed:raise RuntimeError('Physical numerical/bounds check failed')
                del ta,tb,tg,out,views,fwd,bwd
        report['timing']={'scope':'Forward GEMM plus both analytical input gradients, preallocated scratch; includes device packing/transposition and final stream synchronization. Excludes setup, input transfers and checking. This is an operator comparison, not a complete training step.','cases':[],'trials':5}
        for shape in TIMING_CASES:
            start=len(d.buffers);a,b,g,views,fwd,bwd=build(d,original.Buffer,shape,101)
            ta=torch.tensor(a,device='cuda');tb=torch.tensor(b,device='cuda');tg=torch.tensor(g,device='cuda')
            def native():
                with NoTorchArithmetic():fwd.execute();bwd.execute();d.sync()
            def baseline():
                c=torch.bmm(ta,tb);da=torch.bmm(tg,tb.transpose(1,2));db=torch.bmm(ta.transpose(1,2),tg)
                torch.cuda.synchronize();return c,da,db
            native();baseline()
            samples={'rattle':[],'pytorch':[]}
            for trial in range(5):
                order=['rattle','pytorch'] if trial%2==0 else ['pytorch','rattle']
                for name in order:
                    torch.cuda.synchronize();t=time.perf_counter()
                    native() if name=='rattle' else baseline()
                    samples[name].append((time.perf_counter()-t)*1000)
            ratio=statistics.median(samples['pytorch'])/statistics.median(samples['rattle'])
            report['timing']['cases'].append({'shape':shape,'raw_wall_ms':samples,'pytorch_over_rattle_ratio':ratio})
            d.release_buffers(start)
        index=100*math.exp(statistics.mean(math.log(r['pytorch_over_rattle_ratio']) for r in report['timing']['cases']))
        report['timing']['combined_index']={'definition':'100 times the geometric mean of three equally weighted PyTorch/Rattle median operator-time ratios; higher is faster.','ranking':sorted([{'implementation':'PyTorch batched matrix operations','score':100.0},{'implementation':'Rattle bounded-matvec GEMM composition','score':index}],key=lambda r:r['score'],reverse=True)}
        report['rattle_kernel_calls']=d.calls
        report['all_canaries']=d.check_canaries()
        report['passed']=all(r['passed'] for r in report['cases']) and report['all_canaries']
    finally:
        report['close_errors']=d.close()
        if report['close_errors']:report['passed']=False


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--gpu',action='store_true');ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--driver-source',type=Path);ap.add_argument('--cubins',type=Path)
    args=ap.parse_args()
    if args.output.exists():ap.error('Fresh output required')
    report={'schema':'rattle-batched-gemm-qualification-v1','kind':'physical GPU operator check' if args.gpu else 'CPU layout simulation',
            'source_sha256':{n:hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest() for n in ['rattle_batched_gemm.py','qualify_rattle_batched_gemm.py']},
            'protocol':{'cases':CASES,'seeds':SEEDS,'atol':ATOL,'rtol':RTOL,'k_tile':K_TILE,'row_tile':ROW_TILE,'max_elements':MAX_ELEMENTS,
                        'numerical_modes':[0,12],'fallback':'none','formal_scope':'Existing emitted kernel proofs are unchanged. Python composition/copies/driver are empirically tested, not covered by a new end-to-end theorem.'},
            'started_unix':time.time(),'passed':False,'errors':[]}
    json_write(args.output.with_name(args.output.stem+'_protocol.json'),report)
    try:
        if args.gpu:gpu_qualification(args,report)
        else:report['cpu']=cpu_qualification();report['passed']=report['cpu']['passed']
    except Exception as error:report['errors'].append({'type':type(error).__name__,'message':str(error),'traceback':traceback.format_exc()})
    report['finished_unix']=time.time();json_write(args.output,report)
    print(json.dumps({'passed':report['passed'],'cases':len(report.get('cases',report.get('cpu',{}).get('cases',[]))),'errors':report['errors'],'timing':report.get('timing',{}).get('combined_index')}),flush=True)
    return 0 if report['passed'] else 1

if __name__=='__main__':raise SystemExit(main())
