#!/usr/bin/env python3
"""Bounded proof-gated native GEMM qualification, benchmark and selection loop.

Run qualify_prelaunch.py first. No source is changed, compiled or tuned here.
The two predeclared proposals and the fixed protocol are the complete search.
GPU execution requires an externally acquired existing-device lease.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import time
import traceback

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
from rattle_native_gemm import NativeRuntime, View, GemmPlan, GemmBackwardPlan, verify_prelaunch
from baseline.rattle_batched_gemm import GemmPlan as OldForward, GemmBackwardPlan as OldBackward
from select_candidate import select,context_from_files

BASE=Path(__file__).resolve().parent


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path,data):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');temp.replace(path)


def comparison(actual,expected,protocol):
    a=np.asarray(actual,dtype=np.float64);b=np.asarray(expected,dtype=np.float64)
    finite=bool(np.isfinite(a).all())
    delta=np.abs(a-b)
    return {'passed':bool(a.shape==b.shape and finite and np.allclose(a,b,atol=protocol['atol'],rtol=protocol['rtol'])),
            'finite':finite,'max_abs':float(delta.max()) if np.isfinite(delta).all() else None,
            'relative_l2':float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30)) if finite else None,
            'elements':int(a.size)}


def arrays(shape,seed,boundary=True):
    batch,m,k,n=shape;rng=np.random.default_rng(seed)
    a=(rng.normal(size=(batch,m,k))/math.sqrt(k)).astype(np.float32)
    b=(rng.normal(size=(batch,k,n))/math.sqrt(k)).astype(np.float32)
    dc=rng.normal(size=(batch,m,n)).astype(np.float32)
    if boundary and shape==[1,1,1,1] and seed==101:
        a.fill(16);b.fill(-16);dc.fill(16)
    if boundary and shape==[8,128,128,128] and seed==202:
        a.fill(1);b[:]=np.where(np.arange(k)[None,:,None]%2,-1,1);dc.fill(0)
    if boundary and shape==[1,128,127,1] and seed==303:
        a.fill(0);b.fill(1);dc.fill(-1)
    assert all(np.isfinite(x).all() and np.max(np.abs(x))<=16 for x in (a,b,dc))
    return a,b,dc


def references(a,b,dc):
    a,b,dc=[x.astype(np.float64) for x in (a,b,dc)]
    return [a@b,dc@b.transpose(0,2,1),a.transpose(0,2,1)@dc]


def build(d,Buffer,runtime,shape,data,threads):
    a,b,dc=data
    inputs=[View(Buffer(d,x.shape,x),tuple(x.shape)) for x in data]
    outputs=[View(Buffer(d,x.shape),tuple(x.shape)) for x in (dc,a,b)]
    va,vb,vg=inputs;vc,da,db=outputs
    plans={'old_rattle':(OldForward(d,Buffer,va,vb,vc),OldBackward(d,Buffer,va,vb,vg,da,db))}
    for t in threads:
        plans['native_'+str(t)]=(GemmPlan(d,Buffer,va,vb,vc,runtime=runtime,threads=t),
                                  GemmBackwardPlan(d,Buffer,va,vb,vg,da,db,runtime=runtime,threads=t))
    return inputs,outputs,plans


def execute(plans,d,guard,mode='forward_and_gradients'):
    with guard():
        plans[0].execute()
        if mode=='forward_and_gradients':plans[1].execute()
        d.sync()


def poison(outputs):
    for v in outputs:v.buffer.upload(np.full(v.shape,np.nan,np.float32))


def validate_case(d,inputs,outputs,data,expected,torch_expected,protocol):
    actual=[v.buffer.read() for v in outputs]
    result={'vs_fp64':{n:comparison(a,e,protocol) for n,a,e in zip(['forward','da','db'],actual,expected)},
            'vs_pytorch':{n:comparison(a,e,protocol) for n,a,e in zip(['forward','da','db'],actual,torch_expected)},
            'inputs_unchanged':all(np.array_equal(v.buffer.read(),x) for v,x in zip(inputs,data)),
            'canaries':d.check_canaries()}
    result['passed']=result['inputs_unchanged'] and result['canaries'] and all(x['passed'] for group in ('vs_fp64','vs_pytorch') for x in result[group].values())
    return result


def run_gpu(report,protocol):
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    from baseline.train_direct_sass import Driver,Buffer
    class NoTorchArithmetic(TorchDispatchMode):
        def __torch_dispatch__(self,func,types,args=(),kwargs=None):
            raise RuntimeError('Unexpected PyTorch numerical fallback: '+str(func))
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    report['gpu_observations']=[]
    def observation(label):
        raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader,nounits'],text=True).strip()
        pids=[int(line.split(',')[0]) for line in raw.splitlines() if line.split(',')[0].strip().isdigit()]
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,pstate,temperature.gpu,clocks.sm,clocks.mem,power.draw,memory.used,memory.total','--format=csv,noheader,nounits'],text=True).strip()
        row={'label':label,'unix':time.time(),'gpu':gpu,'own_pid':os.getpid(),'compute_apps':raw,'competing_compute_pids':[p for p in pids if p!=os.getpid()]}
        report['gpu_observations'].append(row)
        if row['competing_compute_pids']:raise RuntimeError('Competing GPU process: matched qualification aborted')
    observation('before_context')
    d=Driver(BASE/'baseline/cubins')
    methods=['old_rattle']+['native_'+str(t) for t in protocol['proposal_order']]
    report['baseline_correctness']=True
    report['candidate_correctness']={m:True for m in methods[1:]}
    report['cases']=[];report['transpose_cases']=[];report['replay']=[];report['timing']=[]
    def record_pass(method,passed):
        if method=='old_rattle':report['baseline_correctness'] &= passed
        else:report['candidate_correctness'][method] &= passed
    def torch_reference(data):
        ta,tb,tg=[torch.tensor(x,device='cuda') for x in data]
        ta.requires_grad_(True);tb.requires_grad_(True)
        out=torch.bmm(ta,tb);(out*tg).sum().backward();torch.cuda.synchronize()
        return [x.detach().cpu().numpy() for x in (out,ta.grad,tb.grad)]
    try:
        runtime=NativeRuntime(d,BASE,qualification=True)
        report['device']={'name':torch.cuda.get_device_name(0),'capability':list(torch.cuda.get_device_capability(0)),
                          'torch':str(torch.__version__),'torch_cuda':torch.version.cuda,'python':platform.python_version(),
                          'driver':subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip()}
        report['rattle_base_cubins']=d.identities
        # Core forward + both gradients, including every exact timed shape.
        for shape in protocol['correctness_shapes_bmkn']:
            for seed in protocol['seeds']:
                start=len(d.buffers);data=arrays(shape,seed)
                expected=references(*data);torch_expected=torch_reference(data)
                ins,outs,plans=build(d,Buffer,runtime,shape,data,protocol['proposal_order'])
                for method in methods:
                    poison(outs)
                    if method.startswith('native_'):
                        plans[method][0].validate_values();plans[method][1].validate_values()
                    execute(plans[method],d,NoTorchArithmetic)
                    row={'shape':shape,'seed':seed,'method':method,**validate_case(d,ins,outs,data,expected,torch_expected,protocol)}
                    row['no_pytorch_arithmetic']=True
                    report['cases'].append(row);record_pass(method,row['passed'])
                    if not row['canaries']:raise RuntimeError('Canary failure: stop all candidate execution')
                d.release_buffers(start)
        # All four logical-transpose combinations on genuinely asymmetric shapes.
        for shape in protocol['transpose_shapes_bmkn']:
            data=arrays(shape,101,False);logical_a,logical_b,_=data
            expected=logical_a.astype(np.float64)@logical_b.astype(np.float64)
            te=torch.bmm(torch.tensor(logical_a,device='cuda'),torch.tensor(logical_b,device='cuda')).cpu().numpy()
            for ta in (0,1):
                for tb in (0,1):
                    start=len(d.buffers)
                    a=np.ascontiguousarray(logical_a.transpose(0,2,1) if ta else logical_a)
                    b=np.ascontiguousarray(logical_b.transpose(0,2,1) if tb else logical_b)
                    va,vb=[View(Buffer(d,x.shape,x),tuple(x.shape)) for x in (a,b)]
                    out=View(Buffer(d,expected.shape),tuple(expected.shape))
                    for t in protocol['proposal_order']:
                        plan=runtime.plan(va,vb,out,ta,tb,t);plan.validate_values();poison([out])
                        with NoTorchArithmetic():plan.execute();d.sync()
                        actual=out.buffer.read()
                        row={'shape':shape,'ta':ta,'tb':tb,'method':'native_'+str(t),
                             'vs_fp64':comparison(actual,expected,protocol),'vs_pytorch':comparison(actual,te,protocol),
                             'inputs_unchanged':np.array_equal(va.buffer.read(),a) and np.array_equal(vb.buffer.read(),b),
                             'canaries':d.check_canaries()}
                        row['passed']=row['vs_fp64']['passed'] and row['vs_pytorch']['passed'] and row['inputs_unchanged'] and row['canaries']
                        report['transpose_cases'].append(row);record_pass(row['method'],row['passed'])
                        if not row['canaries']:raise RuntimeError('Transpose canary failure')
                    d.release_buffers(start)
        # Reuse captured argument addresses while changing all three inputs.
        shape=protocol['replay_shape_bmkn'];start=len(d.buffers);data=arrays(shape,999,False)
        ins,outs,plans=build(d,Buffer,runtime,shape,data,protocol['proposal_order'])
        captured=[v.ptr for v in ins+outs];previous=references(*data)
        for replay_seed in protocol['replay_seeds']:
            data=arrays(shape,replay_seed,False)
            for v,x in zip(ins,data):v.buffer.upload(x)
            expected=references(*data);torch_expected=torch_reference(data)
            for method in methods:
                poison(outs)
                poison_rejected=all(not comparison(v.buffer.read(),e,protocol)['passed'] for v,e in zip(outs,expected))
                stale_rejected=all(not comparison(old,new,protocol)['passed'] for old,new in zip(previous,expected))
                wrong_sign_rejected=all(not comparison(-e,e,protocol)['passed'] for e in expected)
                if method.startswith('native_'):
                    plans[method][0].validate_values();plans[method][1].validate_values()
                execute(plans[method],d,NoTorchArithmetic)
                row={'method':method,'shape':shape,'seed':replay_seed,'same_captured_addresses':captured==[v.ptr for v in ins+outs],
                     'poison_rejected':poison_rejected,'stale_result_rejected':stale_rejected,'wrong_sign_rejected':wrong_sign_rejected,
                     **validate_case(d,ins,outs,data,expected,torch_expected,protocol)}
                row['passed'] &= row['same_captured_addresses'] and poison_rejected and stale_rejected and wrong_sign_rejected
                report['replay'].append(row);record_pass(method,row['passed'])
                if not row['canaries']:raise RuntimeError('Replay canary failure')
            previous=expected
        d.release_buffers(start)
        if not report['baseline_correctness']:
            raise RuntimeError('Unchanged baseline failed correctness; matched ranking withheld')
        measured=['pytorch','old_rattle']+[m for m in methods[1:] if report['candidate_correctness'][m]]
        # Paired wall timing, all outputs preallocated, all mandatory work inside.
        for shape in protocol['timing_shapes_bmkn']:
            for si,seed in enumerate(protocol['seeds']):
                observation('before_timing_'+','.join(map(str,shape))+'_seed'+str(seed))
                start=len(d.buffers);data=arrays(shape,seed,False)
                ins,outs,plans=build(d,Buffer,runtime,shape,data,protocol['proposal_order'])
                ta,tb,tg=[torch.tensor(x,device='cuda') for x in data]
                tc=torch.empty_like(tg);tda=torch.empty_like(ta);tdb=torch.empty_like(tb)
                for mode in protocol['timing_modes']:
                    def pytorch():
                        torch.bmm(ta,tb,out=tc)
                        if mode=='forward_and_gradients':
                            torch.bmm(tg,tb.transpose(1,2),out=tda)
                            torch.bmm(ta.transpose(1,2),tg,out=tdb)
                        torch.cuda.synchronize()
                    funcs={'pytorch':pytorch}
                    for method in measured[1:]:
                        funcs[method]=lambda method=method:execute(plans[method],d,NoTorchArithmetic,mode)
                    for _ in range(protocol['warmup_iterations']):
                        for method in measured:funcs[method]()
                    samples={m:[] for m in measured};orders=[]
                    for trial in range(protocol['timing_trials']):
                        shift=(si+trial)%len(measured);order=measured[shift:]+measured[:shift]
                        if trial%2:order=list(reversed(order))
                        orders.append(order)
                        for method in order:
                            torch.cuda.synchronize();t0=time.perf_counter_ns()
                            for _ in range(protocol['iterations_per_trial']):funcs[method]()
                            samples[method].append((time.perf_counter_ns()-t0)/1e6/protocol['iterations_per_trial'])
                    report['timing'].append({'shape':shape,'seed':seed,'mode':mode,'order':orders,'raw_wall_ms':samples})
                    print(json.dumps({'cell_done':shape,'seed':seed,'mode':mode,'median_ms':{m:statistics.median(v) for m,v in samples.items()}}),flush=True)
                if not d.check_canaries():raise RuntimeError('Timing canary failure')
                d.release_buffers(start)
        report['kernel_calls']=d.calls
        observation('after_timing')
        report['all_canaries']=d.check_canaries()
        report['passed']=report['baseline_correctness'] and report['all_canaries']
    finally:
        report['close_errors']=d.close()
        if report['close_errors']:report['passed']=False


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,default=BASE/'gpu_report.json');args=ap.parse_args()
    if args.output.exists() or (BASE/'selection.json').exists():ap.error('Fresh GPU and selection outputs required; never overwrite a run')
    protocol_path=BASE/'optimization_protocol.json';protocol=json.loads(protocol_path.read_text())
    prelaunch=verify_prelaunch(BASE)
    report={'schema':'rattle-gemm-bounded-loop-report-v1','protocol_sha256':sha(protocol_path),'prelaunch_sha256':sha(BASE/'prelaunch.json'),
            'artifact_sha256':prelaunch['files'],
            'prelaunch_passed':prelaunch['passed'],'started_unix':time.time(),'passed':False,'errors':[],
            'formal_scope':protocol['formal_scope'],'benchmark_scope':protocol['time_scope']}
    save(args.output.with_name(args.output.stem+'_started.json'),report)
    try:run_gpu(report,protocol)
    except Exception as error:report['errors'].append({'type':type(error).__name__,'message':str(error),'traceback':traceback.format_exc()})
    report['finished_unix']=time.time();save(args.output,report)
    if report['passed'] and not report['errors']:
        decision=select(report,protocol,context_from_files(BASE));decision['gpu_report_sha256']=sha(args.output)
        save(BASE/'selection.json',decision)
        print(json.dumps({'passed':True,'qualified':decision['qualified'],'ranking':decision['combined_six_cell_ranking'],'ledger':decision['ledger']}),flush=True)
        return 0 if decision['qualified'] else 2
    print(json.dumps({'passed':False,'errors':report['errors']}),flush=True)
    return 1

if __name__=='__main__':raise SystemExit(main())
