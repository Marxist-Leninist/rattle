#!/usr/bin/env python3
"""One predeclared N8192 experiment. No compiler, tuning or production edits."""
import ctypes as C
import hashlib, json, math, os, statistics, subprocess, time, traceback
from pathlib import Path
import numpy as np
import torch

BASE=Path(__file__).resolve().parent
PROTOCOL=json.loads((BASE/'protocol.json').read_text())
GATE=json.loads((BASE/'pre_gpu_gate.json').read_text())
assert GATE['passed'] and GATE['gpu_execution'] is False
N=8192; CANARY=32; SENTINEL=12345.25
METHODS=PROTOCOL['methods']
REPORT={'schema':'n8192-gpu-qualification-v1','started_unix':time.time(),
    'protocol_sha256':hashlib.sha256((BASE/'protocol.json').read_bytes()).hexdigest(),
    'protocol':PROTOCOL,'pre_gpu_gate_sha256':hashlib.sha256((BASE/'pre_gpu_gate.json').read_bytes()).hexdigest(),
    'correctness':[],'timing':[],'gpu_observations':[],'status':'running','production_selector_modified':False}
PATH=BASE/'gpu_report_v2.json'
def save(): PATH.write_text(json.dumps(REPORT,indent=2,allow_nan=False)+'\n')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def observation():
    command=['nvidia-smi','--query-gpu=name,uuid,driver_version,pstate,temperature.gpu,clocks.sm,clocks.mem,power.draw,memory.used,memory.total','--format=csv,noheader,nounits']
    gpu=subprocess.check_output(command,text=True).strip()
    raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader,nounits'],text=True).strip()
    pids=[int(line.split(',')[0]) for line in raw.splitlines() if line.split(',')[0].strip().isdigit()]
    obs={'unix':time.time(),'gpu':gpu,'compute_apps':raw,'own_pid':os.getpid(),'competing_compute_pids':[p for p in pids if p!=os.getpid()]}
    REPORT['gpu_observations'].append(obs)
    return obs

def no_overlap(a,b):
    aa=a.data_ptr(); ae=aa+a.numel()*a.element_size()
    ba=b.data_ptr(); be=ba+b.numel()*b.element_size()
    return ae<=ba or be<=aa

class Native:
    def __init__(self):
        so='out/rattle_gpu_fp32_softmax_v2_proved.so'
        assert sha(BASE/so)==GATE['files'][so]
        self.lib=C.CDLL(str(BASE/so))
        self.lib.rattle_sm75_n8192_admit.argtypes=[C.c_int64]*7
        self.lib.rattle_sm75_n8192_admit.restype=C.c_int64
        self.lib.rattle_sm75_dispatch_regime.argtypes=[C.c_int64,C.c_int64]
        self.lib.rattle_sm75_dispatch_regime.restype=C.c_int64
        self.cu=C.CDLL('libcuda.so.1')
        self.cu.cuModuleLoadData.argtypes=[C.POINTER(C.c_void_p),C.c_void_p]
        self.cu.cuModuleGetFunction.argtypes=[C.POINTER(C.c_void_p),C.c_void_p,C.c_char_p]
        self.cu.cuLaunchKernel.argtypes=[C.c_void_p]+[C.c_uint]*7+[C.c_void_p,C.POINTER(C.c_void_p),C.POINTER(C.c_void_p)]
        self.loaded={}
        meta=json.loads((BASE/'out/rattle_emitted_v2_meta.json').read_text())
        assert sha(BASE/'out/rattle_emitted_v2_meta.json')==GATE['files']['out/rattle_emitted_v2_meta.json']
        for k in meta['kernels']:
            if k['id'] not in [5,11,12]: continue
            path='out/cubins/'+k['cubin_file']
            assert sha(BASE/path)==GATE['files'][path]==k['cubin_sha256']
            cub=C.create_string_buffer((BASE/path).read_bytes()); module=C.c_void_p(); fn=C.c_void_p()
            self.chk(self.cu.cuModuleLoadData(C.byref(module),cub),'load')
            self.chk(self.cu.cuModuleGetFunction(C.byref(fn),module,k['entry'].encode()),'function')
            self.loaded[k['id']]=(module,fn,k)
    def chk(self,code,label):
        if code: raise RuntimeError(f'CUDA {label}: {code}')
    def admit(self,x,out,causal=0):
        if x.dtype!=torch.float32 or out.dtype!=torch.float32 or not x.is_cuda or not out.is_cuda: raise ValueError('CUDA FP32 required')
        if x.ndim!=2 or out.shape!=x.shape or out.device!=x.device: raise ValueError('shape/device mismatch')
        b,n=x.shape
        args=(n,b,int(x.data_ptr()%16==0),int(out.data_ptr()%16==0),causal,int(x.is_contiguous() and out.is_contiguous()),int(no_overlap(x,out)))
        if self.lib.rattle_sm75_n8192_admit(*args)!=1: raise ValueError('outside proved scalar admission')
    def closures(self,method,x,g,p,dx):
        self.admit(x,p)
        if g.shape!=x.shape or dx.shape!=x.shape or any(t.dtype!=torch.float32 or not t.is_cuda or not t.is_contiguous() for t in [g,dx]): raise ValueError('gradient ABI')
        if not all(no_overlap(a,b) for a,b in [(p,dx),(g,dx),(x,dx),(g,p)]): raise ValueError('gradient alias')
        assert self.lib.rattle_sm75_dispatch_regime(N,1)==5
        fid=12 if method=='candidate_n8192' else 5
        b=x.shape[0]
        values_f=[C.c_uint64(x.data_ptr()),C.c_uint64(p.data_ptr()),C.c_uint32(b),C.c_uint32(N),C.c_uint32(0)]
        values_b=[C.c_uint64(p.data_ptr()),C.c_uint64(g.data_ptr()),C.c_uint64(dx.data_ptr()),C.c_uint32(b),C.c_uint32(N)]
        af=(C.c_void_p*5)(*[C.cast(C.byref(v),C.c_void_p) for v in values_f])
        ab=(C.c_void_p*5)(*[C.cast(C.byref(v),C.c_void_p) for v in values_b])
        ff=self.loaded[fid][1]; bf=self.loaded[11][1]
        def forward(stream): self.chk(self.cu.cuLaunchKernel(ff,b,1,1,256,1,1,0,C.c_void_p(stream),af,None),'forward')
        def pair(stream):
            forward(stream)
            self.chk(self.cu.cuLaunchKernel(bf,b,1,1,256,1,1,0,C.c_void_p(stream),ab,None),'backward')
        pair.keepalive=(values_f,values_b,af,ab,forward,x,g,p,dx)
        return pair

def allocated(b):
    full=torch.full((b*N+2*CANARY,),SENTINEL,dtype=torch.float32,device='cuda')
    return full,full[CANARY:CANARY+b*N].view(b,N)

def dataset(seed,b,pattern):
    rng=np.random.default_rng(seed+b*997)
    x=np.clip(rng.normal(0,4,(b,N)),-40,40).astype(np.float32)
    g=np.clip(rng.normal(0,3,(b,N)),-16,16).astype(np.float32)
    if pattern=='shifted': x+=np.float32(30)
    elif pattern=='constant': x.fill(np.float32(13.5))
    elif pattern=='masked':
        x[:,N//2:]=-np.inf; x[0,:]=-np.inf
        if b>1: x[1,:]=-np.inf; x[1,0]=np.float32(-0.0)
    elif pattern=='extreme':
        x.fill(np.float32(-80)); x[:,0]=np.float32(80)
        if b>1: x[1,1]=np.float32(80)
    elif pattern!='normal': raise ValueError(pattern)
    assert np.all(np.isneginf(x)|(np.isfinite(x)&(np.abs(x)<=80))) and np.all(np.isfinite(g)&(np.abs(g)<=16))
    return x,g

def reference(x,g):
    xd=x.astype(np.float64); gd=g.astype(np.float64)
    p=np.zeros(x.shape,dtype=np.float64); active=np.any(np.isfinite(x),axis=1)
    e=np.exp(xd[active]-xd[active].max(axis=1,keepdims=True))
    p[active]=e/e.sum(axis=1,keepdims=True)
    dx=p*(gd-(p*gd).sum(axis=1,keepdims=True))
    return p,dx,active

def grade(p,dx,pr,dr,active,canary_ok,inputs_ok):
    finite=bool(np.all(np.isfinite(p)) and np.all(np.isfinite(dx)))
    if not finite: return {'passed':False,'finite':False,'canaries_intact':canary_ok,'inputs_unchanged':inputs_ok}
    ep=float(np.max(np.abs(p.astype(np.float64)-pr))); ed=float(np.max(np.abs(dx.astype(np.float64)-dr)))
    es=float(np.max(np.abs(p.astype(np.float64).sum(axis=1)-active.astype(float))))
    ds=float(np.max(np.abs(dx.astype(np.float64).sum(axis=1))))
    masked=bool(np.all(p[~active]==0) and np.all(dx[~active]==0))
    thresholds=PROTOCOL['correctness_gate']
    ok=ep<=thresholds['max_abs_probability_error'] and ed<=thresholds['max_abs_vjp_error'] and es<=thresholds['max_probability_sum_error'] and ds<=thresholds['max_abs_vjp_row_sum'] and masked and canary_ok and inputs_ok
    return {'passed':bool(ok),'finite':finite,'max_abs_probability_error':ep,'max_abs_vjp_error':ed,'max_probability_sum_error':es,'max_abs_vjp_row_sum':ds,'all_masked_exact_zero':masked,'canaries_intact':canary_ok,'inputs_unchanged':inputs_ok}

def torch_pair(x,g,p,dx):
    def pair(stream):
        torch.ops.aten._softmax.out(x,-1,False,out=p)
        torch.ops.aten._softmax_backward_data.out(g,p,-1,torch.float32,grad_input=dx)
    return pair

def stats(samples):
    med=statistics.median(samples)
    assert all(math.isfinite(v) and v>0 for v in samples)
    return {'samples_us':samples,'median_us':med,'mad_us':statistics.median(abs(v-med) for v in samples),'min_us':min(samples),'max_us':max(samples)}

def main():
    assert not observation()['competing_compute_pids'], 'GPU already occupied'
    torch.cuda.init(); assert torch.cuda.get_device_capability()==(7,5)
    assert 'GTX 1650' in torch.cuda.get_device_name()
    REPORT['runtime']={'torch':torch.__version__,'torch_cuda':torch.version.cuda,'device':torch.cuda.get_device_name(),'compute_capability':list(torch.cuda.get_device_capability()),'python':os.sys.version,'pid':os.getpid()}
    context_anchor=torch.empty(1,device='cuda')
    torch.cuda.synchronize()
    REPORT['previous_failed_run']={'request_id':'rattle-n8192-onecandidate-v1-2d5fd6aae4c2c45f-5ea753d8a9cea6f5','error':'CUDA_ERROR_INVALID_CONTEXT(201) before any kernel launch or timing; initialize primary context with a tensor before cuModuleLoadData'}
    native=Native()
    # Invalid host tensor cases never dispatch a kernel.
    x=torch.zeros((1,N),device='cuda'); p=torch.empty_like(x)
    tests=[('alias',x,x,0),('causal',x,p,1),('wrong_n',x[:,:8191],p[:,:8191],0),('noncontiguous',x[:,::2],p[:,::2],0),('wrong_dtype',x.double(),p.double(),0),('cpu',x.cpu(),p.cpu(),0)]
    ua=torch.empty((N+1,),device='cuda')[1:].view(1,N)
    tests.extend([('unaligned_input',ua,p,0),('unaligned_output',x,ua,0)])
    rejected=[]
    for label,tx,tp,causal in tests:
        try: native.admit(tx,tp,causal)
        except ValueError: rejected.append(label)
        else: raise AssertionError('accepted invalid tensor: '+label)
    REPORT['host_guard_rejected']=rejected
    probe=np.zeros((1,2),np.float32); pr=np.zeros((1,2),np.float64); active=np.array([False])
    controls=[]
    for label,pp,dd,canary,unchanged in [('nan',np.full_like(probe,np.nan),probe,True,True),('wrong_probability',np.ones_like(probe),probe,True,True),('canary',probe,probe,False,True),('changed_input',probe,probe,True,False)]:
        assert not grade(pp,dd,pr,pr,active,canary,unchanged)['passed']; controls.append(label)
    REPORT['comparison_controls_detected']=controls
    for seed in PROTOCOL['seeds']:
        for b in PROTOCOL['correctness_batches']:
            for pattern in PROTOCOL['correctness_patterns']:
                x,g=dataset(seed,b,pattern); pr,dr,active=reference(x,g)
                tx=torch.from_numpy(x).cuda(); tg=torch.from_numpy(g).cuda()
                row={'seed':seed,'B':b,'N':N,'pattern':pattern,'input_sha256':hashlib.sha256(x.tobytes()+g.tobytes()).hexdigest(),'methods':{}}
                for method in METHODS:
                    pf,tp=allocated(b); df,td=allocated(b)
                    if method=='pytorch':
                        torch.ops.aten._softmax.out(tx,-1,False,out=tp)
                        if not active.all(): tp[torch.from_numpy(~active).cuda()]=0
                        torch.ops.aten._softmax_backward_data.out(tg,tp,-1,torch.float32,grad_input=td)
                    else: native.closures(method,tx,tg,tp,td)(torch.cuda.current_stream().cuda_stream)
                    torch.cuda.synchronize()
                    pc=pf.cpu().numpy(); dc=df.cpu().numpy()
                    canary=bool(np.all(pc[:CANARY]==SENTINEL) and np.all(pc[-CANARY:]==SENTINEL) and np.all(dc[:CANARY]==SENTINEL) and np.all(dc[-CANARY:]==SENTINEL))
                    unchanged=bool(np.array_equal(tx.cpu().numpy(),x) and np.array_equal(tg.cpu().numpy(),g))
                    row['methods'][method]=grade(pc[CANARY:-CANARY].reshape(b,N),dc[CANARY:-CANARY].reshape(b,N),pr,dr,active,canary,unchanged)
                REPORT['correctness'].append(row)
        save()
    REPORT['correctness_passed']=len(REPORT['correctness'])==45 and all(v['passed'] for row in REPORT['correctness'] for v in row['methods'].values())
    if not REPORT['correctness_passed']:
        REPORT['status']='correctness_failed'; save(); return
    assert not observation()['competing_compute_pids'], 'competing compute before timings'
    for ordinal,seed in enumerate(PROTOCOL['seeds']):
        x,g=dataset(seed,128,'normal'); tx=torch.from_numpy(x).cuda(); tg=torch.from_numpy(g).cuda()
        graphs={}; alive=[]; buffers=[]
        for method in METHODS:
            pf,tp=allocated(128); df,td=allocated(128); buffers.extend([pf,df])
            pair=torch_pair(tx,tg,tp,td) if method=='pytorch' else native.closures(method,tx,tg,tp,td)
            stream=torch.cuda.Stream(); stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(PROTOCOL['warmup_calls']): pair(stream.cuda_stream)
            torch.cuda.current_stream().wait_stream(stream); torch.cuda.synchronize()
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):
                for _ in range(PROTOCOL['calls_per_graph']): pair(stream.cuda_stream)
            torch.cuda.synchronize()
            for _ in range(PROTOCOL['warmup_graph_replays']): graph.replay()
            torch.cuda.synchronize(); graphs[method]=graph; alive.extend([pair,stream,tp,td])
        samples={m:[] for m in METHODS}; orders=[]
        e0=torch.cuda.Event(enable_timing=True); e1=torch.cuda.Event(enable_timing=True)
        for trial in range(PROTOCOL['trials_per_seed']):
            k=(trial+ordinal)%len(METHODS); order=METHODS[k:]+METHODS[:k]; orders.append(order)
            for method in order:
                e0.record(); graphs[method].replay(); e1.record(); torch.cuda.synchronize()
                samples[method].append(e0.elapsed_time(e1)*1000/PROTOCOL['calls_per_graph'])
        unchanged=bool(np.array_equal(tx.cpu().numpy(),x) and np.array_equal(tg.cpu().numpy(),g))
        canaries=all(bool(torch.all(t[:CANARY]==SENTINEL).item() and torch.all(t[-CANARY:]==SENTINEL).item()) for t in buffers)
        assert unchanged and canaries
        REPORT['timing'].append({'seed':seed,'B':128,'N':N,'orders':orders,'methods':{m:stats(samples[m]) for m in METHODS},'inputs_unchanged':unchanged,'canaries_intact':canaries})
        assert not observation()['competing_compute_pids'], 'competing compute during timings'
        save()
        del graphs,alive,buffers
    indices={m:100*math.exp(statistics.mean(math.log(row['methods']['pytorch']['median_us']/row['methods'][m]['median_us']) for row in REPORT['timing'])) for m in METHODS}
    ranking=sorted([{'implementation':m,'index':indices[m],'correctness_eligible':True} for m in METHODS],key=lambda r:-r['index'])
    for i,row in enumerate(ranking,1): row['rank']=i
    REPORT['combined_ranking']=ranking
    REPORT['promotion_per_seed']=[{'seed':row['seed'],'gain_vs_unchanged_percent':100*(1-row['methods']['candidate_n8192']['median_us']/row['methods']['unchanged_v2']['median_us']),'gain_vs_pytorch_percent':100*(1-row['methods']['candidate_n8192']['median_us']/row['methods']['pytorch']['median_us']),'passed':all(row['methods']['candidate_n8192']['median_us']<=0.99*row['methods'][m]['median_us'] for m in ['unchanged_v2','pytorch'])} for row in REPORT['timing']]
    REPORT['promotion_gate_passed']=all(r['passed'] for r in REPORT['promotion_per_seed'])
    REPORT['status']='qualified_experimental_candidate' if REPORT['promotion_gate_passed'] else 'correct_candidate_no_promotion'
    REPORT['limitations']=['One existing GTX1650 sm75 with recorded runtime; no universal NVIDIA hardware claim.','Operator forward/backward pair only; no complete transformer optimizer step or model quality evidence.','Original separately-timed GTX1650 regression receipt retained; fresh paired baseline supplies the comparable result.','Candidate is opt-in with narrower domain than general softmax. Production selector and old backward remain unchanged.']

if __name__=='__main__':
    try: main()
    except BaseException:
        REPORT['status']='error'; REPORT['error']=traceback.format_exc(); raise
    finally:
        REPORT['finished_unix']=time.time(); save()
        print(json.dumps({'status':REPORT['status'],'correctness_cases':len(REPORT['correctness']),'ranking':REPORT.get('combined_ranking'),'promotion_gate_passed':REPORT.get('promotion_gate_passed'),'error':REPORT.get('error')},allow_nan=False),flush=True)
