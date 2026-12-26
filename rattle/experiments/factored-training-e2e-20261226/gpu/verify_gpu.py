#!/usr/bin/env python3
"""Physical native-SASS test. Torch is reference/allocation/timing only."""
import ctypes as C, hashlib, json, math, statistics, struct, subprocess, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
B=Path(__file__).resolve().parent
O=B/'out'
O.mkdir(exist_ok=True)
A=float(np.float32(-math.log2(math.e)))

class Driver:
    def __init__(self):
        assert torch.cuda.get_device_capability()==(7,5),'sm_75 only; no fallback'
        torch.empty(1,device='cuda')
        self.receipt=json.loads((B/'build_receipt.json').read_text())
        assert hashlib.sha256((B/'rattle_gpu_swiglu_proved.so').read_bytes()).hexdigest()==self.receipt['so_sha256']
        self.so=C.CDLL(str(B/'rattle_gpu_swiglu_proved.so'))
        self.so.rattle_emit_sm75_swiglu_cubin.argtypes=[C.c_void_p]
        self.so.rattle_emit_sm75_swiglu_cubin.restype=C.c_uint64
        self.so.rattle_emit_sm75_cubin_v3.argtypes=[C.c_uint64,C.c_void_p]
        self.so.rattle_emit_sm75_cubin_v3.restype=C.c_uint64
        self.so.rattle_parallel_launch_allowed.argtypes=[C.c_uint64]*6
        self.so.rattle_parallel_launch_allowed.restype=C.c_int64
        self.cu=C.CDLL('libcuda.so.1')
        self.cu.cuModuleLoadData.argtypes=[C.POINTER(C.c_void_p),C.c_void_p]
        self.cu.cuModuleGetFunction.argtypes=[C.POINTER(C.c_void_p),C.c_void_p,C.c_char_p]
        self.cu.cuLaunchKernel.argtypes=[C.c_void_p]+[C.c_uint]*7+[C.c_void_p,C.POINTER(C.c_void_p),C.c_void_p]
        self.mods={};self.funcs={};self.hashes={}
        for name,mode in [('swiglu',None),('exp2',4),('rcp',7),('mul',1)]:
            buf=(C.c_uint8*2984)()
            n=self.so.rattle_emit_sm75_swiglu_cubin(buf) if mode is None else self.so.rattle_emit_sm75_cubin_v3(mode,buf)
            assert n==2984
            raw=bytes(buf);sha=hashlib.sha256(raw).hexdigest()
            expected=self.receipt['swiglu_cubin_sha256'] if mode is None else self.receipt['baseline_13_modes_unchanged_sha256'][str(mode)]
            assert sha==expected
            self.hashes[name]=sha
            (O/(name+'.cubin')).write_bytes(raw)
            self.load(name,raw)
    def load(self,name,raw):
        buf=C.create_string_buffer(raw);mod=C.c_void_p();fun=C.c_void_p()
        assert self.cu.cuModuleLoadData(C.byref(mod),C.cast(buf,C.c_void_p))==0
        assert self.cu.cuModuleGetFunction(C.byref(fun),mod,b'rgpu_tensor_f32')==0
        self.mods[name]=mod;self.funcs[name]=fun
    def prepare(self,name,x,z,y,a=A,b=1.,extra=0,threads=256):
        if any(t.dtype!=torch.float32 or t.device.type!='cuda' or not t.is_contiguous() for t in (x,z,y)):raise ValueError('contiguous CUDA FP32 required')
        if x.shape!=z.shape or y.numel()<x.numel():raise ValueError('shape or output capacity')
        n=x.numel();blocks=(n+threads-1)//threads+extra
        if not self.so.rattle_parallel_launch_allowed(blocks,threads,n,y.data_ptr(),x.data_ptr(),z.data_ptr()):raise ValueError('invalid launch')
        p=[C.c_uint64(t.data_ptr()) for t in (y,x,z)]+[C.c_float(a),C.c_float(b),C.c_uint32(n)]
        args=(C.c_void_p*6)(*[C.addressof(v) for v in p])
        def run():
            assert self.cu.cuLaunchKernel(self.funcs[name],blocks,1,1,threads,1,1,0,C.c_void_p(torch.cuda.current_stream().cuda_stream),args,None)==0
        run.keepalive=(p,args,x,z,y)
        return run

def errors(g,r):
    g=g.detach().cpu().numpy().astype(np.float64);r=r.detach().cpu().numpy().astype(np.float64)
    return {'max_abs':float(np.abs(g-r).max()),'max_relative':float((np.abs(g-r)/np.maximum(np.abs(r),1e-30)).max())}

def correctness(d):
    rows=[];total=0;bit_diff=0
    for seed in [417,991,20261226]:
        gen=torch.Generator(device='cuda').manual_seed(seed)
        for n in [1,2,31,32,33,127,128,129,255,256,257,1023,1024,1025,4093,65537]:
            x=torch.randn(n,device='cuda',generator=gen)*8;z=torch.randn(n,device='cuda',generator=gen)*3
            store=torch.full((n+128,),12345.25,device='cuda');y=store[64:64+n]
            d.prepare('swiglu',x,z,y,extra=1)()
            zero=torch.zeros_like(x);e=torch.empty_like(x);s=torch.empty_like(x);unfused=torch.empty_like(x)
            d.prepare('exp2',x,zero,e,a=A,b=0.)()
            d.prepare('mul',x,z,s,a=1.,b=0.)()
            d.prepare('rcp',s,e,unfused,a=1.,b=1.)()
            ref=x.double()/(1+torch.exp(-x.double()))*z.double()
            torch.cuda.synchronize()
            assert bool(torch.all(store[:64]==12345.25)) and bool(torch.all(store[64+n:]==12345.25)),'guard overwritten'
            assert torch.allclose(y.double(),ref,atol=3e-7,rtol=8e-6),(seed,n,errors(y,ref))
            assert torch.equal(y,unfused),'mismatch with existing Rattle three-kernel composition'
            bit_diff+=int((y.view(torch.int32)!=unfused.view(torch.int32)).sum())
            rows.append({'seed':seed,'n':n,'fp64_error':errors(y,ref),'guards_ok':True});total+=n
    vals=torch.tensor([-80.,-64.,-40.,-20.,-10.,-1.,-1e-20,-0.,0.,1e-20,1.,10.,20.,40.,64.,80.],device='cuda')
    for gate in [-3.,0.,1.,3.]:
        z=torch.full_like(vals,gate);y=torch.empty_like(vals)
        d.prepare('swiglu',vals,z,y)()
        ref=vals.double()/(1+torch.exp(-vals.double()))*z.double()
        assert torch.allclose(y.double(),ref,atol=3e-7,rtol=1e-5)
        rows.append({'extreme_gate':gate,'n':len(vals),'fp64_error':errors(y,ref)});total+=len(vals)
    run=d.prepare('swiglu',vals,torch.ones_like(vals),y);run();first=y.clone()
    for _ in range(128):run()
    assert torch.equal(first.view(torch.int32),y.view(torch.int32))
    special=torch.tensor([float('nan'),float('inf'),-float('inf'),-1000.,1000.],device='cuda')
    sy=torch.empty_like(special);d.prepare('swiglu',special,torch.ones_like(special),sy)()
    torch.cuda.synchronize()
    special_result=[str(v) for v in sy.cpu().tolist()]
    # Safe wrong-arithmetic mutant: gate R4 becomes input R2, preserving addresses.
    raw=bytearray((O/'swiglu.cubin').read_bytes());off=1664+16*16
    lo,hi=struct.unpack_from('<QQ',raw,off)
    struct.pack_into('<QQ',raw,off,(lo & ~(255<<32)) | (2<<32),hi)
    d.load('wrong_gate',bytes(raw));x=torch.linspace(-8,8,257,device='cuda');z=torch.full_like(x,2.);wrong=torch.empty_like(x)
    d.prepare('wrong_gate',x,z,wrong)()
    assert not torch.allclose(wrong,F.silu(x)*z,atol=3e-7,rtol=1e-5)
    bad=[('zero_blocks',(0,256,1,4096,8192,12288)),('too_many_blocks',(65536,256,1,4096,8192,12288)),
         ('too_few_threads',(1,16,1,4096,8192,12288)),('unaligned_threads',(1,33,1,4096,8192,12288)),
         ('insufficient_coverage',(1,256,257,4096,8192,12288)),('null_out',(1,256,1,0,8192,12288)),
         ('misaligned_input',(1,256,1,4096,8193,12288)),('overflow_address',(1,256,1,2**64-4,8192,12288)),
         ('zero_elements',(1,256,0,4096,8192,12288)),('count_too_large',(65535,1024,2**30+1,4096,8192,12288))]
    assert d.so.rattle_parallel_launch_allowed(1,256,1,4096,8192,12288)==1
    for name,args in bad:assert d.so.rattle_parallel_launch_allowed(*args)==0,name
    return {'cases':len(rows),'elements':total,'records':rows,'random_bit_mismatches_vs_existing_rattle':bit_diff,
      'deterministic_128_repeats':True,'arithmetic_mutant_detected':True,'invalid_launches_rejected':[p[0] for p in bad],
      'special_inputs':['NaN','+Inf','-Inf','-1000','+1000'],'special_observed_outputs':special_result,
      'qualification_domain':'finite input x tested within [-80,80], gate finite; no NaN/Inf correctness guarantee; caller owns allocation sizes and no concurrent writes'}

def time_graph(fn):
    side=torch.cuda.Stream();side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(16):fn()
    torch.cuda.current_stream().wait_stream(side);torch.cuda.synchronize()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=side):
        for _ in range(16):fn()
    for _ in range(3):g.replay()
    torch.cuda.synchronize();times=[]
    for _ in range(7):
        a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True);a.record()
        for _ in range(4):g.replay()
        b.record();b.synchronize();times.append(a.elapsed_time(b)*1000/64)
    del g
    start=time.perf_counter()
    for _ in range(200):fn()
    torch.cuda.synchronize()
    return {'device_us_median':statistics.median(times),'device_us_trials':times,'host_plus_device_us':(time.perf_counter()-start)*1e6/200}

def benchmark(d):
    rows=[]
    for n in [4096,65536,262144,1048576]:
        gen=torch.Generator(device='cuda').manual_seed(771+n)
        x=torch.randn(n,device='cuda',generator=gen)*3;z=torch.randn(n,device='cuda',generator=gen)
        y=torch.empty_like(x);zero=torch.zeros_like(x);e=torch.empty_like(x);s=torch.empty_like(x);out=torch.empty_like(x)
        fused=d.prepare('swiglu',x,z,y);exp=d.prepare('exp2',x,zero,e,a=A,b=0.)
        mul=d.prepare('mul',x,z,s,a=1.,b=0.);rcp=d.prepare('rcp',s,e,out,a=1.,b=1.)
        def unfused():exp();mul();rcp()
        def eager():return F.silu(x)*z
        funcs={'rattle_fused_swiglu':fused,'rattle_three_kernel':unfused,'pytorch_eager_swiglu':eager}
        for name,fn in funcs.items():
            fn()
        assert torch.equal(y,out)
        assert torch.allclose(y,F.silu(x)*z,atol=3e-7,rtol=8e-6)
        names=list(funcs);rot=len(rows)%3;names=names[rot:]+names[:rot]
        result={name:time_graph(funcs[name]) for name in names}
        row={'n':n,'times':result,'all_arms_correctness_eligible':True};rows.append(row)
        print(json.dumps({'benchmark':row}),flush=True)
    names=list(rows[0]['times'])
    gm={name:math.exp(sum(math.log(r['times'][name]['device_us_median']) for r in rows)/len(rows)) for name in names}
    best=min(gm.values())
    ranking=[{'rank':i+1,'name':name,'combined_index':100*best/gm[name]} for i,name in enumerate(sorted(names,key=lambda k:gm[k]))]
    return {'sizes':rows,'combined_ranking':ranking,'index_definition':'Correctness-eligible arms only. 100 x fastest geometric-mean median time / candidate geometric-mean median time across four equally weighted sizes. Fastest=100.',
      'limitations':'One sm_75 GPU; FP32 activation microbenchmark, not end-to-end training. PyTorch eager SiLU plus multiply is not a fused compiled CUDA baseline. Graph capture removes host dispatch gaps.'}

def main():
    torch.set_num_threads(1);d=Driver()
    r={'device':torch.cuda.get_device_name(),'capability':list(torch.cuda.get_device_capability()),'torch_version':torch.__version__,
       'cuda_version':torch.version.cuda,'alpha_f32':A,'so_sha256':d.receipt['so_sha256'],'cubin_sha256':d.hashes,
       'timestamp_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
    r['correctness']=correctness(d);(O/'gpu_results.json').write_text(json.dumps(r,indent=2))
    print(json.dumps({'correctness_cases':r['correctness']['cases'],'elements':r['correctness']['elements']}),flush=True)
    r['performance']=benchmark(d);(O/'gpu_results.json').write_text(json.dumps(r,indent=2))
    dis=subprocess.run(['/usr/local/cuda/bin/nvdisasm','-c',str(O/'swiglu.cubin')],capture_output=True,text=True)
    (O/'swiglu.nvdisasm.txt').write_text(dis.stdout+dis.stderr);assert dis.returncode==0
    for instr in ['MUFU.EX2','MUFU.RCP','FMUL','STG','EXIT']:assert instr in dis.stdout,instr
    print(json.dumps({'ranking':r['performance']['combined_ranking'],'artifact':str(O/'gpu_results.json')},indent=2),flush=True)

if __name__=='__main__':main()
