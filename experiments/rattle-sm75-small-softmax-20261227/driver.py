# SPDX-License-Identifier: Apache-2.0
"""Checked CUDA Driver API load and bind for the six small kernels and v1 controls.
Callers keep tensors and the stream unchanged through completion. No graph/sync
or numeric preflight is added to the hot loop. Bootstrap runs once per module.
"""
import ctypes as C
from pathlib import Path
from softmax_elf import checked_image, PROFILES, require, digest
from small_elf import checked_small_image, profile

PTR, UINT, SZ = C.c_void_p, C.c_uint, C.c_size_t
ROOT = Path(__file__).resolve().parent
ARGS = {'forward': 'xp', 'backward': 'pgd', 'joint': 'xgpd'}
V1_NAMES = {'fwd': 'rattle_emitted_online_softmax_fwd', 'bwd': 'rattle_emitted_softmax_bwd_vjp'}


def plan(mode, b, n, causal=0, old=False, generic=False):
    require(mode in ARGS and all(type(x) is int for x in (b,n,causal)), 'domain')
    require(1 <= b < 2**32 and 1 <= n <= (4096 if old else 64) and b*n <= 2**32,
            'u32 geometry')
    require(0 <= causal < 2**32 and (mode!='backward' or causal==0), 'mask')
    if old:
        require(b < 2**31 and mode!='joint','legacy geometry')
        name, blocks = ('fwd' if mode=='forward' else 'bwd'), b
    else:
        suffix = '_32' if n==32 and not causal and not generic else '_small'
        name, blocks = 'rattle_'+mode+suffix, (b-1)//8+1
    scalars = [b] if name.endswith('_32') else [b,n] + ([] if mode=='backward' else [causal])
    return name, blocks, scalars


def ranges(ptrs, size):
    for i,x in enumerate(ptrs):
        require(x>0 and x%4==0 and x+size <= 2**64,'pointer alignment or span')
        require(all(abs(y-x)>=size for y in ptrs[:i]), 'overlapping buffers')


def verify_layout(p, observed, attrs):
    offset=0
    expected=[]
    for w in p.arg_sizes:
        expected.append((offset,w))
        offset+=w
    require(observed==expected, 'driver parameter offsets/widths')
    require(attrs['binary']==75 and attrs['regs']==p.regs and attrs['shared']==p.shared
            and attrs['threads']>=256, 'driver kernel attributes')


def validate_values(values):
    import torch
    if 'x' in values:
        x=values['x']
        require(bool((torch.isfinite(x) | (x == -torch.inf)).all()), 'NaN/+infinity logit')
    if 'g' in values:
        g=values['g']
        require(bool((g.abs()<=2**20).all()), 'nonfinite or out-of-contract gradient')
    if 'x' not in values and 'p' in values:
        p=values['p']
        sums=p.sum(dim=1)
        require(bool(((p>=0) & (p<=1)).all()) and
                bool(((sums==0) | ((sums-1).abs()<=1.e-5)).all()), 'invalid probability row')


class Driver:
    def __init__(self, legacy):
        import torch
        self.torch=torch
        torch.cuda.init()
        self.device=torch.cuda.current_device()
        self.anchor=torch.empty(1,device="cuda")  # establish a current primary context before module loading
        require(torch.cuda.get_device_capability()==(7,5),'requires a Turing sm_75 device')
        self.cu=C.CDLL('libcuda.so.1')
        self.legacy=Path(legacy)
        self.modules={}
        self.records={}
        for key,args in {
            'cuModuleLoadData':[C.POINTER(PTR),PTR],
            'cuModuleUnload':[PTR],
            'cuModuleGetFunction':[C.POINTER(PTR),PTR,C.c_char_p],
            'cuFuncGetAttribute':[C.POINTER(C.c_int),C.c_int,PTR],
            'cuFuncGetParamInfo':[PTR,SZ,C.POINTER(SZ),C.POINTER(SZ)],
            'cuLaunchKernel':[PTR]+[UINT]*7+[PTR,C.POINTER(PTR),C.POINTER(PTR)],
            'cuDriverGetVersion':[C.POINTER(C.c_int)],
        }.items():
            func=getattr(self.cu,key)
            func.restype=C.c_int
            func.argtypes=args
        v=C.c_int()
        self.check(self.cu.cuDriverGetVersion(C.byref(v)),'version')
        self.version=v.value

    @staticmethod
    def check(rc, label):
        if rc:
            raise RuntimeError(f'{label} returned CUDA error {rc}')

    def get(self,name):
        if name in self.modules:
            return self.modules[name][1]
        if name in V1_NAMES:
            p=PROFILES[name]
            data=checked_image(name,(self.legacy/(V1_NAMES[name]+'.cubin')).read_bytes())
        else:
            p=profile(name)[0]
            data=checked_small_image(name,(ROOT/'out'/(name+'.cubin')).read_bytes())
        module,fn=PTR(),PTR()
        self.check(self.cu.cuModuleLoadData(C.byref(module),C.c_char_p(data)), 'load')
        try:
            self.check(self.cu.cuModuleGetFunction(C.byref(fn),module,p.entry.encode()),'entry')
            attrs={}
            for tag,i in [('threads',0),('shared',1),('regs',4),('binary',6)]:
                v=C.c_int()
                self.check(self.cu.cuFuncGetAttribute(C.byref(v),i,fn),tag)
                attrs[tag]=v.value
            params=[]
            for idx in range(len(p.arg_sizes)):
                off,w=SZ(),SZ()
                self.check(self.cu.cuFuncGetParamInfo(fn,idx,C.byref(off),C.byref(w)),'param')
                params.append((off.value,w.value))
            verify_layout(p,params,attrs)
        except Exception:
            self.cu.cuModuleUnload(module)
            raise
        self.records[name]=dict(attributes=attrs, params=params, sha256=digest(data))
        self.modules[name]=(module,fn)
        return fn

    def bind(self,mode,*ts,causal=0,old=False,generic=False,check_inputs=True):
        torch=self.torch
        require(mode in ARGS and len(ts)==len(ARGS[mode]),'arity')
        require(torch.cuda.current_device()==self.device,'CUDA device')
        require(ts[0].ndim==2,'matrix')
        b,n=ts[0].shape
        name,grid,scalars=plan(mode,b,n,causal,old,generic)
        for t in ts:
            require(t.dtype==torch.float32 and t.layout==torch.strided and t.is_cuda and
                    t.get_device()==self.device and t.is_contiguous() and t.shape==(b,n)
                    and not t.is_neg() and not t.requires_grad,'tensor metadata')
        ptrs=[t.data_ptr() for t in ts]
        ranges(ptrs,4*b*n)
        if check_inputs:
            validate_values(dict(zip(ARGS[mode],ts)))
        fn=self.get(name)
        args=[C.c_uint64(x) for x in ptrs]+[UINT(x) for x in scalars]
        require([C.sizeof(x) for x in args]==[w for o,w in self.records[name]['params']], 'ABI')
        arr=(PTR*len(args))(*map(C.addressof,args))
        stream=torch.cuda.current_stream()
        launch=self.cu.cuLaunchKernel
        config=(fn,grid,1,1,256,1,1,0,stream.cuda_stream,arr,None)
        def submit(_hold=(ts,args,stream)):
            self.check(launch(*config),name)
        return submit

    def close(self):
        self.torch.cuda.synchronize()
        for mod,fn in self.modules.values():
            self.check(self.cu.cuModuleUnload(mod),'unload')
        self.modules.clear()
