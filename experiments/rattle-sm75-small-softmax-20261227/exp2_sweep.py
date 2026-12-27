# SPDX-License-Identifier: Apache-2.0
"""Interval oracle for every negative binary32 EX2 input in [-150,0]."""
from pathlib import Path
import math, tempfile, subprocess, argparse, ctypes as C, hashlib, json, struct
import numpy as np
ROOT=Path(__file__).resolve().parent
END=0x43160001  # include -150, start at -0
STEP=1<<21


def require(ok,why):
    if not ok:
        raise ValueError(why)


def tables():
    # Bound 2**(-2**-k) by iterated square roots. Both endpoints use integer arithmetic.
    r=1<<160
    lo=hi=r//2
    roots=[]
    for k in range(48):
        lo=math.isqrt(lo*r)
        hi=math.isqrt(hi*r)+1
        roots.append((lo,hi))
    t=[]
    for group in range(4):
        levels=[(r,r)]
        for x,y in reversed(roots[group*12:(group+1)*12]):
            levels+=[(a*x//r,(b*y+r-1)//r) for a,b in levels]
        for a,b in levels:
            l,h=a>>98,(b+(1<<98)-1)>>98
            require((1<<61)<=l<=h<=(1<<62) and h-l<=2,'integer table')
            t.extend([l,h])
    return np.array(t,dtype=np.uint64)


def compare(cpu,gpu=None):
    table=tables()
    ref=hashlib.sha256()
    hw=hashlib.sha256()
    hist={}
    worst=-1
    witness=None
    flips=bad_zero=0
    prev=None
    for start in range(0,END,STEP):
        count=min(STEP,END-start)
        out=np.empty(count,dtype=np.uint32)
        require(cpu(start,count,table.ctypes.data,out.ctypes.data)==0,'ambiguous rounding interval')
        ref.update(out.tobytes())
        if gpu is not None:
            data=gpu(start,count)
            hw.update(data.tobytes())
            require(bool((data<=0x3f800001).all()),'negative, nonfinite or >1+ulp')
            flips+=int(np.count_nonzero(data[1:]>data[:-1]))
            if prev is not None:
                flips+=int(data[0]>prev)
            prev=data[-1]
            bad_zero+=int(np.count_nonzero((out==0)&(data!=0)))
            diff=np.abs(out.astype(np.int64)-data)
            d=int(diff.max())
            if d>worst:
                k=int(np.argmax(diff))
                worst=d
                witness=[hex(start+k+2**31),hex(int(data[k])),hex(int(out[k]))]
            require(d<32,'model invalid')
            for j,n in enumerate(np.bincount(diff)):
                hist[j]=hist.get(j,0)+int(n)
    result=dict(count=END,rn_ftz_sha256=ref.hexdigest(),ambiguous_intervals=0,
                normal_inputs=0x42fc0001,ftz_inputs=END-0x42fc0001,
                table_sha256=hashlib.sha256(table.tobytes()).hexdigest())
    if gpu is not None:
        result.update(hardware_sha256=hw.hexdigest(),max_steps=worst,witness=witness,
                      distance_histogram=hist,monotonicity_violations=flips,nonzero_ftz=bad_zero)
    return result


def device(probe):
    from driver import Driver,PTR,UINT,digest
    from rcp_sweep import PROBE_SHA
    import torch
    image=Path(probe).read_bytes()
    require(digest(image)==PROBE_SHA,'probe digest')
    d=Driver('.')
    mod,fn=PTR(),PTR()
    d.check(d.cu.cuModuleLoadData(C.byref(mod),C.c_char_p(image)),'load probe')
    d.check(d.cu.cuModuleGetFunction(C.byref(fn),mod,b'probe_ex2_rcp'),'probe')
    ts=[torch.empty(STEP,dtype=torch.float32,device='cuda') for _ in range(4)]
    def run(start,count):
        x=np.arange(start+2**31,start+2**31+count,dtype=np.uint32)
        ts[0][:count].copy_(torch.from_numpy(x.view('f')))
        ts[1].fill_(float('nan'))
        args=[C.c_uint64(t.data_ptr()) for t in ts]+[UINT(count)]
        arr=(PTR*5)(*map(C.addressof,args))
        stream=torch.cuda.current_stream()
        d.check(d.cu.cuLaunchKernel(fn,(count+255)//256,1,1,256,1,1,0,
                        stream.cuda_stream,arr,None),'EX2 probe')
        stream.synchronize()
        return ts[1][:count].cpu().numpy().view(np.uint32)
    def close():
        d.check(d.cu.cuModuleUnload(mod),'unload')
    return run,close,dict(device=torch.cuda.get_device_name(),driver=d.version,probe=PROBE_SHA)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--probe',help='optional sm_75 probe cubin for physical comparison')
    a=parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        so=Path(tmp)/'oracle.so'
        subprocess.run(['cc','-O3','-Wall','-Wextra','-Werror','-fPIC','-shared',
                        str(ROOT/'exp2_oracle.c'),'-o',str(so)],check=True)
        cpu=C.CDLL(str(so)).oracle
        cpu.argtypes=[C.c_uint32,C.c_uint32,C.c_void_p,C.c_void_p]
        cpu.restype=C.c_int
        gpu,close,info=device(a.probe) if a.probe else (None,lambda:None,{})
        try:
            info.update(compare(cpu,gpu))
        finally:
            close()
        print(json.dumps(info,indent=2))


if __name__=='__main__':
    main()
