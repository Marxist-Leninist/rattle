#!/usr/bin/env python3
# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Device parity, guards and timing for the two Rattle kernels. Run on a Jetson Orin."""
from pathlib import Path
import argparse, ctypes as C, hashlib, json, statistics

def check(rv, op):
    if rv != 0:
        raise RuntimeError(f"{op} failed with CUDA status {rv}")

def verify(test, why):
    if not test:
        raise RuntimeError(why)

class Kernels:
    def __init__(self, path):
        import torch
        verify(torch.cuda.get_device_capability() == (8,7), "SM87 required")
        torch.empty(1,device="cuda")
        self.lib = C.CDLL("libcuda.so.1")
        self.module = C.c_void_p()
        check(self.lib.cuModuleLoad(C.byref(self.module), C.c_char_p(str(path.resolve()).encode())), "load")
        self.functions = {}
        for k in ("scale_to_bf16", "scale_qk_64x1024"):
            handle = C.c_void_p()
            check(self.lib.cuModuleGetFunction(C.byref(handle), self.module, k.encode()), "kernel "+k)
            self.functions[k] = handle

    def call(self, name, count, params):
        import torch
        p = [*params,C.c_uint32(count)]
        args = (C.c_void_p*len(p))(*[C.addressof(a) for a in p])
        # Include a redundant block to exercise the out-of-range guard, even for a full tile.
        stream = C.c_void_p(torch.cuda.current_stream().cuda_stream)
        check(self.lib.cuLaunchKernel(self.functions[name],(count+255)//256+1,1,1,256,1,1,0,stream,args,None),"launch")

    def close(self):
        import torch
        torch.cuda.synchronize()
        check(self.lib.cuModuleUnload(self.module),"unload")

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("cubin",type=Path)
    ap.add_argument("--sha256",help="verify an expected locally assembled binary before loading")
    args=ap.parse_args()
    digest=hashlib.sha256(args.cubin.read_bytes()).hexdigest()
    if args.sha256:
        verify(digest==args.sha256,"CUBIN hash mismatch")
    import torch
    torch.cuda.set_device(0)
    d=Kernels(args.cubin)
    torch.manual_seed(81073)
    def ptr(t):
        return C.c_uint64(t.data_ptr())
    @torch.no_grad()
    def parity():
        sizes = (0,1,2,127,255,256,257,32768,524288)
        for pairs in sizes:
            n=pairs*2
            x=torch.randn(n+1024,dtype=torch.float32,device="cuda")
            x[:10]=torch.tensor([0.,-0.,1.,-1.,1.00390625,1.01171875,1e-39,-1e-39,3e35,-3e35],device="cuda")
            for scale in (1.,.125,-.75):
                y=torch.full_like(x,3.,dtype=torch.bfloat16)
                d.call("scale_to_bf16",pairs,[ptr(x),ptr(y),C.c_float(scale)])
                z=(x[:n]*scale).bfloat16()
                verify(torch.equal(y[:n].view(torch.int16),z.view(torch.int16)),"lane order or rounding")
                verify(bool((y[n:]==3.).all()),"scale canary")
        for heads in (1,3,16):
            n=heads*65536
            x=torch.randn(n+1024,device="cuda")
            y=torch.full_like(x,3.,dtype=torch.bfloat16)
            peaks=torch.linspace(50.,250.,heads,device=x.device)
            scales=(100./peaks.clamp_min(100.)).sqrt()
            expected=x.clone()
            expected[:n].view(heads,-1).mul_(scales[:,None])
            d.call("scale_qk_64x1024",n//2,[ptr(x),ptr(y),ptr(scales)])
            verify(torch.equal(expected.view(torch.int32),x.view(torch.int32)),"FP32 master update or canary")
            verify(torch.equal(expected[:n].bfloat16().view(torch.int16),y[:n].view(torch.int16)),"BF16 QK")
            verify(bool((y[n:]==3.).all()),"QK canary")
        x=torch.randn(16,64,1024,device="cuda")
        y=torch.empty_like(x,dtype=torch.bfloat16)
        factors=torch.linspace(.9999,1.,16,device=x.device)
        params=[ptr(x),ptr(y),ptr(factors)]
        def native():
            d.call("scale_qk_64x1024",x.numel()//2,params)
        def eager():
            x.mul_(factors[:,None,None])
            y.copy_(x)
        def timer(fn):
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(50):fn()
            b.record()
            b.synchronize()
            return a.elapsed_time(b)/50
        for fn in [native,eager]:timer(fn)
        times={"rattle":[],"eager":[]}
        for i in range(7):
            methods=[("rattle",native),("eager",eager)]
            for key,fn in (methods[::-1] if i%2 else methods):
                times[key].append(timer(fn))
        return dict(exact=True,scale_cases=len(sizes)*3,head_counts=[1,3,16],
                    median_ms={k:statistics.median(v) for k,v in times.items()},timings_ms=times)
    try:
        result=parity()
        print(json.dumps(dict(device=torch.cuda.get_device_name(),sha256=digest,**result)))
    finally:
        d.close()

if __name__=="__main__":
    main()
