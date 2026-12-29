#!/usr/bin/env python3
"""Pinned CUDA-driver parity test for pack_and_admit; default is CPU-only.
GPU mode must be launched only by the device owner on a qualified idle device.
Does not train, install, load a model, change graphics state, or time a whole GEMM.
"""
import argparse, ctypes as C, hashlib, json, random, struct, sys
from pathlib import Path
PIN = {(7,5):"2b751337f7007f1b772c62e56c57dd64a457685139ecb74f5bb9342ce6e92040",
       (8,7):"ff0df6ae104a7b6a3ba3673a4025ed7cdbb4ce4ae6f1bf8cbec09f7e6b5ae265"}
GUARD=64
SIZES=(0,1,2,31,32,33,255,256,257,511,512,513,1024,4096,8193)
def b16(words): return struct.pack("<"+"H"*len(words),*words)
def row_ref(row):
    ex=[(w>>7)&255 for w in row]
    normals=[e for e in ex if 0<e<255]
    flag=(1 if 255 in ex else 0)|(2 if any(e==0 and w&127 for w,e in zip(row,ex)) else 0)
    flag|=4 if normals and max(normals)-min(normals)>18 else 0
    flag|=8 if not row else 0
    scale=max(normals)-131 if normals else 0
    if flag: return scale,flag,None
    # Independent conversion through exact binary32 input then binary16 RN-even.
    out=[]
    for w in row:
        val=struct.unpack("<f",struct.pack("<I",w<<16))[0]
        bits=struct.unpack("<H",struct.pack("<e",val*2.0**(-scale)))[0]
        out.append(bits)
    return scale,flag,out
def row_bits(row):
    es=[(w>>7)&255 for w in row]
    ns=[e for e in es if 0<e<255]
    mx=max(ns,default=0);mn=min(ns,default=255)
    f=int(any(e==255 for e in es))|2*int(any(e==0 and (w&127)!=0 for w,e in zip(row,es)))|4*int(bool(mx) and mx-mn>18)|8*int(len(row)==0)
    return (mx-131 if mx else 0),f,None if f else [(w&32768) if e==0 else (w&32768)|((19-(mx-e))<<10)|((w&127)<<3) for w,e in zip(row,es)]
def fixture(k):
    r=random.Random(0x5A17+k)
    rows=[[0 if i%2==0 else 32768 for i in range(k)]]
    for e in (1,19,127,236,254):
        rows.append([((r.randrange(2)<<15)|(max(1,e-r.randrange(min(18,e-1)+1))<<7)|r.randrange(128)) for _ in range(k)])
    if k:
        for pos in sorted(set([0,k-1,*[i for i in (31,32,255,256,511,512) if i<k]])):
            for bad in (0x7f80,0x7f81,0x8001,0x3700):
                a=[0x4080]*k;a[pos]=bad;rows.append(a)
        if k>=2: rows.append([0x0080,0x7f7f]+[0]*(k-2))
    return rows
def buffers(rows,k):
    n=len(rows); x=b16([w for row in rows for w in row]); y0=b16([0xa55a]*(n*k))
    ex0=bytes([0x3c])*(4*n); fl0=bytes([0xc3])*(4*n)
    y=bytearray(y0); ex=bytearray(); fl=bytearray(); valid=0
    for i,row in enumerate(rows):
        scale,flag,vals=row_ref(row)
        assert (scale,flag,vals)==row_bits(row),(k,i)
        ex+=struct.pack("<i",scale);fl+=struct.pack("<I",flag)
        if vals is not None:
            valid+=1;y[2*i*k:2*(i+1)*k]=b16(vals)
    guard=lambda payload: bytes([0x6d])*GUARD+payload+bytes([0xb7])*GUARD
    return list(map(guard,(x,y0,ex0,fl0))),list(map(guard,(x,bytes(y),bytes(ex),bytes(fl)))),valid
def compare(expected,actual):
    if len(actual)!=len(expected):raise AssertionError("buffer count")
    for i,(a,b) in enumerate(zip(expected,actual)):
        if a!=b:
            p=next((j for j,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))
            raise AssertionError(f"buffer {i}, byte {p}, expected length {len(a)}, actual {len(b)}")
def selftest():
    rows=valid=words=mutants=0
    for k in SIZES:
        f=fixture(k);a,b,v=buffers(f,k);compare(b,b)
        rows+=len(f);valid+=v;words+=v*k
        for j in range(4):
            for i in set((0,len(b[j])-1,GUARD if len(b[j])>2*GUARD else GUARD-1)):
                m=[*b];q=bytearray(m[j]);q[i]^=1;m[j]=bytes(q)
                try:compare(b,m)
                except AssertionError:mutants+=1
                else:raise AssertionError("mutation accepted")
    return dict(mode="cpu_oracle_only",rows=rows,valid=valid,invalid=rows-valid,valid_words=words,canary_or_payload_mutants_rejected=mutants,shapes=list(SIZES))
class Driver:
    def __init__(self,index,cubin):
        self.lib=C.WinDLL("nvcuda.dll") if sys.platform=="win32" else C.CDLL("libcuda.so.1")
        self.u64=C.c_uint64; self.i=C.c_int;self.u=C.c_uint;self.p=C.c_void_p
        self.call("cuInit",[self.u],0)
        dev=self.i();self.call("cuDeviceGet",[C.POINTER(self.i),self.i],C.byref(dev),index)
        major=self.i();minor=self.i()
        self.call("cuDeviceGetAttribute",[C.POINTER(self.i),self.i,self.i],C.byref(major),75,dev)
        self.call("cuDeviceGetAttribute",[C.POINTER(self.i),self.i,self.i],C.byref(minor),76,dev)
        self.cc=(major.value,minor.value); digest=hashlib.sha256(cubin.read_bytes()).hexdigest()
        if PIN.get(self.cc)!=digest:raise RuntimeError("device capability or cubin digest mismatch")
        self.ctx=self.p();self.mod=self.p()
        self.call("cuCtxCreate_v2",[C.POINTER(self.p),self.u,self.i],C.byref(self.ctx),0,dev)
        try:
            self.call("cuModuleLoad",[C.POINTER(self.p),C.c_char_p],C.byref(self.mod),str(cubin).encode())
            self.fn=self.p();self.call("cuModuleGetFunction",[C.POINTER(self.p),self.p,C.c_char_p],C.byref(self.fn),self.mod,b"rattle_sm75_pack_and_admit")
        except Exception:
            self.close();raise
    def call(self,name,types,*args):
        f=getattr(self.lib,name);f.argtypes=types;f.restype=self.i if hasattr(self,"i") else C.c_int
        rc=f(*args)
        if rc:raise RuntimeError(f"{name}: CUDA {rc}")
    def close(self):
        try:
            if self.mod.value:self.call("cuModuleUnload",[self.p],self.mod)
        finally:
            if self.ctx.value:self.call("cuCtxDestroy_v2",[self.p],self.ctx)
    def run(self,inputs,n,k):
        dp=[];u64,p,u=self.u64,self.p,self.u
        try:
            for data in inputs:
                d=u64();self.call("cuMemAlloc_v2",[C.POINTER(u64),C.c_size_t],C.byref(d),len(data));dp.append(d)
                host=C.create_string_buffer(data);self.call("cuMemcpyHtoD_v2",[u64,p,C.c_size_t],d,host,len(data))
            args=[u64(d.value+GUARD) for d in dp]+[u(k)]
            params=(p*5)(*[C.cast(C.byref(v),p) for v in args])
            self.call("cuLaunchKernel",[p,u,u,u,u,u,u,u,p,C.POINTER(p),p],self.fn,n,1,1,256,1,1,0,None,params,None)
            self.call("cuCtxSynchronize",[])
            result=[]
            for d,data in zip(dp,inputs):
                buf=C.create_string_buffer(len(data));self.call("cuMemcpyDtoH_v2",[p,u64,C.c_size_t],buf,d,len(data));result.append(buf.raw)
            return result
        finally:
            for d in reversed(dp):self.call("cuMemFree_v2",[u64],d)
def main():
    a=argparse.ArgumentParser();a.add_argument("--gpu",action="store_true");a.add_argument("--device",type=int);a.add_argument("--cubin",type=Path);opt=a.parse_args()
    stats=selftest()
    if not opt.gpu:
        if opt.device is not None or opt.cubin is not None:a.error("GPU args require explicit --gpu")
        print(json.dumps(stats));return
    if opt.device is None or opt.device<0 or opt.cubin is None:a.error("--gpu requires explicit device and cubin")
    d=Driver(opt.device,opt.cubin)
    try:
        for k in SIZES:
            rows=fixture(k);inputs,expected,_=buffers(rows,k);actual=d.run(inputs,len(rows),k);compare(expected,actual)
        stats.update(mode="cuda_driver_physical_parity",compute_capability=list(d.cc),cubin_sha256=hashlib.sha256(opt.cubin.read_bytes()).hexdigest(),all_payloads_and_guards_exact=True)
        print(json.dumps(stats))
    finally:d.close()
if __name__=="__main__":main()

