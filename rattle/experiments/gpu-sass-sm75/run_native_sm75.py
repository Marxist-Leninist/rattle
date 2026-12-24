#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Strictly bounded scalar native cubin validation, exact oracle-approved binaries only."""
import ctypes as C,hashlib,json,os,pathlib,struct,subprocess,time
P=pathlib.Path
CASES={
 'store-305419896.cubin':('store',0x12345678,'bbd9701eca7f3921b21c1eb6b2719ce68172c8281a2294fcd364d09cf3357b04'),
 'store-4294967295.cubin':('store',0xffffffff,'6dfddacd0dbc3ebee96f36e7155e22933c4483795c47e6eb0ae46b3c3a517855'),
 'add-305419896.cubin':('add',0x12345678,'219239ef22724871813d9b29eed3a6e7c74f5243b4f1a2ed9051540bdee31a58'),
 'add-4294967295.cubin':('add',0xffffffff,'5768bc2d3dab59889ebd5fab95b360c169ea48858331ef5fcdf27a57e1d72f76')
}
def gpu_idle():
    smi='nvidia-smi.exe' if os.name=='nt' else 'nvidia-smi'
    opts={'creationflags':0x08000000} if os.name=='nt' else {}
    row=subprocess.check_output([smi,'--query-gpu=utilization.gpu,memory.used,temperature.gpu','--format=csv,noheader,nounits'],timeout=4,text=True,**opts).strip().splitlines()
    if len(row)!=1:raise RuntimeError('expected exactly one GPU')
    util,mem,temp=map(int,row[0].split(','))
    if util>5 or mem>128 or temp>=70:raise RuntimeError('GPU not idle / too hot; refuse')
    return [util,mem,temp]
def guard(blocks,threads,bytes_,addr):
    return blocks==threads==1 and bytes_>=4 and 0<addr<=2**64-5 and addr%4==0
def main():
    root=P(__file__).resolve().parent
    cases={k:((root/k).read_bytes(),*v) for k,v in CASES.items()}
    for name,(data,mode,k,sha) in cases.items():
        assert hashlib.sha256(data).hexdigest()==sha and len(data)==2472
    malformed=[(2,1,4,4),(1,2,4,4),(1,1,3,4),(1,1,4,5),(1,1,4,2**64-4),(1,1,4,0)]
    assert all(not guard(*c) for c in malformed)
    before=gpu_idle();print('fresh admission',before,flush=True)
    cuda=C.WinDLL('nvcuda.dll') if os.name=='nt' else C.CDLL('libcuda.so.1')
    I,U,V,Q,S=C.c_int,C.c_uint,C.c_void_p,C.c_uint64,C.c_size_t
    def call(n,tys,*a):
        f=getattr(cuda,n); f.argtypes=tys;f.restype=I;r=f(*a)
        if r:raise RuntimeError(f'{n} rc={r}')
    dev=I();ctx=V();driver=I();maj=I();minor=I();name=C.create_string_buffer(128)
    call('cuInit',[U],0);call('cuDeviceGet',[C.POINTER(I),I],C.byref(dev),0)
    call('cuDriverGetVersion',[C.POINTER(I)],C.byref(driver))
    call('cuDeviceGetName',[V,I,I],name,128,dev)
    for atr,b in [(75,maj),(76,minor)]:call('cuDeviceGetAttribute',[C.POINTER(I),I,I],C.byref(b),atr,dev)
    assert (maj.value,minor.value)==(7,5)
    print('DEVICE',name.value.decode(),driver.value,flush=True)
    call('cuCtxCreate_v2',[C.POINTER(V),U,I],C.byref(ctx),0,dev)
    ptr=Q();res=[];t=time.monotonic()
    try:
        call('cuMemAlloc_v2',[C.POINTER(Q),S],C.byref(ptr),12)
        dest=Q(ptr.value+4);assert guard(1,1,4,dest.value)
        for file,(data,mode,k,sha) in cases.items():
            mod=V();fn=V();image=C.create_string_buffer(data)
            call('cuModuleLoadData',[C.POINTER(V),V],C.byref(mod),image)
            try:
                call('cuModuleGetFunction',[C.POINTER(V),V,C.c_char_p],C.byref(fn),mod,(mode+'_u32').encode())
                inputs=[None] if mode=='store' else [0,1,0xffffffff,0x80000000,0x12345678]
                for src in inputs:
                    original=struct.pack('<III',0xa5a5a5a5,0x0badbeef,0x5a5a5a5a)
                    call('cuMemcpyHtoD_v2',[Q,V,S],ptr,C.create_string_buffer(original),12)
                    vals=[dest] if src is None else [dest,U(src)]
                    params=(V*len(vals))(*[C.cast(C.byref(v),V) for v in vals])
                    assert guard(1,1,4,dest.value)
                    call('cuLaunchKernel',[V,U,U,U,U,U,U,U,V,C.POINTER(V),C.POINTER(V)],fn,1,1,1,1,1,1,0,None,params,None)
                    call('cuCtxSynchronize',[])
                    output=C.create_string_buffer(12)
                    call('cuMemcpyDtoH_v2',[V,Q,S],output,ptr,12)
                    left,value,right=struct.unpack('<III',output.raw)
                    expected=k if src is None else (src+k)&0xffffffff
                    assert (left,value,right)==(0xa5a5a5a5,expected,0x5a5a5a5a),(file,src,(left,value,right),expected)
                    res.append({'file':file,'src':src,'result':value,'expected':expected,'sentinels_preserved':True})
            finally:call('cuModuleUnload',[V],mod)
    finally:
        if ptr.value:call('cuMemFree_v2',[Q],ptr)
        call('cuCtxDestroy_v2',[V],ctx)
    after=gpu_idle()
    receipt={'status':'pass','device':name.value.decode(),'driver':driver.value,'gpu_before':before,'gpu_after':after,'scalar_launches':len(res),'sentinels_preserved':2*len(res),'invalid_launches_rejected_host_only':len(malformed),'wall_s':time.monotonic()-t,'cases':res}
    print(json.dumps(receipt),flush=True)
if __name__=='__main__':main()
