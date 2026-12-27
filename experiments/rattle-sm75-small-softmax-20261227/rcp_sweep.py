# SPDX-License-Identifier: Apache-2.0
"""Test every binary32 denominator in [1,4096] on one sm_75 device.
Use the original step1 probe image with known digest, and compare both
reciprocals with a CPU integer oracle in chunks. No result interpolation.
"""
from pathlib import Path
import argparse, json, hashlib
import ctypes as C
import torch
import numpy as np
from driver import Driver, PTR, UINT, ROOT, require, digest

PROBE_SHA='273a3841207a3f30c5ab5e49340c359280aabb4071fece7275a2e3698a3c1645'


def sample():
    a=np.concatenate([np.arange(1,4097,dtype=np.float32),
        np.linspace(1.,4096.,400000,dtype=np.float32),
        np.logspace(0,3.612,100000,dtype=np.float32),
        np.float32(1.)+np.arange(20192,dtype=np.float32)*np.float32(2**-23)])
    return np.sort(a.clip(1,4096)).view(np.uint32)


def all_bits():
    for a in range(0x3f800000,0x45800001,1<<20):
        yield np.arange(a,min(0x45800001,a+(1<<20)),dtype=np.uint32)


def nearest(bits):
    # RN(2**47 / m) is the target significand, including carry at powers of two.
    m=(bits & 0x7fffff).astype(np.int64) + (1<<23)
    q,r=np.divmod(1<<47,m)
    q+=((2*r>m) | ((2*r==m)&((q&1)!=0)))
    return (((253-(bits>>23).astype(np.int64))<<23)+q-(1<<23)).astype(np.uint32)


def sweep(driver,fn,iterator):
    stats=[dict(max_rel=-1,max_steps=-1,different=0) for _ in range(2)]
    hashes=[hashlib.sha256(),hashlib.sha256()]
    inputs=hashlib.sha256()
    n=0
    for bits in iterator:
        inputs.update(bits.tobytes())
        x=bits.view(np.float32)
        tx=torch.from_numpy(x).cuda()
        ts=[tx]+[torch.full_like(tx,float('nan')) for _ in range(3)]
        args=[C.c_uint64(t.data_ptr()) for t in ts]+[UINT(len(x))]
        arr=(PTR*5)(*map(C.addressof,args))
        stream=torch.cuda.current_stream()
        driver.check(driver.cu.cuLaunchKernel(fn,(len(x)+255)//256,1,1,256,1,1,0,
                        stream.cuda_stream,arr,None),'RCP probe')
        stream.synchronize()
        ref=nearest(bits)
        for j,t in enumerate(ts[2:]):
            y=t.cpu().numpy()
            hashes[j].update(y.tobytes())
            prod=x.astype('d')*y.astype('d')
            require(((prod>=.5)&(prod<=2)).all(),'nonfinite or inaccurate output')
            rel=np.abs(prod-1.)
            steps=np.abs(y.view(np.uint32).astype(np.int64)-ref)
            k=int(np.argmax(rel))
            h=int(np.argmax(steps))
            stat=stats[j]
            if rel[k]>stat['max_rel']:
                stat.update(max_rel=float(rel[k]),x_rel=float(x[k]),y_rel=float(y[k]))
            if steps[h]>stat['max_steps']:
                stat.update(max_steps=int(steps[h]),x_steps=float(x[h]),y_steps=float(y[h]))
            stat['different']+=int(np.count_nonzero(steps))
        n+=len(bits)
    for j in range(2):
        stats[j]['sha256']=hashes[j].hexdigest()
    return dict(n=n,input_sha256=inputs.hexdigest(),approx=stats[0],rn=stats[1])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('probe',type=Path)
    args=parser.parse_args()
    image=args.probe.read_bytes()
    require(digest(image)==PROBE_SHA,'unrecognised probe')
    d=Driver('.')
    mod=PTR()
    fn=PTR()
    d.check(d.cu.cuModuleLoadData(C.byref(mod),C.c_char_p(image)),'load probe')
    try:
        d.check(d.cu.cuModuleGetFunction(C.byref(fn),mod,b'probe_ex2_rcp'),'probe')
        result=dict(device=torch.cuda.get_device_name(),driver=d.version,probe=PROBE_SHA,
                    sample=sweep(d,fn,[sample()]),domain=sweep(d,fn,all_bits()))
        require(result['domain']['n']==100663297 and result['sample']['n']==524288,'count')
        (ROOT/'rcp.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result),flush=True)
    finally:
        d.check(d.cu.cuModuleUnload(mod),'unload probe')


if __name__=='__main__':
    main()
