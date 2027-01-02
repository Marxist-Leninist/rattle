# SPDX-License-Identifier: Apache-2.0
"""CPU tests for activations, gradients, version counters, eligibility and proof replay."""
from pathlib import Path
import argparse,json,hashlib,ctypes as C,os,time
os.environ['CUDA_VISIBLE_DEVICES']=''
import torch
from reuse import dispatch,SavedProjection,choose,model,paired_trial
def matrix(rows):
    # Strided input exercises a separate contiguous gradient packing path.
    h=torch.randn(1,rows,2048)[:,:,::2].requires_grad_()
    w=tuple((torch.randn(1024,1024)*.01).half().requires_grad_() for _ in range(3))
    ref=[h@x.float().t() for x in w]
    out=SavedProjection.apply(h,*w,None)
    grad=tuple(torch.randn_like(x)*.2 for x in ref)
    actual=torch.autograd.grad(out,(h,*w),grad)
    expected=torch.autograd.grad(ref,(h,*w),grad)
    diffs=[]
    for got,want in zip([*out,*actual],[*ref,*expected]):
        torch.testing.assert_close(got.float(),want.float(),atol=3e-5 if got.dtype==torch.float32 else .004,rtol=.0001)
        diffs.append(float((got.detach().float()-want.detach().float()).abs().max()))
    return diffs
def checks():
    torch.manual_seed(452);torch.set_num_threads(2);torch.set_num_interop_threads(1)
    tests={n:matrix(n) for n in (1,7,33,128,512,1024,2048)}
    x=torch.randn(1,1,1024,requires_grad=True)
    w=tuple(torch.zeros(1024,1024,dtype=torch.float16,requires_grad=True) for _ in range(3))
    r=SavedProjection.apply(x,*w,None)
    with torch.no_grad():w[1].add_(1)
    try:r[0].sum().backward()
    except RuntimeError as e:assert 'inplace' in str(e)
    else:raise AssertionError('saved weight version check failed')
    assert dispatch(lambda *args:'original',True,x,*w,None)=='original'
    assert model(1024,12)['tensors_bytes']==176160768
    assert model(2048,72)['tensors_bytes']==943718400
    for dims in ((2049,1),(1,73),(0,2)):
        try:model(*dims)
        except ValueError:continue
        raise AssertionError('bad bounds')
    print(json.dumps(tests))
def host(path):
    f=C.CDLL(str(Path(path).resolve()))
    flags=dict(inplace_ok=True,gradient_ok=True,heldout_ok=True,headroom_ok=True)
    measured=paired_trial(1000,950,lambda value:value)
    assert choose(f,1024,12,176160768,measured,**flags)
    assert not choose(f,1024,12,176160767,measured,**flags)
    assert not choose(f,1024,12,176160768,measured[:8],**flags)
    assert not choose(f,1024,12,176160768,[(1000,981)]*9,**flags)
    assert not choose(f,1024,12,176160768,[(1000,930),(1000,994)]*5,**flags)
    for k in flags:assert not choose(f,1024,12,176160768,measured,**{**flags,k:False})
    print('policy tests passed')
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--library');args=a.parse_args()
    if args.library:host(args.library)
    else:checks()
