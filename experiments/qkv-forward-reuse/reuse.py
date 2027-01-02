# SPDX-License-Identifier: Apache-2.0
"""Owned forward weights for a packed 1,024-wide QKV training operator."""
import ctypes as C
import torch

D = 1024
PACK_BYTES = 3 * D * D * 4
MAX_ROWS = 2048

def model(rows, live):
    if not (1 <= rows <= MAX_ROWS and 1 <= live <= 72):
        raise ValueError("outside the certified shape envelope")
    return dict(backward_flops=12*rows*D*D, packed_gradient_bytes=12*D*rows,
                retained_bytes=PACK_BYTES*live, tensors_bytes=PACK_BYTES*(live+1)+12*D*rows,
                old_backward_gemms=6, joined_backward_gemms=2, reuse_backward_gemms=2,
                old_backward_casts=3, joined_backward_casts=1, reuse_backward_casts=0)

def choose(library, rows, live, tensor_budget, measurements, *, inplace_ok, gradient_ok, headroom_ok, heldout_ok):
    """No extrapolation: measurements are paired block times for the current shape and device."""
    n=len(measurements)
    if n<9 or n>10000:return False
    args=[rows,live,tensor_budget]
    if any(type(x)!=int or not 0<x<2**64 for x in args):return False
    if not all(flag is True for flag in (inplace_ok,gradient_ok,headroom_ok,heldout_ok)):return False
    if any(len(item)!=2 or any(type(v)!=int or not 1<=v<=10**9 for v in item) for item in measurements):return False
    old,new=map(sorted,zip(*measurements))
    # Cut off the slowest and fastest quintiles symmetrically. Use the adverse endpoints.
    old_lo, new_hi = old[n//5], new[-1-n//5]
    f=library.qkv_pick
    f.argtypes=[C.c_uint64]*7;f.restype=C.c_uint64
    return f(rows,live,tensor_budget,old_lo,new_hi,n,1)==1

def _check(h,weights):
    if h.ndim != 3 or h.shape[-1]!=D or h.dtype!=torch.float32 or not 1<=h.numel()//D<=MAX_ROWS:
        raise ValueError("expected 1..2048 hidden rows of width 1024")
    if len(weights)!=3 or any(w.device!=h.device or w.dtype!=torch.float16 or w.shape!=(D,D)
                              or not w.is_contiguous() for w in weights):
        raise ValueError("expected three contiguous FP16 projection matrices")

def _packed(ws,drv):
    if drv is None:
        return torch.cat(ws,0).t().to(torch.float32).contiguous()
    # Write straight into a new activation. Never save a view of the driver's reusable scratch.
    if not (ws[0].is_cuda and drv.available and ws[0].device.index==torch.cuda.current_device()):
        raise ValueError("wrong CUDA context or unavailable Rattle driver")
    owned=torch.empty((D,3*D),device=ws[0].device,dtype=torch.float32)
    launch=getattr(drv,'_launch_raw',None) or drv._launch
    launch("rattle_vg_fp16_to_fp32_qkv_transpose_sm75",32,32,3,32,8,1,
                [C.c_uint64(x.data_ptr()) for x in (owned,*ws)]+[C.c_uint32(D),C.c_uint32(D)])
    return owned

class SavedProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx,h,q,k,v,drv):
        _check(h,(q,k,v))
        wt=_packed((q,k,v),drv)
        # Keep the original version counters for the usual in-place modification check.
        ctx.save_for_backward(h,q,k,v,wt)
        return torch.mm(h.reshape(-1,D),wt).view(*h.shape[:2],3*D).split(D,-1)
    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx,dq,dk,dv):
        h,q,k,v,wt=ctx.saved_tensors
        gh=torch.cat((dq,dk,dv),dim=-1).reshape(-1,3*D)
        dx=torch.mm(gh,wt.t()).view_as(h)
        dw=torch.mm(gh.t(),h.reshape(-1,D)).to(q.dtype)
        return dx,*dw.chunk(3,0),None

def dispatch(original, enabled, h, q, k, v, drv):
    if not enabled or not h.is_cuda or not getattr(drv,'available',False):
        return original(h,q,k,v,drv)
    try:_check(h,(q,k,v))
    except ValueError:return original(h,q,k,v,drv)
    if h.device.index!=torch.cuda.current_device():return original(h,q,k,v,drv)
    if not callable(getattr(drv,'_launch_raw',None) or getattr(drv,'_launch',None)):
        return original(h,q,k,v,drv)
    return SavedProjection.apply(h,q,k,v,drv)

def paired_trial(incumbent, contender, run, repeats=13):
    """run(fn) must synchronize and return one positive integer time in ns. Discard warm-up."""
    if type(repeats)!=int or not 9<=repeats<=10000:raise ValueError("paired run count")
    run(incumbent);run(contender)
    times=[]
    for i in range(repeats):
        f=[incumbent,contender]
        if i%2:f.reverse()
        pair=[run(fn) for fn in f]
        if i%2:pair.reverse()
        times.append(pair)
    return times
