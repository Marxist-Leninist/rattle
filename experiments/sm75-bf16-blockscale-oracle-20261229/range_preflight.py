"""Experimental SM75 scaled-BF16 range preflight/reference fallback.

The installed packing PTX targets FP16 biased exponent 19, drops BF16
subnormals and gaps >=19. This optional wrapper routes unsupported inputs
to a FP64 matmul fallback; it is NOT device-qualified or enabled live.
FP64 reduces intermediate overflow/rounding risk, not exact summation.
A host boolean introduces synchronization: benchmark before adoption.
"""
def row_status(words):
    if not words:
        return False, 0
    lo, hi = 255, 0
    for word in words:
        if not isinstance(word, int) or not 0 <= word <= 65535:
            return False, 0
        e, frac = (word >> 7) & 255, word & 127
        if e == 255 or (e == 0 and frac != 0):
            return False, 0
        if e:
            lo, hi = min(lo, e), max(hi, e)
    return (hi == 0 or hi-lo <= 18), (hi-131 if hi else 0)

def pair_status(a_rows, b_rows):
    if not a_rows or not b_rows:
        return False
    a, b = list(map(row_status, a_rows)), list(map(row_status, b_rows))
    if not all(ok for ok, _ in a+b):
        return False
    ea, eb = [v for _,v in a], [v for _,v in b]
    # Conservative exact normal intermediate for nonzero FP32 packed
    # accumulator (a sum of binary16 products, multiple of 2^-48).
    # s >= -78 avoids an intermediate FP32 subnormal before scaling.
    # s <= 240 avoids clipping the two installed shifts.
    return min(ea)+min(eb) >= -78 and max(ea)+max(eb) <= 240

def tensor_row_status(x):
    import torch
    # Reinterpret the actual BF16 storage, including signed zero and subnormals.
    bits = x.contiguous().view(torch.int16).to(torch.int32) & 0xffff
    e, f = (bits >> 7) & 255, bits & 127
    normal = (e > 0) & (e < 255)
    bad_special = (e == 255) | ((e == 0) & (f != 0))
    hi = torch.where(normal,e,0).amax(dim=1)
    lo = torch.where(normal,e,255).amin(dim=1)
    ok = (~bad_special.any(dim=1)) & ((hi == 0) | (hi-lo <= 18))
    exp = torch.where(hi == 0, 0, hi - 131)
    return ok, exp

def qualified_scaled_bf16_mm_nt(backend, a, b, bias=None, out_f32=False):
    import torch
    if a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16:
        raise TypeError("BF16 input required")
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError("matrix shape mismatch")
    if a.device != b.device or not a.is_cuda or not b.is_cuda:
        raise ValueError("same CUDA device required")
    if bias is not None and (bias.device != a.device or bias.dtype != torch.bfloat16
                             or bias.shape != (b.shape[0],)):
        raise ValueError("expected BF16 bias of shape [N]")
    if min(*a.shape,*b.shape) <= 0:
        raise ValueError("empty matrix not qualified")
    # Nonfinite inputs should be surfaced, not silently erased by the packer.
    if not bool((torch.isfinite(a).all() & torch.isfinite(b).all()
                 & (torch.isfinite(bias).all() if bias is not None else torch.ones((),dtype=torch.bool,device=a.device))).item()):
        raise ValueError("nonfinite BF16 input")
    ok_a, ea = tensor_row_status(a)
    ok_b, eb = tensor_row_status(b)
    ok = (ok_a.all() & ok_b.all() & (ea.min()+eb.min() >= -78)
          & (ea.max()+eb.max() <= 240))
    if bool(ok.item()):
        return backend.scaled_bf16_mm_nt(a,b,bias,out_f32=out_f32)
    out = a.double() @ b.double().transpose(0,1)
    if bias is not None:
        out = out + bias.double()
    return out.to(torch.float32 if out_f32 else torch.bfloat16)

if __name__ == "__main__":
    import json
    checked=accepted=rejected=0
    for w in range(65536):
        e=(w>>7)&255; f=w&127
        got,exp=row_status([w]); want=(e!=255 and (e!=0 or f==0))
        assert got==want
        if want: assert exp==(e-131 if e else 0)
        checked+=1; accepted+=int(got); rejected+=int(not got)
    gaps=0
    for top in range(1,255):
        for lower in range(1,top+1):
            got,exp=row_status([top<<7,lower<<7])
            assert got==(top-lower<=18)
            assert exp==top-131
            gaps+=1
    assert pair_status([[0x3f80,0x3680]],[[0x3f80,0]])
    assert not pair_status([[0x3f80,0x3600]],[[0x3f80,0]])
    assert not pair_status([[1]],[[0x7f00]])
    assert not pair_status([[0x7f00]],[[0x7f00]])
    assert not pair_status([[0x0080]],[[0x0080]])
    assert not pair_status([[0x7f80]],[[0x3f80]])
    assert not pair_status([],[[0x3f80]])
    print(json.dumps(dict(single_words=checked,accepted=accepted,rejected=rejected,normal_exponent_pairs=gaps,boundary_controls=7,tensor_gpu_qualification=False)))
