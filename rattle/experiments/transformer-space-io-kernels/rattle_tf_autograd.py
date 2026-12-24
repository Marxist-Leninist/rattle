#!/usr/bin/env python3
"""Drop-in PyTorch autograd wrappers for Rattle fused 906B Transformer kernels (CPU + Turing sm_75 GPU)."""
import ctypes
import pathlib as P
import torch

_FP = ctypes.POINTER(ctypes.c_float)

def _ptr(t: torch.Tensor):
    return ctypes.cast(t.data_ptr(), _FP)

def load_cpu_lib(so_path):
    rl = ctypes.CDLL(str(so_path))
    rl.rattle_rmsnorm_fwd.argtypes = [_FP, ctypes.c_size_t, _FP, ctypes.c_size_t, _FP, ctypes.c_size_t, _FP, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_float]
    rl.rattle_rmsnorm_bwd.argtypes = [_FP, ctypes.c_size_t, _FP, ctypes.c_size_t, _FP, ctypes.c_size_t, _FP, ctypes.c_size_t, _FP, ctypes.c_size_t, _FP, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_uint64]
    rl.rattle_relu2_rmsnorm_fwd.argtypes = rl.rattle_rmsnorm_fwd.argtypes
    rl.rattle_relu2_rmsnorm_bwd.argtypes = rl.rattle_rmsnorm_bwd.argtypes
    rl.rattle_qknorm_rope_fwd.argtypes = [_FP, ctypes.c_size_t, _FP, ctypes.c_size_t, _FP, ctypes.c_size_t, _FP, ctypes.c_size_t, _FP, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_float]
    rl.rattle_qknorm_rope_bwd.argtypes = [_FP, ctypes.c_size_t, _FP, ctypes.c_size_t, _FP, ctypes.c_size_t, _FP, ctypes.c_size_t, _FP, ctypes.c_size_t, _FP, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_float]
    for name in ("rattle_rmsnorm_fwd", "rattle_rmsnorm_bwd", "rattle_relu2_rmsnorm_fwd", "rattle_relu2_rmsnorm_bwd", "rattle_qknorm_rope_fwd", "rattle_qknorm_rope_bwd"):
        getattr(rl, name).restype = ctypes.c_int64
    return rl

class RattleRMSNormCPU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, g, lib, eps=1e-6):
        xc = x.contiguous(); d = xc.shape[-1]; rows = xc.numel() // d
        y = torch.empty_like(xc); inv = torch.empty(rows, dtype=torch.float32)
        assert lib.rattle_rmsnorm_fwd(_ptr(xc), xc.numel(), _ptr(g), d, _ptr(y), y.numel(), _ptr(inv), rows, rows, d, eps) == 0
        ctx.save_for_backward(xc, g, inv); ctx.rows, ctx.d, ctx.lib = rows, d, lib
        return y
    @staticmethod
    def backward(ctx, dy):
        xc, g, inv = ctx.saved_tensors; dyc = dy.contiguous()
        dx = torch.empty_like(xc); dg = torch.empty_like(g)
        assert ctx.lib.rattle_rmsnorm_bwd(_ptr(xc), xc.numel(), _ptr(g), ctx.d, _ptr(inv), ctx.rows, _ptr(dyc), dyc.numel(), _ptr(dx), dx.numel(), _ptr(dg), ctx.d, ctx.rows, ctx.d) == 0
        return dx, dg, None, None

class RattleReLU2RMSNormCPU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u, g, lib, eps=1e-6):
        uc = u.contiguous(); ff = uc.shape[-1]; rows = uc.numel() // ff
        y = torch.empty_like(uc); inv = torch.empty(rows, dtype=torch.float32)
        assert lib.rattle_relu2_rmsnorm_fwd(_ptr(uc), uc.numel(), _ptr(g), ff, _ptr(y), y.numel(), _ptr(inv), rows, rows, ff, eps) == 0
        ctx.save_for_backward(uc, g, inv); ctx.rows, ctx.ff, ctx.lib = rows, ff, lib
        return y
    @staticmethod
    def backward(ctx, dy):
        uc, g, inv = ctx.saved_tensors; dyc = dy.contiguous()
        du = torch.empty_like(uc); dg = torch.empty_like(g)
        assert ctx.lib.rattle_relu2_rmsnorm_bwd(_ptr(uc), uc.numel(), _ptr(g), ctx.ff, _ptr(inv), ctx.rows, _ptr(dyc), dyc.numel(), _ptr(du), du.numel(), _ptr(dg), ctx.ff, ctx.rows, ctx.ff) == 0
        return du, dg, None, None

class RattleQKNormRoPECPU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos_tab, sin_tab, scale, lib):
        xc = x.contiguous(); B, H, T, HD = xc.shape; bh = B * H
        y = torch.empty_like(xc); inv = torch.empty(bh * T, dtype=torch.float32)
        assert lib.rattle_qknorm_rope_fwd(_ptr(xc), xc.numel(), _ptr(cos_tab), cos_tab.numel(), _ptr(sin_tab), sin_tab.numel(), _ptr(y), y.numel(), _ptr(inv), bh * T, bh, T, HD, scale) == 0
        ctx.save_for_backward(xc, cos_tab, sin_tab, inv); ctx.bh, ctx.T, ctx.HD, ctx.scale, ctx.lib = bh, T, HD, scale, lib
        return y
    @staticmethod
    def backward(ctx, dy):
        xc, cos_tab, sin_tab, inv = ctx.saved_tensors; dyc = dy.contiguous()
        dx = torch.empty_like(xc)
        assert ctx.lib.rattle_qknorm_rope_bwd(_ptr(xc), xc.numel(), _ptr(cos_tab), cos_tab.numel(), _ptr(sin_tab), sin_tab.numel(), _ptr(inv), ctx.bh * ctx.T, _ptr(dyc), dyc.numel(), _ptr(dx), dx.numel(), ctx.bh, ctx.T, ctx.HD, ctx.scale) == 0
        return dx, None, None, None, None
