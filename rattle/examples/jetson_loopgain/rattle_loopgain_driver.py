"""Rattle SM 8.7 LoopGain CUDA Driver + Certified ARM64 Gate Verifier for AGILLM-3 700M.

Loads the Rattle-compiled `sm_87.cubin` (compiled from `rattle/examples/jetson_loopgain/src/lib.rt`
via `rattle` + `emit_ptx --target sm_87` + `ptxas -O3 -arch=sm_87`, 0 spills) and verifies the
zero-axiom `rattle-cert` ARM64 schedule & serving policy binaries.
"""
from __future__ import annotations

import ctypes
import hashlib
import math
import threading
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch

if __package__:
    from .certified_gates import verify_certified_arm64_gates
else:
    from certified_gates import verify_certified_arm64_gates


def _require(valid, why):
    if not valid:
        raise ValueError(why)


def _bounds(lo, hi):
    _require(0.0 <= lo <= hi < 1.0, "expected finite ordered gate bounds in [0, 1)")


def _count(n, *tensors):
    count = tensors[0].numel() if n is None else n
    _require(type(count) is int and 0 <= count < (1 << 32), "invalid kernel count")
    _require(all(t.numel() >= count for t in tensors), "count exceeds tensor length")
    return count

KERNELS = (
    "clamp_loop_gates_f32",
    "clamp_loop_gates_master_bf16",
    "gated_residual_clamped_bf16x2",
    "loop_mix_cond_bf16x2",
    "monotonic_hinge_weights_f32",
)


class RattleLoopGainDriver:
    def __init__(self, cubin_path: Path, expected_sha256: Optional[str] = None):
        self.cubin_path = Path(cubin_path)
        self.use_cubin = False
        self.cubin_sha256 = ""
        self.fns: Dict[str, ctypes.c_void_p] = {}
        self.total_launches = 0
        self.launches_by_kernel: Dict[str, int] = {k: 0 for k in KERNELS}

        if not (self.cubin_path.exists() and torch.cuda.is_available() and torch.cuda.get_device_capability() == (8, 7)):
            return
        raw = self.cubin_path.read_bytes()
        if not raw.startswith(b"\x7fELF"):
            raise RuntimeError(f"invalid ELF CUBIN: {self.cubin_path}")
        self.cubin_sha256 = hashlib.sha256(raw).hexdigest()
        if expected_sha256 and self.cubin_sha256 != expected_sha256:
            raise RuntimeError(f"CUBIN sha256 mismatch: got {self.cubin_sha256}, expected {expected_sha256}")

        self.device = torch.cuda.current_device()
        cuda = ctypes.CDLL("libcuda.so.1")
        cuda.cuInit.argtypes = [ctypes.c_uint]; cuda.cuInit.restype = ctypes.c_int
        cuda.cuCtxGetCurrent.argtypes = [ctypes.POINTER(ctypes.c_void_p)]; cuda.cuCtxGetCurrent.restype = ctypes.c_int
        cuda.cuCtxSetCurrent.argtypes = [ctypes.c_void_p]; cuda.cuCtxSetCurrent.restype = ctypes.c_int
        cuda.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]; cuda.cuModuleLoadData.restype = ctypes.c_int
        cuda.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]; cuda.cuModuleGetFunction.restype = ctypes.c_int
        cuda.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
        ]
        cuda.cuLaunchKernel.restype = ctypes.c_int

        _require(cuda.cuInit(0) == 0, 'expected cuda.cuInit(0) == 0')
        _ = torch.zeros(1, device="cuda")
        self._ctx = ctypes.c_void_p()
        _require(cuda.cuCtxGetCurrent(ctypes.byref(self._ctx)) == 0 and self._ctx.value, 'expected cuda.cuCtxGetCurrent(ctypes.byref(self._ctx)) == 0 and self._ctx.value')
        self._tls = threading.local()
        self._buf = ctypes.create_string_buffer(raw, len(raw))
        self._mod = ctypes.c_void_p()
        _require(cuda.cuModuleLoadData(ctypes.byref(self._mod), ctypes.cast(self._buf, ctypes.c_void_p)) == 0, 'expected cuda.cuModuleLoadData(ctypes.byref(self._mod), ctypes.cast(self._buf, ctypes.c_void_p)) == 0')
        for name in KERNELS:
            fn = ctypes.c_void_p()
            _require(cuda.cuModuleGetFunction(ctypes.byref(fn), self._mod, name.encode("ascii")) == 0, f"missing {name}")
            self.fns[name] = fn
        self.cuda = cuda
        self.use_cubin = True

    def _inputs(self, *tensors):
        _require(self.use_cubin and self.device == torch.cuda.current_device(), "no active SM87 driver for current device")
        for x in tensors:
            _require(x.is_cuda and x.device.index == self.device and x.is_contiguous(), "wrong device or layout")
            _require(not x.is_conj() and not x.is_neg(), "materialize lazy views first")
            _require(x.dtype != torch.bfloat16 or x.numel() == 0 or x.data_ptr() % 4 == 0,
                     "unaligned packed BF16 input")

    def _launch(self, name: str, gx: int, bx: int, args: list) -> None:
        if gx <= 0:
            return
        if not getattr(self._tls, "bound", False):
            _require(self.cuda.cuCtxSetCurrent(self._ctx) == 0, "cannot set CUDA context")
            self._tls.bound = True
        arr = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        rc = self.cuda.cuLaunchKernel(self.fns[name], gx, 1, 1, bx, 1, 1, 0, stream, arr, None)
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel({name}) failed rc={rc}")
        self.total_launches += 1
        self.launches_by_kernel[name] += 1

    @torch.no_grad()
    def clamp_loop_gates_f32(self, logits: torch.Tensor, gamma_min: float = 0.06, gamma_max: float = 0.65, n: Optional[int] = None) -> None:
        _require(logits.is_cuda and logits.dtype == torch.float32 and logits.is_contiguous(), 'expected logits.is_cuda and logits.dtype == torch.float32 and logits.is_contiguous()')
        self._inputs(logits)
        _bounds(gamma_min, gamma_max)
        count = _count(n, logits)
        if count <= 0:
            return
        lo = float(math.atanh(gamma_min))
        hi = float(math.atanh(gamma_max))
        self._launch(
            "clamp_loop_gates_f32",
            (count + 255) // 256,
            256,
            [ctypes.c_uint64(logits.data_ptr()), ctypes.c_uint32(count), ctypes.c_float(lo), ctypes.c_float(hi)],
        )

    @torch.no_grad()
    def clamp_loop_gates_master_bf16(
        self, master: torch.Tensor, bf16_out: torch.Tensor, gamma_min: float = 0.06, gamma_max: float = 0.65, n: Optional[int] = None
    ) -> None:
        _require(master.is_cuda and master.dtype == torch.float32 and master.is_contiguous(), 'expected master.is_cuda and master.dtype == torch.float32 and master.is_contiguous()')
        _require(bf16_out.is_cuda and bf16_out.dtype == torch.bfloat16 and bf16_out.is_contiguous(), 'expected bf16_out.is_cuda and bf16_out.dtype == torch.bfloat16 and bf16_out.is_contiguous()')
        self._inputs(master, bf16_out)
        _bounds(gamma_min, gamma_max)
        count = _count(n, master, bf16_out)
        if count:
            a, b = master.data_ptr(), bf16_out.data_ptr()
            _require(a + count * 4 <= b or b + count * 2 <= a, "gate buffers overlap")
        if count <= 0:
            return
        lo = float(math.atanh(gamma_min))
        hi = float(math.atanh(gamma_max))
        self._launch(
            "clamp_loop_gates_master_bf16",
            (count + 255) // 256,
            256,
            [
                ctypes.c_uint64(master.data_ptr()),
                ctypes.c_uint64(bf16_out.data_ptr()),
                ctypes.c_uint32(count),
                ctypes.c_float(lo),
                ctypes.c_float(hi),
            ],
        )

    @torch.no_grad()
    def gated_residual_clamped(
        self,
        h_prev: torch.Tensor,
        h_new: torch.Tensor,
        gamma: float,
        gamma_min: float = 0.06,
        gamma_max: float = 0.65,
    ) -> torch.Tensor:
        hp = h_prev.contiguous()
        hn = h_new.contiguous()
        self._inputs(hp, hn)
        _bounds(gamma_min, gamma_max)
        _require(hp.shape == hn.shape and hp.numel() // 2 < 1 << 32, "invalid residual shape")
        _require(hp.is_cuda and hn.is_cuda and hp.dtype == torch.bfloat16 and hn.dtype == torch.bfloat16, 'expected hp.is_cuda and hn.is_cuda and hp.dtype == torch.bfloat16 and hn.dtype == torch.bfloat16')
        _require(hp.numel() == hn.numel() and (hp.numel() % 2 == 0), 'expected hp.numel() == hn.numel() and (hp.numel() % 2 == 0)')
        out = torch.empty_like(hp)
        pairs = hp.numel() // 2
        if pairs > 0:
            self._launch(
                "gated_residual_clamped_bf16x2",
                (pairs + 255) // 256,
                256,
                [
                    ctypes.c_uint64(hp.data_ptr()),
                    ctypes.c_uint64(hn.data_ptr()),
                    ctypes.c_uint64(out.data_ptr()),
                    ctypes.c_float(float(gamma)),
                    ctypes.c_float(float(gamma_min)),
                    ctypes.c_float(float(gamma_max)),
                    ctypes.c_uint32(pairs),
                ],
            )
        return out

    @torch.no_grad()
    def loop_mix_cond(
        self,
        h_pre: torch.Tensor,
        h_rec: torch.Tensor,
        cond: torch.Tensor,
        beta: float,
    ) -> torch.Tensor:
        hp = h_pre.contiguous()
        hr = h_rec.contiguous()
        cc = cond.contiguous()
        self._inputs(hp, hr, cc)
        _require(hp.shape == hr.shape and hp.numel() // 2 < 1 << 32, "invalid loop shape")
        _require(cc.numel() // 2 < 1 << 32, "invalid condition mask")
        _require(hp.is_cuda and hr.is_cuda and cc.is_cuda, 'expected hp.is_cuda and hr.is_cuda and cc.is_cuda')
        _require(hp.dtype == torch.bfloat16 and hr.dtype == torch.bfloat16 and cc.dtype == torch.bfloat16, 'expected hp.dtype == torch.bfloat16 and hr.dtype == torch.bfloat16 and cc.dtype == torch.bfloat16')
        d = int(cc.numel())
        _require(d > 0 and (d % 2 == 0) and ((d // 2) & ((d // 2) - 1) == 0), "cond pairs must be power of two")
        _require(hp.numel() == hr.numel() and (hp.numel() % d == 0), 'expected hp.numel() == hr.numel() and (hp.numel() % d == 0)')
        out = torch.empty_like(hp)
        total_pairs = hp.numel() // 2
        d_pairs_mask = (d // 2) - 1
        if total_pairs > 0:
            self._launch(
                "loop_mix_cond_bf16x2",
                (total_pairs + 255) // 256,
                256,
                [
                    ctypes.c_uint64(hp.data_ptr()),
                    ctypes.c_uint64(hr.data_ptr()),
                    ctypes.c_uint64(cc.data_ptr()),
                    ctypes.c_uint64(out.data_ptr()),
                    ctypes.c_float(float(beta)),
                    ctypes.c_uint32(d_pairs_mask),
                    ctypes.c_uint32(total_pairs),
                ],
            )
        return out

    @torch.no_grad()
    def monotonic_hinge_weights(
        self,
        nll: torch.Tensor,
        ref_nll: torch.Tensor,
        base_w: torch.Tensor,
        mono_w: torch.Tensor,
        targets: torch.Tensor,
        margin: float,
        grad_scale: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        nll_c = nll.contiguous()
        ref_c = ref_nll.contiguous()
        bw_c = base_w.contiguous()
        mw_c = mono_w.contiguous()
        y_c = targets.contiguous()
        self._inputs(nll_c, ref_c, bw_c, mw_c, y_c)
        n = _count(None, nll_c, ref_c, bw_c, mw_c, y_c)
        _require(all(t.shape == nll_c.shape for t in (ref_c, bw_c, mw_c, y_c)), "unaligned loss rows")
        _require(math.isfinite(margin) and math.isfinite(grad_scale) and margin >= 0 and grad_scale >= 0,
                 "expected finite nonnegative margin and gradient scale")
        _require(nll_c.dtype == torch.float32 and ref_c.dtype == torch.float32, 'expected nll_c.dtype == torch.float32 and ref_c.dtype == torch.float32')
        _require(bw_c.dtype == torch.float32 and mw_c.dtype == torch.float32 and y_c.dtype == torch.int64, 'expected bw_c.dtype == torch.float32 and mw_c.dtype == torch.float32 and y_c.dtype == torch.int64')
        out_eff_w = torch.empty((n,), device=nll_c.device, dtype=torch.float32)
        out_loss = torch.empty((n,), device=nll_c.device, dtype=torch.float32)
        if n > 0:
            self._launch(
                "monotonic_hinge_weights_f32",
                (n + 255) // 256,
                256,
                [
                    ctypes.c_uint64(nll_c.data_ptr()),
                    ctypes.c_uint64(ref_c.data_ptr()),
                    ctypes.c_uint64(bw_c.data_ptr()),
                    ctypes.c_uint64(mw_c.data_ptr()),
                    ctypes.c_uint64(y_c.data_ptr()),
                    ctypes.c_uint64(out_eff_w.data_ptr()),
                    ctypes.c_uint64(out_loss.data_ptr()),
                    ctypes.c_float(float(margin)),
                    ctypes.c_float(float(grad_scale)),
                    ctypes.c_uint32(n),
                ],
            )
        return out_eff_w, out_loss
