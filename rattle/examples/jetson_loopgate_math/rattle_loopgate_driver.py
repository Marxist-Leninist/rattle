# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""CUDA Driver API loader and pure-Python reference model for Rattle SM87/SM75 LoopGateMath kernels."""

from __future__ import annotations

import ctypes
import hashlib
import math
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Iterable

HERE = Path(__file__).resolve().parent

SM87_KERNELS = (
    "loop_gate_forward_f32",
    "loop_gate_backward_barrier_f32",
    "loop_gate_adamw_projected_f32",
    "depth_budget_rescale_f32",
    "seq_mean_hinge_weights_f32",
    "loop_residual_affine_bf16x2",
)

SM75_KERNELS = (
    "loop_gate_forward_f32",
    "loop_gate_backward_barrier_f32",
    "loop_gate_adamw_projected_f32",
    "depth_budget_rescale_f32",
    "seq_mean_hinge_weights_f32",
)


def _clamp_nan_floor(x: float, lo: float, hi: float) -> float:
    """IEEE-754 maxNum(x, lo) then minNum(., hi): maps NaN/-inf -> lo, +inf -> hi."""
    if math.isnan(x):
        return lo
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


def ref_loop_gate(z: float, g_min: float, g_max: float) -> float:
    """Exact reference for `rattle_gpu_loop_gate_f32(z, g_min, g_max)`."""
    if math.isnan(z):
        return g_min
    t = math.tanh(0.5 * z)
    s = 0.5 * t + 0.5
    g = g_min + (g_max - g_min) * s
    return _clamp_nan_floor(g, g_min, g_max)


def ref_loop_gate_deriv(z: float, g_min: float, g_max: float) -> float:
    """Exact interior Jacobian dg/dz = (g - g_min) * (g_max - g) / (g_max - g_min)."""
    span = max(g_max - g_min, 1.0e-6)
    g = ref_loop_gate(z, g_min, g_max)
    return max(g - g_min, 0.0) * max(g_max - g, 0.0) / span


def ref_barrier_grad(z: float, lambda_b: float) -> float:
    """Exact reference for `rattle_gpu_loop_barrier_grad_f32(z, lambda_b)`."""
    if math.isnan(z):
        return -lambda_b
    t = _clamp_nan_floor(math.tanh(0.5 * z), -1.0, 1.0)
    return t * lambda_b


def ref_backward_barrier(z: float, dl_dg: float, g_min: float, g_max: float, lambda_b: float, grad_clip: float) -> float:
    dg = ref_loop_gate_deriv(z, g_min, g_max)
    clip_hi = abs(grad_clip)
    safe_grad = _clamp_nan_floor(dl_dg, -clip_hi, clip_hi)
    return safe_grad * dg + ref_barrier_grad(z, lambda_b)


def ref_adamw_projected(
    z: float,
    m: float,
    v: float,
    grad: float,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    bc1_inv: float,
    bc2_inv: float,
    z_lo: float,
    z_hi: float,
) -> tuple[float, float, float]:
    z_cur = _clamp_nan_floor(z, z_lo, z_hi)
    g = _clamp_nan_floor(grad, -1.0e4, 1.0e4)
    v_old = max(v, 0.0) if not math.isnan(v) else 0.0
    m_new = beta1 * m + (1.0 - beta1) * g
    v_new = beta2 * v_old + (1.0 - beta2) * (g * g)
    m_hat = m_new * bc1_inv
    v_hat = max(v_new * bc2_inv, 0.0)
    z_new = _clamp_nan_floor(z_cur - (lr * m_hat) / (math.sqrt(v_hat) + eps), z_lo, z_hi)
    m_proj = m_new
    if z_new <= z_lo and m_proj > 0.0:
        m_proj = 0.0
    if z_new >= z_hi and m_proj < 0.0:
        m_proj = 0.0
    return z_new, m_proj, v_new


def ref_depth_budget_rescale(gates: Iterable[float], b_max: float) -> tuple[list[float], tuple[float, float, float]]:
    clamped = [_clamp_nan_floor(g, 0.0, 0.999) for g in gates]
    total = sum(clamped)
    budget = max(b_max, 1.0e-6)
    alpha = min(budget / total, 1.0) if total > budget else 1.0
    out = [g * alpha for g in clamped]
    log2_ret = sum(math.log2(max(1.0 - g, 1.0e-6)) for g in out)
    return out, (total, alpha, log2_ret)


def ref_seq_mean_hinge_weights(
    seq_mean_k: list[float],
    seq_mean_1: list[float],
    targets: list[int],
    margin: float,
    scale: float,
    seq_len: int,
) -> list[float]:
    out: list[float] = []
    for b, (mk, m1) in enumerate(zip(seq_mean_k, seq_mean_1)):
        active_w = scale if ((mk - m1) + margin > 0.0) else 0.0
        for t in range(seq_len):
            tgt = targets[b * seq_len + t]
            out.append(0.0 if tgt == -100 else active_w)
    return out


def f32_to_bf16_bits(val: float) -> int:
    u = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    if (u & 0x7FFF_FFFF) > 0x7F80_0000:
        return (u >> 16) | 0x0040
    rounding_bias = 0x7FFF + ((u >> 16) & 1)
    return ((u + rounding_bias) >> 16) & 0xFFFF


def bf16_bits_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (bits & 0xFFFF) << 16))[0]


def assemble_ptx_to_cubin(ptx_path: Path, arch: str = "sm_87", ptxas: str | None = None) -> tuple[bytes, str]:
    exe = ptxas or shutil.which("ptxas") or "/usr/local/cuda/bin/ptxas"
    with tempfile.TemporaryDirectory(prefix="rattle-loopgate-ptxas-") as td:
        out_cubin = Path(td) / f"loopgate_{arch}.cubin"
        proc = subprocess.run(
            [exe, "-O3", f"-arch={arch}", "-v", str(ptx_path), "-o", str(out_cubin)],
            capture_output=True,
            text=True,
            check=True,
        )
        return out_cubin.read_bytes(), proc.stderr


class RattleLoopGateDriver:
    """Thin CUDA Driver API wrapper for compiled `sm_87.ptx` or `sm_75.ptx` CUBINs."""

    def __init__(self, ptx_path: Path | None = None, arch: str = "sm_87", ptxas: str | None = None):
        self.arch = arch
        self.ptx_path = ptx_path or (HERE / ("sm_87.ptx" if arch != "sm_75" else "sm_75.ptx"))
        self.cubin_bytes, self.ptxas_info = assemble_ptx_to_cubin(self.ptx_path, arch=arch, ptxas=ptxas)
        self.cubin_sha256 = hashlib.sha256(self.cubin_bytes).hexdigest()
        self.cu = ctypes.CDLL("libcuda.so.1")
        self._check(self.cu.cuInit(0), "cuInit")
        # Use current primary context if PyTorch already initialized one, else retain primary context 0.
        ctx = ctypes.c_void_p()
        self._check(self.cu.cuCtxGetCurrent(ctypes.byref(ctx)), "cuCtxGetCurrent")
        self._owned_ctx = False
        if not ctx.value:
            dev = ctypes.c_int()
            self._check(self.cu.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
            self._check(self.cu.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev), "cuDevicePrimaryCtxRetain")
            self._check(self.cu.cuCtxSetCurrent(ctx), "cuCtxSetCurrent")
            self._dev = dev
            self._owned_ctx = True
        self._mod = ctypes.c_void_p()
        self._check(
            self.cu.cuModuleLoadData(ctypes.byref(self._mod), ctypes.c_char_p(self.cubin_bytes)),
            "cuModuleLoadData",
        )
        names = SM75_KERNELS if arch == "sm_75" else SM87_KERNELS
        self.funcs: dict[str, ctypes.c_void_p] = {}
        for name in names:
            fn = ctypes.c_void_p()
            self._check(
                self.cu.cuModuleGetFunction(ctypes.byref(fn), self._mod, name.encode("ascii")),
                f"cuModuleGetFunction({name})",
            )
            self.funcs[name] = fn

    def _check(self, err: int, label: str) -> None:
        if err != 0:
            raise RuntimeError(f"CUDA driver error {err} in {label}")

    def launch(
        self,
        name: str,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        args: list[ctypes._SimpleCData],
        stream: int = 0,
    ) -> None:
        arr = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
        self._check(
            self.cu.cuLaunchKernel(
                self.funcs[name],
                ctypes.c_uint(grid[0]),
                ctypes.c_uint(grid[1]),
                ctypes.c_uint(grid[2]),
                ctypes.c_uint(block[0]),
                ctypes.c_uint(block[1]),
                ctypes.c_uint(block[2]),
                ctypes.c_uint(0),
                ctypes.c_void_p(stream),
                arr,
                None,
            ),
            f"cuLaunchKernel({name})",
        )

    def sync(self) -> None:
        self._check(self.cu.cuCtxSynchronize(), "cuCtxSynchronize")
