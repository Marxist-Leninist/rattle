# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""CUDA Driver wrappers for formally verified Rattle SM87 (3-Node Hub) & SM75 (Worker) CUBINs."""
from __future__ import annotations

import ctypes as C
import hashlib
import json
import os
from pathlib import Path
from typing import Optional

import torch

SM87_KERNELS = (
    "rattle_clb_int4_stats_sm87",
    "rattle_clb_int4_merge_bf16_sm87",
    "rattle_clb_pack_bf16_to_fp16_sm87",
    "rattle_clb_int4_peer_dot_sm87",
    "rattle_clb_int4_dual_merge_bf16_sm87",
)

SM75_KERNELS = (
    "rattle_clb_pack_int4_sm75",
    "rattle_clb_inv_edm_weight_sm75",
)


class RattleCLB3NodeSM87Driver:
    """Loads a locally built SM87 CUBIN compiled from sm_87.ptx (5 verified kernels)."""

    def __init__(self, base_dir: Optional[Path | str] = None):
        env_dir = os.environ.get("RATTLE_CLB_SM87_DIR", "")
        self.base = Path(base_dir) if base_dir is not None else (Path(env_dir) if env_dir else Path(__file__).resolve().parent)
        receipt_p = self.base / "rattle_clb_3node_receipt.json"
        cubin_p = self.base / "rattle_clb_3node_sm87.sm87.cubin"
        self.available = False
        self.launches = 0
        self.cubin_sha256: Optional[str] = None
        if not (torch.cuda.is_available() and torch.cuda.get_device_capability() == (8, 7)):
            return
        if not (receipt_p.is_file() and cubin_p.is_file()):
            return
        rec = json.loads(receipt_p.read_text(encoding="utf-8"))
        data = cubin_p.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        if sha != rec.get("cubin_sha256") or rec.get("antt_clean_rc") != 0:
            raise RuntimeError("Rattle CLB 3-Node SM87 CUBIN digest or AnTT receipt mismatch")
        _ = torch.empty(1, device="cuda")
        self.libcuda = C.CDLL("libcuda.so.1")
        self._buf = C.create_string_buffer(data, len(data))
        self._mod = C.c_void_p()
        rc = self.libcuda.cuModuleLoadData(C.byref(self._mod), C.cast(self._buf, C.c_void_p))
        if rc != 0:
            raise RuntimeError(f"cuModuleLoadData(rattle_clb_3node_sm87) failed rc={rc}")
        self.fns = {}
        for name in SM87_KERNELS:
            fn = C.c_void_p()
            rc = self.libcuda.cuModuleGetFunction(C.byref(fn), self._mod, name.encode())
            if rc != 0:
                raise RuntimeError(f"cuModuleGetFunction({name}) failed rc={rc}")
            self.fns[name] = fn
        self.cubin_sha256 = sha
        self.available = True

    def _launch(self, name: str, grid_x: int, block_x: int, args: list) -> None:
        arr = (C.c_void_p * len(args))(*[C.addressof(a) for a in args])
        stream = C.c_void_p(int(torch.cuda.current_stream().cuda_stream))
        rc = self.libcuda.cuLaunchKernel(self.fns[name], grid_x, 1, 1, block_x, 1, 1, 0, stream, arr, None)
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel({name}) failed rc={rc}")
        self.launches += 1

    @staticmethod
    def _ok_align(t: torch.Tensor, dtype: torch.dtype) -> bool:
        return t.is_cuda and t.dtype == dtype and t.is_contiguous() and (t.data_ptr() % 16 == 0)

    def int4_stats(
        self,
        q_packed_gpu: torch.Tensor,
        master_gpu: torch.Tensor,
        anchor_gpu: torch.Tensor,
        scale: float,
        accum_buf: torch.Tensor,
    ) -> None:
        n = master_gpu.numel()
        assert self.available and n % 8 == 0 and n <= 268435456
        assert self._ok_align(master_gpu, torch.float32) and self._ok_align(anchor_gpu, torch.float32)
        assert q_packed_gpu.is_cuda and q_packed_gpu.dtype == torch.uint8 and q_packed_gpu.is_contiguous()
        assert q_packed_gpu.numel() == n // 2 and accum_buf.is_cuda and accum_buf.dtype == torch.float32 and accum_buf.numel() >= 3
        grid = (n // 8 + 255) // 256
        bp = accum_buf.data_ptr()
        self._launch("rattle_clb_int4_stats_sm87", grid, 256, [
            C.c_uint64(bp), C.c_uint64(bp + 4), C.c_uint64(bp + 8),
            C.c_uint64(q_packed_gpu.data_ptr()),
            C.c_uint64(master_gpu.data_ptr()),
            C.c_uint64(anchor_gpu.data_ptr()),
            C.c_float(float(scale)),
            C.c_uint32(n),
        ])

    def int4_peer_dot(
        self,
        q1_gpu: torch.Tensor,
        q2_gpu: torch.Tensor,
        sc1: float,
        sc2: float,
        accum_buf: torch.Tensor,
    ) -> None:
        n = q1_gpu.numel() * 2
        assert self.available and n % 8 == 0 and n <= 268435456
        assert q1_gpu.is_cuda and q2_gpu.is_cuda and q1_gpu.numel() == q2_gpu.numel()
        assert q1_gpu.dtype == torch.uint8 and q2_gpu.dtype == torch.uint8
        assert q1_gpu.is_contiguous() and q2_gpu.is_contiguous()
        grid = (n // 8 + 255) // 256
        bp = accum_buf.data_ptr()
        self._launch("rattle_clb_int4_peer_dot_sm87", grid, 256, [
            C.c_uint64(bp), C.c_uint64(bp + 4), C.c_uint64(bp + 8),
            C.c_uint64(q1_gpu.data_ptr()), C.c_uint64(q2_gpu.data_ptr()),
            C.c_float(float(sc1)), C.c_float(float(sc2)),
            C.c_uint32(n),
        ])

    def int4_merge_bf16(
        self,
        master_gpu: torch.Tensor,
        weight_bf16_gpu: torch.Tensor,
        q_packed_gpu: torch.Tensor,
        alpha_scale: float,
    ) -> None:
        n = master_gpu.numel()
        assert self.available and n % 8 == 0 and n <= 268435456
        assert self._ok_align(master_gpu, torch.float32) and self._ok_align(weight_bf16_gpu, torch.bfloat16)
        assert q_packed_gpu.is_cuda and q_packed_gpu.dtype == torch.uint8 and q_packed_gpu.is_contiguous()
        assert q_packed_gpu.numel() == n // 2
        grid = (n // 8 + 255) // 256
        self._launch("rattle_clb_int4_merge_bf16_sm87", grid, 256, [
            C.c_uint64(master_gpu.data_ptr()),
            C.c_uint64(weight_bf16_gpu.data_ptr()),
            C.c_uint64(q_packed_gpu.data_ptr()),
            C.c_float(float(alpha_scale)),
            C.c_uint32(n),
        ])
        torch.autograd.graph.increment_version((master_gpu, weight_bf16_gpu))

    def int4_dual_merge_bf16(
        self,
        master_gpu: torch.Tensor,
        weight_bf16_gpu: torch.Tensor,
        q1_gpu: torch.Tensor,
        q2_gpu: torch.Tensor,
        alpha_scale_1: float,
        alpha_scale_2: float,
    ) -> None:
        """Fused single-pass 3-node dual-worker merge on SM87 GPU (2x less memory traffic)."""
        n = master_gpu.numel()
        assert self.available and n % 8 == 0 and n <= 268435456
        assert self._ok_align(master_gpu, torch.float32) and self._ok_align(weight_bf16_gpu, torch.bfloat16)
        assert q1_gpu.is_cuda and q2_gpu.is_cuda and q1_gpu.numel() == n // 2 and q2_gpu.numel() == n // 2
        assert q1_gpu.dtype == torch.uint8 and q2_gpu.dtype == torch.uint8
        grid = (n // 8 + 255) // 256
        self._launch("rattle_clb_int4_dual_merge_bf16_sm87", grid, 256, [
            C.c_uint64(master_gpu.data_ptr()),
            C.c_uint64(weight_bf16_gpu.data_ptr()),
            C.c_uint64(q1_gpu.data_ptr()),
            C.c_uint64(q2_gpu.data_ptr()),
            C.c_float(float(alpha_scale_1)),
            C.c_float(float(alpha_scale_2)),
            C.c_uint32(n),
        ])
        torch.autograd.graph.increment_version((master_gpu, weight_bf16_gpu))

    def pack_bf16_to_fp16(self, x_bf16_gpu: torch.Tensor) -> torch.Tensor:
        n = x_bf16_gpu.numel()
        assert self.available and n % 8 == 0 and self._ok_align(x_bf16_gpu, torch.bfloat16)
        out = torch.empty_like(x_bf16_gpu, dtype=torch.float16)
        grid = (n // 8 + 255) // 256
        self._launch("rattle_clb_pack_bf16_to_fp16_sm87", grid, 256, [
            C.c_uint64(out.data_ptr()),
            C.c_uint64(x_bf16_gpu.data_ptr()),
            C.c_uint32(n),
        ])
        return out


class RattleCLBSM75Driver:
    """Loads a locally built SM75 CUBIN compiled from sm_75.ptx (INT4 pack + Inv-EDM SNR)."""

    def __init__(self, base_dir: Optional[Path | str] = None):
        env_dir = os.environ.get("RATTLE_CLB_SM75_DIR", "")
        self.base = Path(base_dir) if base_dir is not None else (Path(env_dir) if env_dir else Path(__file__).resolve().parent)
        receipt_p = self.base / "rattle_clb_sm75_receipt.json"
        cubin_p = self.base / "rattle_clb_sm75.sm75.cubin"
        self.available = False
        self.launches = 0
        self.cubin_sha256: Optional[str] = None
        if not (torch.cuda.is_available() and torch.cuda.get_device_capability() == (7, 5)):
            return
        if not (receipt_p.is_file() and cubin_p.is_file()):
            return
        rec = json.loads(receipt_p.read_text(encoding="utf-8"))
        data = cubin_p.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        if sha != rec.get("cubin_sha256") or not rec.get("silicon_pack_int4_bit_exact"):
            raise RuntimeError("Rattle CLB SM75 CUBIN digest or silicon receipt mismatch")
        _ = torch.empty(1, device="cuda")
        self.libcuda = C.CDLL("libcuda.so.1")
        self._buf = C.create_string_buffer(data, len(data))
        self._mod = C.c_void_p()
        rc = self.libcuda.cuModuleLoadData(C.byref(self._mod), C.cast(self._buf, C.c_void_p))
        if rc != 0:
            raise RuntimeError(f"cuModuleLoadData(rattle_clb_sm75) failed rc={rc}")
        self.fns = {}
        for name in SM75_KERNELS:
            fn = C.c_void_p()
            rc = self.libcuda.cuModuleGetFunction(C.byref(fn), self._mod, name.encode())
            if rc != 0:
                raise RuntimeError(f"cuModuleGetFunction({name}) failed rc={rc}")
            self.fns[name] = fn
        self.cubin_sha256 = sha
        self.available = True

    def _launch(self, name: str, grid_x: int, block_x: int, args: list) -> None:
        arr = (C.c_void_p * len(args))(*[C.addressof(a) for a in args])
        stream = C.c_void_p(int(torch.cuda.current_stream().cuda_stream))
        rc = self.libcuda.cuLaunchKernel(self.fns[name], grid_x, 1, 1, block_x, 1, 1, 0, stream, arr, None)
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel({name}) failed rc={rc}")
        self.launches += 1

    def pack_int4(self, w_fp32_gpu: torch.Tensor, anchor_fp32_gpu: torch.Tensor, scale: float) -> torch.Tensor:
        n = w_fp32_gpu.numel()
        assert self.available and n % 8 == 0 and w_fp32_gpu.is_cuda and anchor_fp32_gpu.is_cuda
        assert w_fp32_gpu.dtype == torch.float32 and anchor_fp32_gpu.dtype == torch.float32
        w_c = w_fp32_gpu.contiguous()
        a_c = anchor_fp32_gpu.contiguous()
        out = torch.empty(n // 2, device=w_c.device, dtype=torch.uint8)
        grid = (n // 8 + 255) // 256
        inv_sc = 1.0 / max(float(scale), 1e-12)
        self._launch("rattle_clb_pack_int4_sm75", grid, 256, [
            C.c_uint64(out.data_ptr()),
            C.c_uint64(w_c.data_ptr()),
            C.c_uint64(a_c.data_ptr()),
            C.c_float(inv_sc),
            C.c_uint32(n),
        ])
        return out

    def inv_edm_weight(self, t_scalar: float, c_sq: float = 0.0625) -> float:
        t_gpu = torch.tensor([float(t_scalar)], device="cuda", dtype=torch.float32)
        w_gpu = torch.empty_like(t_gpu)
        self._launch("rattle_clb_inv_edm_weight_sm75", 1, 32, [
            C.c_uint64(w_gpu.data_ptr()),
            C.c_uint64(t_gpu.data_ptr()),
            C.c_float(float(c_sq)),
            C.c_uint32(1),
        ])
        return float(w_gpu.item())
