#!/usr/bin/env python3
"""
Full-Training GPU Benchmark & Numerical Parity Harness (GTX 1650 sm_75)
=======================================================================
Directly closes the full-training gap between standalone factored optimizer microbenchmarks
and end-to-end transformer training by comparing:
  - PyTorch Eager + fused AdamW (`torch.optim.AdamW(..., fused=True)`)
  - PyTorch Eager + GPU Factored-AdamW
  - PyTorch torch.compile + GPU Factored-AdamW
  - Rattle-v1-PyLoop (2026-12-25 16x16 PTX + Python ctypes loop baseline)
  - CUDA-C++ (nvcc -O3) Unfused Full AdamW (Zero-Python C driver)
  - CUDA-cuBLAS (libcublas SGEMM) Unfused Full AdamW (Zero-Python C driver)
  - Rattle-v2-PTX Unfused Full AdamW (Zero-Python C driver ablation)
  - Rattle-v2-PTX Fused-Exact Factored (Zero-Python C driver, exact FP32 parity)
  - Rattle-v2-PTX Fused-ZeroDW (TRUE ZERO-dW Fused Backward+Factored-AdamW Epilogue!)
  - CUDA-C++ (nvcc -O3) Fused-ZeroDW / Fused-Exact (Matched Honesty Control!)

Evaluates BOTH:
  Task 1: rope_lm_4l_w192  (4 unique layers, K=1, 1,281,408 params, B=8,  T=64  =   512 tok/step)
  Task 2: looped_k2_w192   (2 unique layers, K=2,   690,048 params, B=16, T=128 = 2,048 tok/step)
on the exact WikiText-2 byte corpus (/workspace/dot-rattle-looped.KcN4fR/data/{train,test}.bin)
with 3 rotated seeds (8201, 8202, 8203), equal-step checkpoints AND equal-wall-clock held-out test bpb.
"""
import argparse
import ctypes
import gc
import hashlib
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MAX_BLOCKS = 8
MAX_LAYERS = 8

WORK_DIR = Path("/workspace/agy-rattle-fulltrain-fused-20261226")
V1_DIR = Path("/workspace/agy-rattle-fullgraph-nn-20261225")
DATA_DIR = Path("/workspace/dot-rattle-looped.KcN4fR/data")


# ============================================================================
# Exact C ABI Structures Matching rattle_gpu_step_driver.c
# ============================================================================
class Mat2D(ctypes.Structure):
    _fields_ = [
        ("W", ctypes.c_uint64),
        ("dW", ctypes.c_uint64),
        ("M", ctypes.c_uint64),
        ("V", ctypes.c_uint64),
        ("r_ema", ctypes.c_uint64),
        ("c_ema", ctypes.c_uint64),
        ("r_sq", ctypes.c_uint64),
        ("c_sq", ctypes.c_uint64),
        ("inv_mr", ctypes.c_uint64),
        ("J", ctypes.c_uint32),
        ("I", ctypes.c_uint32),
    ]


class Param1D(ctypes.Structure):
    _fields_ = [
        ("W", ctypes.c_uint64),
        ("dW", ctypes.c_uint64),
        ("M", ctypes.c_uint64),
        ("V", ctypes.c_uint64),
        ("N", ctypes.c_uint32),
        ("wd_mult", ctypes.c_float),
    ]


class BlockParams(ctypes.Structure):
    _fields_ = [
        ("n1_g", Param1D),
        ("n1_b", Param1D),
        ("n2_g", Param1D),
        ("n2_b", Param1D),
        ("w_qkv", Mat2D),
        ("w_out", Mat2D),
        ("w_up", Mat2D),
        ("w_down", Mat2D),
    ]


class LayerCache(ctypes.Structure):
    _fields_ = [
        ("x_in", ctypes.c_uint64),
        ("x_n1", ctypes.c_uint64),
        ("m1", ctypes.c_uint64),
        ("rs1", ctypes.c_uint64),
        ("Q", ctypes.c_uint64),
        ("K", ctypes.c_uint64),
        ("V", ctypes.c_uint64),
        ("P", ctypes.c_uint64),
        ("O", ctypes.c_uint64),
        ("O_flat", ctypes.c_uint64),
        ("x1", ctypes.c_uint64),
        ("x_n2", ctypes.c_uint64),
        ("m2", ctypes.c_uint64),
        ("rs2", ctypes.c_uint64),
        ("h_up", ctypes.c_uint64),
        ("h_act", ctypes.c_uint64),
    ]


class StepCtx(ctypes.Structure):
    _fields_ = [
        ("n_unique", ctypes.c_uint32),
        ("k_loops", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("T", ctypes.c_uint32),
        ("D", ctypes.c_uint32),
        ("FF", ctypes.c_uint32),
        ("H", ctypes.c_uint32),
        ("hd", ctypes.c_uint32),
        ("V", ctypes.c_uint32),
        ("opt_mode", ctypes.c_uint32),
        ("use_cublas", ctypes.c_uint32),
        ("_pad0", ctypes.c_uint32),
        ("emb", Param1D),
        ("lnf_g", Param1D),
        ("lnf_b", Param1D),
        ("lm_head", Mat2D),
        ("blocks", BlockParams * MAX_BLOCKS),
        ("caches", LayerCache * MAX_LAYERS),
        ("cos_t", ctypes.c_uint64),
        ("sin_t", ctypes.c_uint64),
        ("x_final", ctypes.c_uint64),
        ("x_lnf", ctypes.c_uint64),
        ("mf", ctypes.c_uint64),
        ("rsf", ctypes.c_uint64),
        ("logits", ctypes.c_uint64),
        ("dlogits", ctypes.c_uint64),
        ("buf_qkv", ctypes.c_uint64),
        ("buf_Q0", ctypes.c_uint64),
        ("buf_K0", ctypes.c_uint64),
        ("buf_attn_out", ctypes.c_uint64),
        ("buf_mlp_out", ctypes.c_uint64),
        ("buf_dy_a", ctypes.c_uint64),
        ("buf_dy_b", ctypes.c_uint64),
        ("buf_dh_act", ctypes.c_uint64),
        ("buf_dh_up", ctypes.c_uint64),
        ("buf_dx_n", ctypes.c_uint64),
        ("buf_dO_flat", ctypes.c_uint64),
        ("buf_dO", ctypes.c_uint64),
        ("buf_dQ", ctypes.c_uint64),
        ("buf_dK", ctypes.c_uint64),
        ("buf_dV", ctypes.c_uint64),
        ("buf_dQ0", ctypes.c_uint64),
        ("buf_dK0", ctypes.c_uint64),
        ("buf_dS", ctypes.c_uint64),
        ("buf_dqkv", ctypes.c_uint64),
    ]


_LIB = None
_ENGINES = {}


def load_driver_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    torch.cuda.init()
    _ = torch.empty(1, device="cuda")
    lib = ctypes.CDLL(str(WORK_DIR / "librattle_gpu_step.so"))
    lib.engine_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
    lib.engine_create.restype = ctypes.c_void_p
    lib.engine_get_launches.argtypes = [ctypes.c_void_p]
    lib.engine_get_launches.restype = ctypes.c_uint64
    lib.engine_reset_launches.argtypes = [ctypes.c_void_p]
    lib.engine_reset_launches.restype = None
    lib.engine_ctx_sizeof.argtypes = []
    lib.engine_ctx_sizeof.restype = ctypes.c_size_t
    lib.engine_sync.argtypes = [ctypes.c_void_p]
    lib.engine_sync.restype = None
    lib.gpu_forward_loss.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(StepCtx),
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
    ]
    lib.gpu_forward_loss.restype = None
    lib.gpu_train_step.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(StepCtx),
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint32, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_float, ctypes.c_float, ctypes.c_float,
    ]
    lib.gpu_train_step.restype = None

    c_sz = lib.engine_ctx_sizeof()
    py_sz = ctypes.sizeof(StepCtx)
    assert c_sz == py_sz, f"StepCtx ABI size mismatch: C={c_sz} vs Python={py_sz}"
    _LIB = lib
    return lib


def get_engine(backend: str):
    """backend in {'rattle_ptx', 'cuda_cpp', 'cuda_cublas'}"""
    if backend in _ENGINES:
        return _ENGINES[backend]
    lib = load_driver_lib()
    fg = str(V1_DIR / "rattle_fullgraph_nn_sm75.cubin").encode()
    if backend == "rattle_ptx":
        opt = str(WORK_DIR / "rattle_fused_factored_sm75.cubin").encode()
        use_blas = 0
    elif backend == "cuda_cpp":
        opt = str(WORK_DIR / "cuda_fulltrain_kernels.cubin").encode()
        use_blas = 0
    elif backend == "cuda_cublas":
        opt = str(WORK_DIR / "cuda_fulltrain_kernels.cubin").encode()
        use_blas = 1
    else:
        raise ValueError(backend)
    eng = lib.engine_create(fg, opt, use_blas)
    _ENGINES[backend] = eng
    return eng


# ============================================================================
# Canonical Weight Initialization & WikiText-2 Byte Batches
# ============================================================================
def make_rope_tables(T: int, hd: int, device="cuda"):
    half = hd // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, dtype=torch.float32) / half))
    pos = torch.arange(0, T, dtype=torch.float32)
    ang = pos[:, None] * inv_freq[None, :]
    return torch.cos(ang).contiguous().to(device), torch.sin(ang).contiguous().to(device)


def make_canonical_state(n_unique: int, D: int, FF: int, V: int, seed: int):
    g = torch.Generator(device="cpu").manual_seed(seed)
    s_in = 0.02
    s_res = 0.02 / math.sqrt(2.0 * n_unique)
    sd = {
        "emb": torch.randn((V, D), generator=g) * s_in,
        "lnf_g": torch.ones(D),
        "lnf_b": torch.zeros(D),
        "lm_head": torch.randn((V, D), generator=g) * s_in,
    }
    for b in range(n_unique):
        sd[f"b{b}.n1_g"] = torch.ones(D)
        sd[f"b{b}.n1_b"] = torch.zeros(D)
        sd[f"b{b}.n2_g"] = torch.ones(D)
        sd[f"b{b}.n2_b"] = torch.zeros(D)
        sd[f"b{b}.w_qkv"] = torch.randn((3 * D, D), generator=g) * s_in
        sd[f"b{b}.w_out"] = torch.randn((D, D), generator=g) * s_res
        sd[f"b{b}.w_up"] = torch.randn((FF, D), generator=g) * s_in
        sd[f"b{b}.w_down"] = torch.randn((D, FF), generator=g) * s_res
    return sd


def load_wt2_batches(B: int, T: int, n_train: int, n_test: int, seed: int):
    train_u8 = np.fromfile(DATA_DIR / "train.bin", dtype=np.uint8)
    test_u8 = np.fromfile(DATA_DIR / "test.bin", dtype=np.uint8)
    rng = np.random.default_rng(seed)

    # Pre-materialize GPU batch bank so data loading does not pollute step timing
    tr_starts = rng.integers(0, len(train_u8) - T - 1, size=(n_train, B))
    offsets = np.arange(T + 1, dtype=np.int64)[None, None, :]
    tr_seq = train_u8[tr_starts[:, :, None] + offsets]  # (n_train, B, T+1)
    tr_x_i32 = torch.from_numpy(tr_seq[:, :, :-1].astype(np.int32)).cuda().contiguous()
    tr_y_i32 = torch.from_numpy(tr_seq[:, :, 1:].astype(np.int32)).cuda().contiguous()
    tr_x_i64 = tr_x_i32.to(torch.int64).contiguous()
    tr_y_i64 = tr_y_i32.to(torch.int64).contiguous()

    # Deterministic contiguous non-overlapping held-out test slices
    stride = (len(test_u8) - T - 1) // (n_test * B)
    te_starts = (np.arange(n_test * B, dtype=np.int64) * max(1, stride)).reshape(n_test, B)
    te_seq = test_u8[te_starts[:, :, None] + offsets]
    te_x_i32 = torch.from_numpy(te_seq[:, :, :-1].astype(np.int32)).cuda().contiguous()
    te_y_i32 = torch.from_numpy(te_seq[:, :, 1:].astype(np.int32)).cuda().contiguous()
    te_x_i64 = te_x_i32.to(torch.int64).contiguous()
    te_y_i64 = te_y_i32.to(torch.int64).contiguous()

    return (tr_x_i32, tr_y_i32, tr_x_i64, tr_y_i64), (te_x_i32, te_y_i32, te_x_i64, te_y_i64)


# ============================================================================
# Zero-Python Native GPU Step Model Wrapper (0 PyTorch Compute Ops!)
# ============================================================================
class NativeGPUStepTrainer:
    """Allocates all weights, optimizer state, and scratch buffers ONCE up front.
    During training & eval, calls ONLY librattle_gpu_step.so (ZERO PyTorch compute ops, ZERO allocations!)."""
    def __init__(self, backend: str, opt_mode: int, n_unique: int, k_loops: int,
                 B: int, T: int, D: int, FF: int, H: int, V: int, state_cpu: dict):
        self.lib = load_driver_lib()
        self.eng = get_engine(backend)
        self.backend = backend
        self.opt_mode = opt_mode
        self.n_unique = n_unique
        self.k_loops = k_loops
        self.B, self.T, self.D, self.FF, self.H, self.V = B, T, D, FF, H, V
        self.hd = D // H
        self.step_t = 0
        self.tensors = {}  # keep GPU buffers alive
        self.opt_grad_bytes = 0

        R = B * T
        n_eff = n_unique * k_loops

        def keep(name, t):
            t = t.cuda().contiguous()
            self.tensors[name] = t
            return int(t.data_ptr())

        def make_p1d(name, cpu_t, wd_mult):
            p = Param1D()
            p.W = keep(f"{name}.W", cpu_t.clone())
            p.dW = keep(f"{name}.dW", torch.zeros_like(cpu_t))
            p.M = keep(f"{name}.M", torch.zeros_like(cpu_t))
            p.V = keep(f"{name}.V", torch.zeros_like(cpu_t))
            p.N = int(cpu_t.numel())
            p.wd_mult = float(wd_mult)
            self.opt_grad_bytes += 3 * cpu_t.numel() * 4
            return p

        def make_mat2d(name, cpu_t):
            J, I = int(cpu_t.shape[0]), int(cpu_t.shape[1])
            m = Mat2D()
            m.W = keep(f"{name}.W", cpu_t.clone())
            m.M = keep(f"{name}.M", torch.zeros_like(cpu_t))
            self.opt_grad_bytes += J * I * 4  # M
            is_zerodw = (opt_mode == 2 and k_loops == 1 and backend != "cuda_cublas")
            if is_zerodw:
                m.dW = 0  # LITERALLY NOT ALLOCATED!
            else:
                m.dW = keep(f"{name}.dW", torch.zeros_like(cpu_t))
                self.opt_grad_bytes += J * I * 4
            if opt_mode == 0:
                m.V = keep(f"{name}.V", torch.zeros_like(cpu_t))
                self.opt_grad_bytes += J * I * 4
                m.r_ema = m.c_ema = m.r_sq = m.c_sq = m.inv_mr = 0
            else:
                m.V = 0
                if is_zerodw:
                    m.r_ema = keep(f"{name}.r_ema", torch.ones(J))
                    m.c_ema = keep(f"{name}.c_ema", torch.ones(I))
                    m.inv_mr = keep(f"{name}.inv_mr", torch.ones(1))
                else:
                    m.r_ema = keep(f"{name}.r_ema", torch.zeros(J))
                    m.c_ema = keep(f"{name}.c_ema", torch.zeros(I))
                    m.inv_mr = keep(f"{name}.inv_mr", torch.ones(1))
                m.r_sq = keep(f"{name}.r_sq", torch.zeros(J))
                m.c_sq = keep(f"{name}.c_sq", torch.zeros(I))
                self.opt_grad_bytes += (2 * J + 2 * I + 1) * 4
            m.J = J
            m.I = I
            return m

        ctx = StepCtx()
        ctx.n_unique = n_unique
        ctx.k_loops = k_loops
        ctx.B, ctx.T, ctx.D, ctx.FF, ctx.H, ctx.hd, ctx.V = B, T, D, FF, H, self.hd, V
        ctx.opt_mode = opt_mode
        ctx.use_cublas = 1 if backend == "cuda_cublas" else 0
        ctx._pad0 = 0

        ctx.emb = make_p1d("emb", state_cpu["emb"], 1.0)
        ctx.lnf_g = make_p1d("lnf_g", state_cpu["lnf_g"], 0.0)
        ctx.lnf_b = make_p1d("lnf_b", state_cpu["lnf_b"], 0.0)
        ctx.lm_head = make_mat2d("lm_head", state_cpu["lm_head"])

        for b in range(n_unique):
            blk = BlockParams()
            blk.n1_g = make_p1d(f"b{b}.n1_g", state_cpu[f"b{b}.n1_g"], 0.0)
            blk.n1_b = make_p1d(f"b{b}.n1_b", state_cpu[f"b{b}.n1_b"], 0.0)
            blk.n2_g = make_p1d(f"b{b}.n2_g", state_cpu[f"b{b}.n2_g"], 0.0)
            blk.n2_b = make_p1d(f"b{b}.n2_b", state_cpu[f"b{b}.n2_b"], 0.0)
            blk.w_qkv = make_mat2d(f"b{b}.w_qkv", state_cpu[f"b{b}.w_qkv"])
            blk.w_out = make_mat2d(f"b{b}.w_out", state_cpu[f"b{b}.w_out"])
            blk.w_up = make_mat2d(f"b{b}.w_up", state_cpu[f"b{b}.w_up"])
            blk.w_down = make_mat2d(f"b{b}.w_down", state_cpu[f"b{b}.w_down"])
            ctx.blocks[b] = blk

        for l in range(n_eff):
            lc = LayerCache()
            lc.x_in = keep(f"c{l}.x_in", torch.empty((B, T, D)))
            lc.x_n1 = keep(f"c{l}.x_n1", torch.empty((B, T, D)))
            lc.m1 = keep(f"c{l}.m1", torch.empty(R))
            lc.rs1 = keep(f"c{l}.rs1", torch.empty(R))
            lc.Q = keep(f"c{l}.Q", torch.empty((B, H, T, self.hd)))
            lc.K = keep(f"c{l}.K", torch.empty((B, H, T, self.hd)))
            lc.V = keep(f"c{l}.V", torch.empty((B, H, T, self.hd)))
            lc.P = keep(f"c{l}.L", torch.empty((B, H, T)))  # O(T) Flash-SDPA logsumexp (ZERO T^2 matrix!)
            lc.O = keep(f"c{l}.O", torch.empty((B, H, T, self.hd)))
            lc.O_flat = keep(f"c{l}.O_flat", torch.empty((B, T, D)))
            lc.x1 = keep(f"c{l}.x1", torch.empty((B, T, D)))
            lc.x_n2 = keep(f"c{l}.x_n2", torch.empty((B, T, D)))
            lc.m2 = keep(f"c{l}.m2", torch.empty(R))
            lc.rs2 = keep(f"c{l}.rs2", torch.empty(R))
            lc.h_up = keep(f"c{l}.h_up", torch.empty((B, T, FF)))
            lc.h_act = keep(f"c{l}.h_act", torch.empty((B, T, FF)))
            ctx.caches[l] = lc

        cos_t, sin_t = make_rope_tables(T, self.hd, device="cpu")
        ctx.cos_t = keep("cos_t", cos_t)
        ctx.sin_t = keep("sin_t", sin_t)
        ctx.x_final = keep("x_final", torch.empty((B, T, D)))
        ctx.x_lnf = keep("x_lnf", torch.empty((B, T, D)))
        ctx.mf = keep("mf", torch.empty(R))
        ctx.rsf = keep("rsf", torch.empty(R))
        ctx.logits = keep("logits", torch.empty((R, V)))
        ctx.dlogits = keep("dlogits", torch.empty((R, V)))
        ctx.buf_qkv = keep("buf_qkv", torch.empty((B, T, 3 * D)))
        ctx.buf_Q0 = keep("buf_Q0", torch.empty((B, H, T, self.hd)))
        ctx.buf_K0 = keep("buf_K0", torch.empty((B, H, T, self.hd)))
        ctx.buf_attn_out = keep("buf_attn_out", torch.empty((B, T, D)))
        ctx.buf_mlp_out = keep("buf_mlp_out", torch.empty((B, T, D)))
        ctx.buf_dy_a = keep("buf_dy_a", torch.empty((B, T, D)))
        ctx.buf_dy_b = keep("buf_dy_b", torch.empty((B, T, D)))
        ctx.buf_dh_act = keep("buf_dh_act", torch.empty((B, T, FF)))
        ctx.buf_dh_up = keep("buf_dh_up", torch.empty((B, T, FF)))
        ctx.buf_dx_n = keep("buf_dx_n", torch.empty((B, T, D)))
        ctx.buf_dO_flat = keep("buf_dO_flat", torch.empty((B, T, D)))
        ctx.buf_dO = keep("buf_dO", torch.empty((B, H, T, self.hd)))
        ctx.buf_dQ = keep("buf_dQ", torch.empty((B, H, T, self.hd)))
        ctx.buf_dK = keep("buf_dK", torch.empty((B, H, T, self.hd)))
        ctx.buf_dV = keep("buf_dV", torch.empty((B, H, T, self.hd)))
        ctx.buf_dQ0 = keep("buf_dQ0", torch.empty((B, H, T, self.hd)))
        ctx.buf_dK0 = keep("buf_dK0", torch.empty((B, H, T, self.hd)))
        ctx.buf_dS = keep("buf_Dbuf", torch.empty((B, H, T)))  # O(T) Flash-SDPA D_buf (ZERO T^2 dS!)
        ctx.buf_dqkv = keep("buf_dqkv", torch.empty((B, T, 3 * D)))

        self.loss_buf = torch.zeros(1, device="cuda", dtype=torch.float32)
        self.loss_ptr = int(self.loss_buf.data_ptr())
        self.ctx = ctx
        self.ctx_ptr = ctypes.byref(self.ctx)

    def train_step(self, x_i32_ptr: int, y_i32_ptr: int, lr: float, wd: float = 0.01, clip: float = 10.0):
        self.step_t += 1
        self.lib.gpu_train_step(
            self.eng, self.ctx_ptr, x_i32_ptr, y_i32_ptr, self.loss_ptr,
            self.step_t, lr, 0.9, 0.999, 1e-8, wd, clip,
        )

    def last_loss(self) -> float:
        return float(self.loss_buf.item())

    def eval_bpb(self, te_x_i32: torch.Tensor, te_y_i32: torch.Tensor) -> float:
        tot = 0.0
        n = te_x_i32.shape[0]
        for i in range(n):
            self.lib.gpu_forward_loss(
                self.eng, self.ctx_ptr,
                int(te_x_i32[i].data_ptr()), int(te_y_i32[i].data_ptr()), self.loss_ptr,
            )
            tot += float(self.loss_buf.item())
        return (tot / n) / math.log(2.0)

    def extract_weights_cpu(self) -> dict:
        out = {}
        for k, t in self.tensors.items():
            if k.endswith(".W"):
                out[k[:-2]] = t.detach().cpu().clone()
        return out


# ============================================================================
# Exact PyTorch Reference Models & Factored Optimizer
# ============================================================================
def apply_rope_torch(x, cos_t, sin_t):
    c = cos_t[None, None, :, :]
    s = sin_t[None, None, :, :]
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)


class TorchBlock(nn.Module):
    def __init__(self, D: int, FF: int, H: int):
        super().__init__()
        self.D, self.FF, self.H, self.hd = D, FF, H, D // H
        self.n1 = nn.LayerNorm(D)
        self.n2 = nn.LayerNorm(D)
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.out = nn.Linear(D, D, bias=False)
        self.up = nn.Linear(D, FF, bias=False)
        self.down = nn.Linear(FF, D, bias=False)

    def forward(self, x, cos_t, sin_t):
        B, T, D = x.shape
        qkv = self.qkv(self.n1(x)).reshape(B, T, 3, self.H, self.hd).permute(2, 0, 3, 1, 4)
        q = apply_rope_torch(qkv[0], cos_t, sin_t)
        k = apply_rope_torch(qkv[1], cos_t, sin_t)
        v = qkv[2]
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(o.transpose(1, 2).contiguous().reshape(B, T, D))
        return x + self.down(F.gelu(self.up(self.n2(x)), approximate="tanh"))


class TorchLM(nn.Module):
    def __init__(self, n_unique: int, k_loops: int, D: int, FF: int, H: int, T: int, V: int, state_cpu: dict):
        super().__init__()
        self.n_unique, self.k_loops = n_unique, k_loops
        self.emb = nn.Embedding(V, D)
        self.blocks = nn.ModuleList([TorchBlock(D, FF, H) for _ in range(n_unique)])
        self.fn = nn.LayerNorm(D)
        self.head = nn.Linear(D, V, bias=False)
        cos_t, sin_t = make_rope_tables(T, D // H, device="cpu")
        self.register_buffer("cos_t", cos_t)
        self.register_buffer("sin_t", sin_t)
        with torch.no_grad():
            self.emb.weight.copy_(state_cpu["emb"])
            self.fn.weight.copy_(state_cpu["lnf_g"])
            self.fn.bias.copy_(state_cpu["lnf_b"])
            self.head.weight.copy_(state_cpu["lm_head"])
            for b in range(n_unique):
                blk = self.blocks[b]
                blk.n1.weight.copy_(state_cpu[f"b{b}.n1_g"])
                blk.n1.bias.copy_(state_cpu[f"b{b}.n1_b"])
                blk.n2.weight.copy_(state_cpu[f"b{b}.n2_g"])
                blk.n2.bias.copy_(state_cpu[f"b{b}.n2_b"])
                blk.qkv.weight.copy_(state_cpu[f"b{b}.w_qkv"])
                blk.out.weight.copy_(state_cpu[f"b{b}.w_out"])
                blk.up.weight.copy_(state_cpu[f"b{b}.w_up"])
                blk.down.weight.copy_(state_cpu[f"b{b}.w_down"])

    def forward(self, x_i64):
        h = self.emb(x_i64)
        for l in range(self.n_unique * self.k_loops):
            h = self.blocks[l % self.n_unique](h, self.cos_t, self.sin_t)
        return self.head(self.fn(h))

    def extract_weights_cpu(self) -> dict:
        sd = {
            "emb": self.emb.weight.detach().cpu().clone(),
            "lnf_g": self.fn.weight.detach().cpu().clone(),
            "lnf_b": self.fn.bias.detach().cpu().clone(),
            "lm_head": self.head.weight.detach().cpu().clone(),
        }
        for b, blk in enumerate(self.blocks):
            sd[f"b{b}.n1_g"] = blk.n1.weight.detach().cpu().clone()
            sd[f"b{b}.n1_b"] = blk.n1.bias.detach().cpu().clone()
            sd[f"b{b}.n2_g"] = blk.n2.weight.detach().cpu().clone()
            sd[f"b{b}.n2_b"] = blk.n2.bias.detach().cpu().clone()
            sd[f"b{b}.w_qkv"] = blk.qkv.weight.detach().cpu().clone()
            sd[f"b{b}.w_out"] = blk.out.weight.detach().cpu().clone()
            sd[f"b{b}.w_up"] = blk.up.weight.detach().cpu().clone()
            sd[f"b{b}.w_down"] = blk.down.weight.detach().cpu().clone()
        return sd


class TorchFactoredAdamW:
    """Exact PyTorch GPU twin of Fused-Exact Factored AdamW (matches opt_mode=1)."""
    def __init__(self, model: TorchLM, lr: float, wd: float = 0.01, beta1=0.9, beta2=0.999, eps=1e-8, clip=10.0):
        self.lr, self.wd, self.b1, self.b2, self.eps, self.clip = lr, wd, beta1, beta2, eps, clip
        self.t = 0
        self.mat2d = []
        self.p1d = []
        self.opt_grad_bytes = 0
        for name, p in model.named_parameters():
            is_mat = (p.ndim == 2 and "emb" not in name)
            wd_m = 0.0 if (p.ndim == 1) else 1.0
            if is_mat:
                J, I = p.shape
                self.mat2d.append((p, torch.zeros_like(p), torch.zeros(J, device=p.device), torch.zeros(I, device=p.device), wd_m))
                self.opt_grad_bytes += (2 * J * I + J + I) * 4
            else:
                self.p1d.append((p, torch.zeros_like(p), torch.zeros_like(p), wd_m))
                self.opt_grad_bytes += 3 * p.numel() * 4

    @torch.no_grad()
    def step(self):
        self.t += 1
        inv_bc1 = 1.0 / (1.0 - self.b1 ** self.t)
        inv_bc2 = 1.0 / (1.0 - self.b2 ** self.t)
        for p, m, r_ema, c_ema, wd_m in self.mat2d:
            g_raw = p.grad
            if g_raw is None:
                continue
            r_sq = (g_raw * g_raw).mean(dim=1)
            c_sq = (g_raw * g_raw).mean(dim=0)
            r_ema.mul_(self.b2).add_(r_sq, alpha=1.0 - self.b2)
            c_ema.mul_(self.b2).add_(c_sq, alpha=1.0 - self.b2)
            inv_mr = inv_bc2 / torch.clamp(r_ema.mean(), min=self.eps)
            g = torch.nan_to_num(g_raw, nan=0.0).clamp(-self.clip, self.clip)
            m.mul_(self.b1).add_(g, alpha=1.0 - self.b1)
            v_hat = torch.clamp((r_ema[:, None] * c_ema[None, :]) * inv_mr, min=self.eps)
            p.mul_(1.0 - self.lr * self.wd * wd_m)
            p.addcdiv_(m * inv_bc1, v_hat.sqrt() + self.eps, value=-self.lr)
        for p, m, v, wd_m in self.p1d:
            g_raw = p.grad
            if g_raw is None:
                continue
            g = torch.nan_to_num(g_raw, nan=0.0).clamp(-self.clip, self.clip)
            m.mul_(self.b1).add_(g, alpha=1.0 - self.b1)
            v.mul_(self.b2).addcmul_(g, g, value=1.0 - self.b2)
            p.mul_(1.0 - self.lr * self.wd * wd_m)
            p.addcdiv_(m * inv_bc1, (v * inv_bc2).sqrt() + self.eps, value=-self.lr)


def build_torch_adamw(model: TorchLM, lr: float, wd: float = 0.01):
    decay = [p for _, p in model.named_parameters() if p.ndim >= 2]
    nodecay = [p for _, p in model.named_parameters() if p.ndim < 2]
    opt_grad_bytes = sum(3 * p.numel() * 4 for p in model.parameters())
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": wd}, {"params": nodecay, "weight_decay": 0.0}],
        lr=lr, betas=(0.9, 0.999), eps=1e-8, fused=True,
    )
    return opt, opt_grad_bytes


@torch.no_grad()
def eval_torch_bpb(model: nn.Module, te_x_i64: torch.Tensor, te_y_i64: torch.Tensor) -> float:
    tot = 0.0
    n = te_x_i64.shape[0]
    for i in range(n):
        logits = model(te_x_i64[i])
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), te_y_i64[i].view(-1))
        tot += float(loss.item())
    return (tot / n) / math.log(2.0)


# ============================================================================
# Rattle v1 PyLoop Baseline (2026-12-25) Wrapper
# ============================================================================
_V1_LOADED = False


def make_rattle_v1(D: int, FF: int, H: int, T: int, V: int, state_cpu: dict):
    global _V1_LOADED
    if str(V1_DIR) not in sys.path:
        sys.path.insert(0, str(V1_DIR))
    import rattle_fullgraph_engine as rfge
    if not _V1_LOADED:
        rfge.load(
            V1_DIR / "rattle_gpu_k16.cubin",
            V1_DIR / "rattle_fullgraph_nn_sm75.cubin",
            V1_DIR / "db_kernels_v2.cubin",
        )
        _V1_LOADED = True
    m = rfge.RattleFullGraphLM(n_layers=4, d=D, ff=FF, heads=H, t=T, vocab=V, seed=8201)
    with torch.no_grad():
        m.emb.copy_(state_cpu["emb"].cuda())
        m.fn_g.copy_(state_cpu["lnf_g"].cuda())
        m.fn_b.copy_(state_cpu["lnf_b"].cuda())
        m.w_head.copy_(state_cpu["lm_head"].cuda())
        for b in range(4):
            blk = m.blocks[b]
            blk.n1_g.copy_(state_cpu[f"b{b}.n1_g"].cuda())
            blk.n1_b.copy_(state_cpu[f"b{b}.n1_b"].cuda())
            blk.n2_g.copy_(state_cpu[f"b{b}.n2_g"].cuda())
            blk.n2_b.copy_(state_cpu[f"b{b}.n2_b"].cuda())
            blk.w_qkv.copy_(state_cpu[f"b{b}.w_qkv"].cuda())
            blk.w_out.copy_(state_cpu[f"b{b}.w_out"].cuda())
            blk.w_up.copy_(state_cpu[f"b{b}.w_up"].cuda())
            blk.w_down.copy_(state_cpu[f"b{b}.w_down"].cuda())
    opt_grad_bytes = sum(3 * p[1].numel() * 4 for p in m.all_param_tuples())
    return rfge, m, opt_grad_bytes


# ============================================================================
# 1) 20-Step End-to-End Numerical Parity Qualification
# ============================================================================
def run_parity_check(task_name: str, n_unique: int, k_loops: int, B: int, T: int, D: int, FF: int, H: int, V: int, lr: float):
    print(f"\n=== 20-STEP PARITY QUALIFICATION: {task_name} (n_unique={n_unique}, K={k_loops}, B={B}, T={T}) ===", flush=True)
    sd = make_canonical_state(n_unique, D, FF, V, seed=8201)
    (tr_x32, tr_y32, tr_x64, tr_y64), _ = load_wt2_batches(B, T, 25, 4, seed=9001)
    n_steps = 20

    # A. PyTorch AdamW vs Rattle-v2-PTX-Unfused vs cuBLAS-Unfused
    t_adamw = TorchLM(n_unique, k_loops, D, FF, H, T, V, sd).cuda()
    opt_adamw, _ = build_torch_adamw(t_adamw, lr=lr, wd=0.01)
    r_unfused = NativeGPUStepTrainer("rattle_ptx", 0, n_unique, k_loops, B, T, D, FF, H, V, sd)
    c_blas = NativeGPUStepTrainer("cuda_cublas", 0, n_unique, k_loops, B, T, D, FF, H, V, sd)

    max_l_ptx_adamw, max_l_blas_adamw = 0.0, 0.0
    for s in range(n_steps):
        opt_adamw.zero_grad(set_to_none=True)
        logits = t_adamw(tr_x64[s])
        loss = F.cross_entropy(logits.view(-1, V), tr_y64[s].view(-1))
        loss.backward()
        opt_adamw.step()
        l_ref = float(loss.item())

        r_unfused.train_step(int(tr_x32[s].data_ptr()), int(tr_y32[s].data_ptr()), lr=lr, wd=0.01, clip=10.0)
        l_ptx = r_unfused.last_loss()
        c_blas.train_step(int(tr_x32[s].data_ptr()), int(tr_y32[s].data_ptr()), lr=lr, wd=0.01, clip=10.0)
        l_blas = c_blas.last_loss()
        max_l_ptx_adamw = max(max_l_ptx_adamw, abs(l_ref - l_ptx))
        max_l_blas_adamw = max(max_l_blas_adamw, abs(l_ref - l_blas))

    def weight_diff(w1, w2):
        mx = 0.0
        ms = []
        for k in w1:
            d = (w1[k] - w2[k]).abs()
            mx = max(mx, float(d.max().item()))
            ms.append(float(d.mean().item()))
        return mx, sum(ms) / len(ms)

    w_ref = t_adamw.extract_weights_cpu()
    w_ptx_u = r_unfused.extract_weights_cpu()
    w_blas = c_blas.extract_weights_cpu()
    mx_w_u, mn_w_u = weight_diff(w_ref, w_ptx_u)
    mx_w_b, mn_w_b = weight_diff(w_ref, w_blas)

    # B. PyTorch Factored vs Rattle-v2-PTX-Fused-Exact vs CUDA-C++-Fused-Exact
    t_fac = TorchLM(n_unique, k_loops, D, FF, H, T, V, sd).cuda()
    opt_fac = TorchFactoredAdamW(t_fac, lr=lr, wd=0.01, clip=10.0)
    r_exact = NativeGPUStepTrainer("rattle_ptx", 1, n_unique, k_loops, B, T, D, FF, H, V, sd)
    c_exact = NativeGPUStepTrainer("cuda_cpp", 1, n_unique, k_loops, B, T, D, FF, H, V, sd)

    max_l_fac_ptx, max_l_fac_cpp = 0.0, 0.0
    for s in range(n_steps):
        t_fac.zero_grad(set_to_none=True)
        logits = t_fac(tr_x64[s])
        loss = F.cross_entropy(logits.view(-1, V), tr_y64[s].view(-1))
        loss.backward()
        opt_fac.step()
        l_ref = float(loss.item())

        r_exact.train_step(int(tr_x32[s].data_ptr()), int(tr_y32[s].data_ptr()), lr=lr, wd=0.01, clip=10.0)
        l_re = r_exact.last_loss()
        c_exact.train_step(int(tr_x32[s].data_ptr()), int(tr_y32[s].data_ptr()), lr=lr, wd=0.01, clip=10.0)
        l_ce = c_exact.last_loss()
        max_l_fac_ptx = max(max_l_fac_ptx, abs(l_ref - l_re))
        max_l_fac_cpp = max(max_l_fac_cpp, abs(l_re - l_ce))

    mx_w_fe, mn_w_fe = weight_diff(t_fac.extract_weights_cpu(), r_exact.extract_weights_cpu())
    mx_w_rc, mn_w_rc = weight_diff(r_exact.extract_weights_cpu(), c_exact.extract_weights_cpu())

    res = {
        "steps": n_steps,
        "rattle_unfused_vs_pytorch_adamw": {"max_loss_diff": max_l_ptx_adamw, "max_w_diff": mx_w_u, "mean_w_diff": mn_w_u},
        "cublas_unfused_vs_pytorch_adamw": {"max_loss_diff": max_l_blas_adamw, "max_w_diff": mx_w_b, "mean_w_diff": mn_w_b},
        "rattle_fused_exact_vs_pytorch_factored": {"max_loss_diff": max_l_fac_ptx, "max_w_diff": mx_w_fe, "mean_w_diff": mn_w_fe},
        "rattle_fused_exact_vs_cuda_cpp_exact": {"max_loss_diff": max_l_fac_cpp, "max_w_diff": mx_w_rc, "mean_w_diff": mn_w_rc},
    }

    # C. Rattle-v2-PTX-Fused-ZeroDW vs CUDA-C++-Fused-ZeroDW (k_loops == 1)
    if k_loops == 1:
        r_zdw = NativeGPUStepTrainer("rattle_ptx", 2, n_unique, k_loops, B, T, D, FF, H, V, sd)
        c_zdw = NativeGPUStepTrainer("cuda_cpp", 2, n_unique, k_loops, B, T, D, FF, H, V, sd)
        max_l_zdw = 0.0
        for s in range(n_steps):
            r_zdw.train_step(int(tr_x32[s].data_ptr()), int(tr_y32[s].data_ptr()), lr=lr, wd=0.01, clip=10.0)
            c_zdw.train_step(int(tr_x32[s].data_ptr()), int(tr_y32[s].data_ptr()), lr=lr, wd=0.01, clip=10.0)
            max_l_zdw = max(max_l_zdw, abs(r_zdw.last_loss() - c_zdw.last_loss()))
        mx_w_z, mn_w_z = weight_diff(r_zdw.extract_weights_cpu(), c_zdw.extract_weights_cpu())
        res["rattle_fused_zerodw_vs_cuda_cpp_zerodw"] = {
            "max_loss_diff": max_l_zdw, "max_w_diff": mx_w_z, "mean_w_diff": mn_w_z,
            "final_loss_rattle_zdw": r_zdw.last_loss(), "final_loss_exact_fac": r_exact.last_loss(),
        }

    print(json.dumps(res, indent=2), flush=True)
    assert max_l_ptx_adamw < 1e-3, f"Unfused AdamW parity drift too high: {max_l_ptx_adamw}"
    assert max_l_fac_ptx < 1e-3, f"Fused-Exact parity drift too high: {max_l_fac_ptx}"
    assert max_l_fac_cpp < 5e-4 and mn_w_rc < 1e-5, f"Rattle vs CUDA C++ exact parity drift: {max_l_fac_cpp}, {mn_w_rc}"
    if k_loops == 1:
        z = res["rattle_fused_zerodw_vs_cuda_cpp_zerodw"]
        assert z["max_loss_diff"] < 1e-3 and z["mean_w_diff"] < 1e-5
    del t_adamw, r_unfused, c_blas, t_fac, r_exact, c_exact
    gc.collect(); torch.cuda.empty_cache()
    return res


# ============================================================================
# 2) Single Arm Timed Run (Equal-Step + Equal-Wall-Clock Held-Out Test bpb)
# ============================================================================
def run_arm_once(arm: str, n_unique: int, k_loops: int, B: int, T: int, D: int, FF: int, H: int, V: int,
                 sd_cpu: dict, train_bank, test_bank, lr: float, eq_steps: int, wall_budget_s: float):
    tr_x32, tr_y32, tr_x64, tr_y64 = train_bank
    te_x32, te_y32, te_x64, te_y64 = test_bank
    n_bank = tr_x32.shape[0]
    tr_x32_ptrs = [int(tr_x32[i].data_ptr()) for i in range(n_bank)]
    tr_y32_ptrs = [int(tr_y32[i].data_ptr()) for i in range(n_bank)]

    gc.collect(); torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    is_native = arm in {
        "cuda_cpp_unfused_adamw", "cuda_cublas_unfused_adamw",
        "rattle_v2_ptx_unfused_adamw", "rattle_v2_ptx_fused_exact",
        "rattle_v2_ptx_fused_zerodw", "cuda_cpp_fused_zerodw", "cuda_cpp_fused_exact",
    }

    if is_native:
        cfg_map = {
            "cuda_cpp_unfused_adamw": ("cuda_cpp", 0),
            "cuda_cublas_unfused_adamw": ("cuda_cublas", 0),
            "rattle_v2_ptx_unfused_adamw": ("rattle_ptx", 0),
            "rattle_v2_ptx_fused_exact": ("rattle_ptx", 1),
            "rattle_v2_ptx_fused_zerodw": ("rattle_ptx", 2),
            "cuda_cpp_fused_zerodw": ("cuda_cpp", 2),
            "cuda_cpp_fused_exact": ("cuda_cpp", 1),
        }
        backend, opt_mode = cfg_map[arm]
        # Warmup on throwaway engine? No, just warm 5 steps then re-init cleanly so state is 100% seed-pure!
        warm = NativeGPUStepTrainer(backend, opt_mode, n_unique, k_loops, B, T, D, FF, H, V, sd_cpu)
        for w in range(5):
            warm.train_step(tr_x32_ptrs[w % n_bank], tr_y32_ptrs[w % n_bank], lr=lr, wd=0.01, clip=10.0)
        torch.cuda.synchronize()
        del warm; gc.collect(); torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        tr = NativeGPUStepTrainer(backend, opt_mode, n_unique, k_loops, B, T, D, FF, H, V, sd_cpu)
        tr.lib.engine_reset_launches(tr.eng)
        torch.cuda.synchronize()

        elapsed_s = 0.0
        steps = 0
        eq_ms_per_step = None
        eq_test_bpb = None
        launches_per_step = None

        t0 = time.perf_counter()
        while True:
            idx = steps % n_bank
            tr.train_step(tr_x32_ptrs[idx], tr_y32_ptrs[idx], lr=lr, wd=0.01, clip=10.0)
            steps += 1
            if steps == 1:
                torch.cuda.synchronize()
                launches_per_step = int(tr.lib.engine_get_launches(tr.eng))
            if steps == eq_steps:
                torch.cuda.synchronize()
                elapsed_s += time.perf_counter() - t0
                eq_ms_per_step = (elapsed_s * 1000.0) / steps
                eq_test_bpb = tr.eval_bpb(te_x32, te_y32)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
            if steps % 10 == 0 or steps >= eq_steps:
                # Check elapsed wall time cleanly every 10 steps (sync only when near budget)
                if (elapsed_s + (time.perf_counter() - t0)) >= wall_budget_s:
                    torch.cuda.synchronize()
                    elapsed_s += time.perf_counter() - t0
                    if elapsed_s >= wall_budget_s:
                        break
                    t0 = time.perf_counter()

        final_test_bpb = tr.eval_bpb(te_x32, te_y32)
        final_train_loss = tr.last_loss()
        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        opt_grad_mb = tr.opt_grad_bytes / (1024.0 * 1024.0)
        del tr

    elif arm == "rattle_v1_pyloop":
        rfge, warm, _ = make_rattle_v1(D, FF, H, T, V, sd_cpu)
        for w in range(3):
            warm.train_step(tr_x32[w % n_bank], tr_y32[w % n_bank], lr=lr, wd=0.01, max_norm=10.0)
        torch.cuda.synchronize()
        del warm; gc.collect(); torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        rfge, m, opt_grad_bytes = make_rattle_v1(D, FF, H, T, V, sd_cpu)
        rfge.reset_counts()
        te_pairs = [(te_x32[i], te_y32[i]) for i in range(te_x32.shape[0])]
        torch.cuda.synchronize()

        elapsed_s = 0.0
        steps = 0
        eq_ms_per_step = None
        eq_test_bpb = None
        launches_per_step = None
        final_train_loss = 0.0

        t0 = time.perf_counter()
        while True:
            idx = steps % n_bank
            final_train_loss = m.train_step(tr_x32[idx], tr_y32[idx], lr=lr, wd=0.01, max_norm=10.0)
            steps += 1
            if steps == 1:
                launches_per_step = int(sum(v for k, v in rfge.COUNT.items() if k != "pytorch_compute_ops"))
            if steps == eq_steps:
                torch.cuda.synchronize()
                elapsed_s += time.perf_counter() - t0
                eq_ms_per_step = (elapsed_s * 1000.0) / steps
                eq_test_bpb = m.eval_bpb(te_pairs)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
            if (elapsed_s + (time.perf_counter() - t0)) >= wall_budget_s:
                torch.cuda.synchronize()
                elapsed_s += time.perf_counter() - t0
                if elapsed_s >= wall_budget_s:
                    break
                t0 = time.perf_counter()

        final_test_bpb = m.eval_bpb(te_pairs)
        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        opt_grad_mb = opt_grad_bytes / (1024.0 * 1024.0)
        del m

    elif arm in {"pytorch_eager_adamw", "pytorch_eager_factored", "pytorch_compile_factored"}:
        use_compile = (arm == "pytorch_compile_factored")
        use_factored = (arm != "pytorch_eager_adamw")

        def make_t():
            base = TorchLM(n_unique, k_loops, D, FF, H, T, V, sd_cpu).cuda()
            mod = torch.compile(base) if use_compile else base
            if use_factored:
                opt = TorchFactoredAdamW(base, lr=lr, wd=0.01, clip=10.0)
                ogb = opt.opt_grad_bytes
            else:
                opt, ogb = build_torch_adamw(base, lr=lr, wd=0.01)
            return base, mod, opt, ogb

        # Warmup (especially important for torch.compile!)
        try:
            _, wmod, wopt, _ = make_t()
            for w in range(5):
                if use_factored:
                    wmod.zero_grad(set_to_none=True)
                else:
                    wopt.zero_grad(set_to_none=True)
                lg = wmod(tr_x64[w % n_bank])
                ls = F.cross_entropy(lg.view(-1, V), tr_y64[w % n_bank].view(-1))
                ls.backward()
                wopt.step()
            torch.cuda.synchronize()
            del wmod, wopt
        except Exception as e:
            return {"arm": arm, "status": "unavailable", "error": f"{type(e).__name__}: {e}"}

        gc.collect(); torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        base, mod, opt, opt_grad_bytes = make_t()
        torch.cuda.synchronize()

        elapsed_s = 0.0
        steps = 0
        eq_ms_per_step = None
        eq_test_bpb = None
        launches_per_step = None
        final_train_loss = 0.0

        t0 = time.perf_counter()
        while True:
            idx = steps % n_bank
            if use_factored:
                base.zero_grad(set_to_none=True)
            else:
                opt.zero_grad(set_to_none=True)
            lg = mod(tr_x64[idx])
            ls = F.cross_entropy(lg.view(-1, V), tr_y64[idx].view(-1))
            ls.backward()
            opt.step()
            steps += 1
            if steps == eq_steps:
                torch.cuda.synchronize()
                elapsed_s += time.perf_counter() - t0
                eq_ms_per_step = (elapsed_s * 1000.0) / steps
                eq_test_bpb = eval_torch_bpb(base, te_x64, te_y64)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
            if steps % 5 == 0 or steps >= eq_steps:
                if (elapsed_s + (time.perf_counter() - t0)) >= wall_budget_s:
                    torch.cuda.synchronize()
                    elapsed_s += time.perf_counter() - t0
                    if elapsed_s >= wall_budget_s:
                        break
                    t0 = time.perf_counter()

        final_train_loss = float(ls.item())
        final_test_bpb = eval_torch_bpb(base, te_x64, te_y64)
        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        opt_grad_mb = opt_grad_bytes / (1024.0 * 1024.0)
        del base, mod, opt
    else:
        raise ValueError(arm)

    gc.collect(); torch.cuda.empty_cache()
    avg_ms = (elapsed_s * 1000.0) / steps
    tok_per_s = (steps * B * T) / elapsed_s
    return {
        "arm": arm,
        "status": "ok",
        "steps_in_budget": steps,
        "elapsed_s": round(elapsed_s, 4),
        "ms_per_step": round(avg_ms, 4),
        "tok_per_sec": round(tok_per_s, 1),
        "eq_steps": eq_steps,
        "eq_ms_per_step": round(eq_ms_per_step, 4) if eq_ms_per_step is not None else None,
        "eq_test_bpb": round(eq_test_bpb, 5) if eq_test_bpb is not None else None,
        "wall_test_bpb": round(final_test_bpb, 5),
        "final_train_loss": round(final_train_loss, 5),
        "opt_plus_grad_mib": round(opt_grad_mb, 3),
        "peak_vram_mib": round(peak_vram_mb, 2),
        "launches_per_step": launches_per_step,
        "pytorch_compute_ops": 0 if (is_native or arm == "rattle_v1_pyloop") else "PyTorch",
    }


def summarize_task(runs_by_arm: dict):
    summary = {}
    for arm, rs in runs_by_arm.items():
        ok = [r for r in rs if r.get("status") == "ok"]
        if not ok:
            summary[arm] = {"status": "unavailable", "errors": [r.get("error") for r in rs]}
            continue
        def med(k):
            vals = [r[k] for r in ok if r[k] is not None]
            return round(statistics.median(vals), 5) if vals else None
        def mean_std(k):
            vals = [r[k] for r in ok if r[k] is not None]
            if not vals: return None, None
            m = statistics.mean(vals)
            s = statistics.stdev(vals) if len(vals) > 1 else 0.0
            return round(m, 5), round(s, 5)
        ms_m, ms_s = mean_std("ms_per_step")
        bpb_m, bpb_s = mean_std("wall_test_bpb")
        eq_bpb_m, eq_bpb_s = mean_std("eq_test_bpb")
        summary[arm] = {
            "status": "ok",
            "n_seeds": len(ok),
            "median_ms_per_step": round(med("ms_per_step"), 4),
            "mean_ms_per_step": round(ms_m, 4),
            "std_ms_per_step": round(ms_s, 4),
            "median_tok_per_sec": round(med("tok_per_sec"), 1),
            "median_steps": int(med("steps_in_budget")),
            "median_eq_test_bpb": med("eq_test_bpb"),
            "mean_eq_test_bpb": eq_bpb_m,
            "median_wall_test_bpb": med("wall_test_bpb"),
            "mean_wall_test_bpb": bpb_m,
            "std_wall_test_bpb": bpb_s,
            "opt_plus_grad_mib": ok[0]["opt_plus_grad_mib"],
            "peak_vram_mib": round(med("peak_vram_mib"), 2),
            "launches_per_step": ok[0]["launches_per_step"],
            "pytorch_compute_ops": ok[0]["pytorch_compute_ops"],
        }
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Fast parity + 1-seed 2.5s speed probe")
    ap.add_argument("--wall-s", type=float, default=15.0, help="Matched wall-clock training budget per seed")
    ap.add_argument("--eq-steps", type=int, default=250, help="Equal-step held-out test checkpoint")
    args = ap.parse_args()

    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu_name} | PyTorch: {torch.__version__} | CUDA: {torch.version.cuda}", flush=True)

    # 1) 20-step exact numerical parity on BOTH tasks
    parity_4l = run_parity_check("rope_lm_4l_w192", 4, 1, 8, 64, 192, 384, 6, 256, lr=1e-3)
    parity_k2 = run_parity_check("looped_k2_w192", 2, 2, 16, 128, 192, 384, 6, 256, lr=1e-3)

    seeds = [8201] if args.smoke else [8201, 8202, 8203]
    wall_s = 2.5 if args.smoke else args.wall_s
    eq_steps = 40 if args.smoke else args.eq_steps
    n_test = 16 if args.smoke else 64

    tasks = [
        {
            "name": "rope_lm_4l_w192",
            "n_unique": 4, "k_loops": 1, "B": 8, "T": 64, "D": 192, "FF": 384, "H": 6, "V": 256,
            "lr": 1e-3,
            "arms": [
                "pytorch_eager_adamw",
                "pytorch_eager_factored",
                "pytorch_compile_factored",
                "rattle_v1_pyloop",
                "cuda_cpp_unfused_adamw",
                "cuda_cublas_unfused_adamw",
                "rattle_v2_ptx_unfused_adamw",
                "rattle_v2_ptx_fused_exact",
                "rattle_v2_ptx_fused_zerodw",
                "cuda_cpp_fused_zerodw",
            ],
        },
        {
            "name": "looped_k2_w192",
            "n_unique": 2, "k_loops": 2, "B": 16, "T": 128, "D": 192, "FF": 384, "H": 6, "V": 256,
            "lr": 1e-3,
            "arms": [
                "pytorch_eager_adamw",
                "pytorch_eager_factored",
                "pytorch_compile_factored",
                "cuda_cpp_unfused_adamw",
                "cuda_cublas_unfused_adamw",
                "rattle_v2_ptx_fused_exact",
                "cuda_cpp_fused_exact",
            ],
        },
    ]

    report = {
        "gpu": gpu_name,
        "pytorch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "mode": "smoke" if args.smoke else "full_3seed",
        "seeds": seeds,
        "wall_budget_s": wall_s,
        "eq_steps": eq_steps,
        "n_test_batches": n_test,
        "corpus": {
            "train_path": str(DATA_DIR / "train.bin"),
            "test_path": str(DATA_DIR / "test.bin"),
            "train_bytes": (DATA_DIR / "train.bin").stat().st_size,
            "test_bytes": (DATA_DIR / "test.bin").stat().st_size,
        },
        "parity": {"rope_lm_4l_w192": parity_4l, "looped_k2_w192": parity_k2},
        "tasks": {},
    }

    for tc in tasks:
        tname = tc["name"]
        print(f"\n================ BENCHMARK TASK: {tname} ================", flush=True)
        arms = tc["arms"]
        runs_by_arm = {a: [] for a in arms}
        raw_runs = []
        n_params = sum(v.numel() for v in make_canonical_state(tc["n_unique"], tc["D"], tc["FF"], tc["V"], 8201).values())

        for si, seed in enumerate(seeds):
            sd_cpu = make_canonical_state(tc["n_unique"], tc["D"], tc["FF"], tc["V"], seed)
            n_bank = 3072 if (tc["B"] * tc["T"] <= 512) else 1024
            train_bank, test_bank = load_wt2_batches(tc["B"], tc["T"], n_bank, n_test, seed + 1000)
            # Rotate arm order across seeds to cancel thermal drift
            rot = arms[si % len(arms):] + arms[:si % len(arms)]
            for arm in rot:
                r = run_arm_once(
                    arm, tc["n_unique"], tc["k_loops"], tc["B"], tc["T"],
                    tc["D"], tc["FF"], tc["H"], tc["V"],
                    sd_cpu, train_bank, test_bank, tc["lr"], eq_steps, wall_s,
                )
                r["seed"] = seed
                runs_by_arm[arm].append(r)
                raw_runs.append(r)
                if r["status"] == "ok":
                    print(
                        f"  [{tname} seed={seed}] {arm:28s} | "
                        f"{r['ms_per_step']:7.3f} ms/step | {r['tok_per_sec']:8.1f} tok/s | "
                        f"steps={r['steps_in_budget']:4d} | eq_bpb={r['eq_test_bpb']} | "
                        f"wall_bpb={r['wall_test_bpb']:.5f} | opt+g={r['opt_plus_grad_mib']:.2f} MiB | "
                        f"peak={r['peak_vram_mib']:.1f} MiB | launches={r['launches_per_step']}",
                        flush=True,
                    )
                else:
                    print(f"  [{tname} seed={seed}] {arm:28s} | UNAVAILABLE: {r['error']}", flush=True)

        summary = summarize_task(runs_by_arm)
        report["tasks"][tname] = {
            "config": {k: tc[k] for k in ["n_unique", "k_loops", "B", "T", "D", "FF", "H", "V", "lr"]},
            "n_params": n_params,
            "summary": summary,
            "raw_runs": raw_runs,
        }

    out_name = "fulltrain_gpu_smoke_report.json" if args.smoke else "fulltrain_gpu_bench_report.json"
    out_path = WORK_DIR / out_name
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSAVED: {out_path} ({out_path.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
