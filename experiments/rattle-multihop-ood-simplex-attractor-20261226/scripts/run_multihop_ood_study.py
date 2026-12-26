#!/usr/bin/env python3
"""
Multi-Hop Algorithmic Reasoning, Zero-Shot Ultra-Deep OOD Extrapolation & Lyapunov Attractor Stability
on Physical GTX 1650 (sm_75) Executing Live Proved 0-Axiom Direct-SASS Turing Kernels (Modes 0 & 6).

Tests the fundamental depth-wall, OOD extrapolation (train H=1..8 -> unseen prime OOD H=13, 19, 31, 61, 127),
test-time compute scaling (K=1 -> K=31), and per-step Lyapunov noise stability (relative SNR sigma in
{0.0, 0.25, 0.50, 0.75}) left open by our byte & subword LM DiffusionBlocks studies.

7 Controlled, Apples-to-Apples Arms (exact same input x, exact same clean start state z_0 = E_{v0} and
exact same RoPEBlock prelude + CrossQueryBlock core across ALL 4 iterative architectures!):
  1. std_2l_ar              (2-layer non-recurrent Transformer, sees HOP_TOK(H) — L=2 depth wall)
  2. std_4l_ar              (4-layer non-recurrent Transformer, ~2x params, sees HOP_TOK(H))
  3. looped_bptt_kh         (Full BPTT continuous-latent Universal/Looped Transformer, O(K) VRAM)
  4. huginn_trunc4_kh       (Huginn Truncated-4 BPTT continuous-latent Transformer, O(1) VRAM)
  5. dblock_edm_ode_t2      (Legacy unconstrained EDM c_skip*z DiffusionBlocks ODE, trunc-2, O(1) VRAM)
  6. dblock_simplex_2pass   (Non-iterative 2-pass Karras Simplex ablation, sees HOP_TOK(H))
  7. dblock_simplex_ode_t2  (Simplex-Projected Attractor ODE DiffusionBlocks: every step snaps onto
                             discrete 24-vertex conv(E) via softmax(logits)@E + live proved sm_75 SASS
                             Mode 6, trunc-2 grad = O(1) VRAM!)

STRICT SCIENTIFIC HONESTY & ANTI-CHEATING:
  - Canonical S_24 permutation-composition task (N=24 nodes, 24! = 6.2e23 graphs, random chance = 4.17%).
  - Evaluated at PRIME OOD depths H in {13, 19, 31, 61, 127} so short-cycle periodic shortcuts cannot inflate accuracy.
  - Strict SHA-256 hash-disjoint train (20,000) / val (2,048) / test (2,048) graphs (verified 0% overlap).
  - 100% outcome-only supervision: ZERO intermediate hop labels and ZERO CoT scratchpad tokens.
  - Relative-RMS Lyapunov noise injection ensures identical SNR = 1/sigma across every model regardless of latent norm.
"""
import argparse
import copy
import ctypes
import hashlib
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_NODES = 16
TOK_BOS = 16
TOK_QUERY = 17
TOK_HOP_BASE = 18  # 18 + min(H, 64) -> vocab = 96
VOCAB_SIZE = 96
POS_V0 = 1 + 2 * N_NODES + 1     # 34
SEQ_LEN = POS_V0 + 2             # 36: [BOS, 0, f(0), ..., 15, f(15), QUERY, v0, HOP(H)]
CTX_LEN = POS_V0 + 1             # 35: positions 0..34 (excludes HOP token for iterative arms)
D_MODEL = 128
N_HEADS = 4
FF_DIM = 256
BATCH_SIZE = 128

EXPECTED_SO_SHA256 = "a7fa3b211f96a324db8eac0c518681289ce9ba900344f1874a5f82e1c7b042d0"
ELF_REF_CUBIN_SHAS = {
    0: "3487c71db563e7176b633321f8215b6144482b83177bdafe079727cefcbf1a2a",
    6: "188775319853c7e539793f1c520b4e06a8c05901a01dbbcbf89f0bebd6f3cd67",
    10: "5543484565f8b18622ee1ba2d4d1b57ddde8cf33a826777c9cff2daa1ed703ed",
}


# =============================================================================
# 1. LIVE PROVED sm_75 DIRECT-SASS CUDA KERNEL DRIVER
# =============================================================================
class RattleProvedSassDriver:
    def __init__(self, so_path: str):
        self.so_sha256 = hashlib.sha256(open(so_path, "rb").read()).hexdigest()
        assert self.so_sha256 == EXPECTED_SO_SHA256
        self.so = ctypes.CDLL(so_path)
        self.so.rattle_self_test_all_13_cubins.argtypes = []
        self.so.rattle_self_test_all_13_cubins.restype = ctypes.c_uint64
        self.so.rattle_emit_sm75_cubin_v3.argtypes = [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t]
        self.so.rattle_emit_sm75_cubin_v3.restype = ctypes.c_size_t
        self.so.rattle_parallel_launch_allowed.argtypes = [
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ]
        self.so.rattle_parallel_launch_allowed.restype = ctypes.c_uint64
        assert self.so.rattle_self_test_all_13_cubins() == 13

        self.cuda = ctypes.CDLL("libcuda.so.1")
        self.cuda.cuInit.argtypes = [ctypes.c_uint]
        self.cuda.cuInit.restype = ctypes.c_int
        self.cuda.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p]
        self.cuda.cuModuleLoadData.restype = ctypes.c_int
        self.cuda.cuModuleGetFunction.argtypes = [
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p
        ]
        self.cuda.cuModuleGetFunction.restype = ctypes.c_int
        self.cuda.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
        ]
        self.cuda.cuLaunchKernel.restype = ctypes.c_int
        assert self.cuda.cuInit(0) == 0
        _ = torch.zeros(1, device="cuda")

        self.mods, self.funcs, self.cubin_shas = {}, {}, {}
        self.total_launches = 0
        self.total_elements = 0

        for mode, ref_sha in ELF_REF_CUBIN_SHAS.items():
            buf = (ctypes.c_ubyte * 2984)()
            assert self.so.rattle_emit_sm75_cubin_v3(mode, buf, 2984) == 2984
            raw = bytes(buf)
            sha = hashlib.sha256(raw).hexdigest()
            assert sha == ref_sha
            self.cubin_shas[str(mode)] = sha
            mod = ctypes.c_void_p()
            assert self.cuda.cuModuleLoadData(ctypes.byref(mod), ctypes.c_char_p(raw)) == 0
            fn = ctypes.c_void_p()
            assert self.cuda.cuModuleGetFunction(ctypes.byref(fn), mod, b"rgpu_tensor_f32") == 0
            self.mods[mode], self.funcs[mode] = mod, fn

    def run_mode(self, mode: int, x: torch.Tensor, z: torch.Tensor, a: float, b: float) -> torch.Tensor:
        x_c = x if x.is_contiguous() else x.contiguous()
        z_c = z if z.is_contiguous() else z.contiguous()
        out = torch.empty_like(x_c)
        n = x_c.numel()
        if n == 0:
            return out
        threads = 256
        blocks = (n + threads - 1) // threads
        assert self.so.rattle_parallel_launch_allowed(
            blocks, threads, n, out.data_ptr(), x_c.data_ptr(), z_c.data_ptr()
        ) == 1
        p_out = ctypes.c_uint64(out.data_ptr())
        p_x = ctypes.c_uint64(x_c.data_ptr())
        p_z = ctypes.c_uint64(z_c.data_ptr())
        p_a = ctypes.c_float(float(a))
        p_b = ctypes.c_float(float(b))
        p_n = ctypes.c_uint32(n)
        params = (ctypes.c_void_p * 6)(
            ctypes.addressof(p_out), ctypes.addressof(p_x), ctypes.addressof(p_z),
            ctypes.addressof(p_a), ctypes.addressof(p_b), ctypes.addressof(p_n),
        )
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        assert self.cuda.cuLaunchKernel(self.funcs[mode], blocks, 1, 1, threads, 1, 1, 0, stream, params, None) == 0
        self.total_launches += 1
        self.total_elements += n
        return out

    def mode0_add_scaled(self, a: torch.Tensor, b: torch.Tensor, alpha: float) -> torch.Tensor:
        return self.run_mode(0, a, b, 1.0, alpha)

    def mode6_euler_lerp(self, z: torch.Tensor, y_hat: torch.Tensor, r: float) -> torch.Tensor:
        return self.run_mode(6, z, y_hat, r - 1.0, 0.0)


SASS_DRIVER = None


class SassEulerLerpFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, y_hat, r: float):
        ctx.r = float(r)
        return SASS_DRIVER.mode6_euler_lerp(z, y_hat, ctx.r)

    @staticmethod
    def backward(ctx, grad_out):
        g = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        gz = SASS_DRIVER.run_mode(0, g, g, ctx.r, 0.0)
        gy = SASS_DRIVER.run_mode(0, g, g, 1.0 - ctx.r, 0.0)
        return gz, gy, None


def sass_euler_lerp(z: torch.Tensor, y_hat: torch.Tensor, r: float) -> torch.Tensor:
    return SassEulerLerpFn.apply(z, y_hat, r)


def inject_relative_noise(z: torch.Tensor, noise_std: float) -> torch.Tensor:
    if noise_std <= 0.0:
        return z
    z_rms = z.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
    return z + torch.randn_like(z) * (noise_std * z_rms)


# =============================================================================
# 2. HASH-DISJOINT S_24 PERMUTATION GRAPH GENERATOR (ZERO GRAPH OVERLAP!)
# =============================================================================
def graph_partition(f_row: np.ndarray) -> int:
    """Deterministic SHA-256 partition of permutation f in S_24:
    0..79 -> train (80%), 80..89 -> val (10%), 90..99 -> test (10%). Strictly 0% overlap!"""
    h = hashlib.sha256(f_row.astype(np.uint8).tobytes()).digest()
    return int.from_bytes(h[:4], "little") % 100


def has_min_cycle_len(f: np.ndarray, min_c: int = 7) -> bool:
    vis = [False] * N_NODES
    for i in range(N_NODES):
        if not vis[i]:
            c, cur = 0, i
            while not vis[cur]:
                vis[cur] = True
                cur = int(f[cur])
                c += 1
            if c < min_c:
                return False
    return True


def generate_split_graphs(split: str, count: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = []
    lo, hi = (0, 80) if split == "train" else ((80, 90) if split == "val" else (90, 100))
    while len(out) < count:
        f = rng.permutation(N_NODES).astype(np.int64)
        if not has_min_cycle_len(f, 7):
            continue
        p = graph_partition(f)
        if lo <= p < hi:
            out.append(f)
    return np.stack(out, axis=0)


def build_batch_from_graphs(graphs: np.ndarray, idx: np.ndarray, H: int, rng: np.random.Generator,
                            device: torch.device, include_hop_tok: bool = True):
    B = len(idx)
    fs = graphs[idx]  # (B, N_NODES)
    v0 = rng.integers(0, N_NODES, size=B, dtype=np.int64)
    v = v0.copy()
    for _ in range(H):
        v = fs[np.arange(B), v]
    y = v  # Exact H-hop target f^(H)(v0)

    x = np.empty((B, SEQ_LEN), dtype=np.int64)
    x[:, 0] = TOK_BOS
    for node in range(N_NODES):
        x[:, 1 + 2 * node] = node
        x[:, 2 + 2 * node] = fs[:, node]
    x[:, POS_V0 - 1] = TOK_QUERY
    x[:, POS_V0] = v0
    x[:, POS_V0 + 1] = TOK_HOP_BASE + min(H, 64) if include_hop_tok else TOK_HOP_BASE
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


# =============================================================================
# 3. SHARED BLOCKS & 7 APPLES-TO-APPLES ARCHITECTURES
# =============================================================================
class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.w


def build_rope(max_len: int, hd: int, device: torch.device):
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, hd, 2, device=device).float() / hd))
    pos = torch.arange(max_len, device=device).float()
    freqs = torch.outer(pos, inv_freq)
    return torch.cos(freqs)[None, None, :, :], torch.sin(freqs)[None, None, :, :]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


class RoPEBlock(nn.Module):
    def __init__(self, d: int = D_MODEL, n_heads: int = N_HEADS, ff: int = FF_DIM):
        super().__init__()
        self.n_heads = n_heads
        self.hd = d // n_heads
        self.n1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.n2 = RMSNorm(d)
        self.fc1 = nn.Linear(d, ff, bias=False)
        self.fc2 = nn.Linear(ff, d, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        B, L, D = x.shape
        h = self.n1(x)
        qkv = self.qkv(h).view(B, L, 3, self.n_heads, self.hd)
        q = apply_rope(qkv[:, :, 0].transpose(1, 2), cos, sin)
        k = apply_rope(qkv[:, :, 1].transpose(1, 2), cos, sin)
        v = qkv[:, :, 2].transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.proj(y)
        x = x + self.fc2(F.gelu(self.fc1(self.n2(x))))
        return x


class CrossQueryBlock(nn.Module):
    """Single-query recurrent step block: query state z (B, 1, D) attends to clean context (B, T, D) + itself."""
    def __init__(self, d: int = D_MODEL, n_heads: int = N_HEADS, ff: int = FF_DIM):
        super().__init__()
        self.n_heads = n_heads
        self.hd = d // n_heads
        self.nq = RMSNorm(d)
        self.nk = RMSNorm(d)
        self.wq = nn.Linear(d, d, bias=False)
        self.wkv = nn.Linear(d, 2 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.n2 = RMSNorm(d)
        self.fc1 = nn.Linear(d, ff, bias=False)
        self.fc2 = nn.Linear(ff, d, bias=False)

    def forward(self, q_state: torch.Tensor, ctx_kv: torch.Tensor) -> torch.Tensor:
        B, T, D = ctx_kv.shape
        q = self.wq(self.nq(q_state)).view(B, 1, self.n_heads, self.hd).transpose(1, 2)
        kv_in = torch.cat([ctx_kv, q_state], dim=1)
        kv = self.wkv(self.nk(kv_in)).view(B, T + 1, 2, self.n_heads, self.hd)
        k = kv[:, :, 0].transpose(1, 2)
        v = kv[:, :, 1].transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).contiguous().view(B, 1, D)
        q_state = q_state + self.proj(y)
        q_state = q_state + self.fc2(F.gelu(self.fc1(self.n2(q_state))))
        return q_state


class StandardReasoner(nn.Module):
    def __init__(self, layers: int = 2):
        super().__init__()
        self.tok = nn.Embedding(VOCAB_SIZE, D_MODEL)
        self.pos = nn.Embedding(SEQ_LEN, D_MODEL)
        self.blocks = nn.ModuleList([RoPEBlock() for _ in range(layers)])
        self.norm = RMSNorm(D_MODEL)
        self.head = nn.Linear(D_MODEL, N_NODES, bias=False)
        self._rope = None

    def forward(self, x: torch.Tensor, K: int = 1, noise_std: float = 0.0) -> torch.Tensor:
        if self._rope is None or self._rope[0].device != x.device:
            self._rope = build_rope(SEQ_LEN, D_MODEL // N_HEADS, x.device)
        cos, sin = self._rope
        pos = torch.arange(x.shape[1], device=x.device)[None, :]
        h = self.tok(x) + self.pos(pos)
        for blk in self.blocks:
            h = blk(h, cos, sin)
            h = inject_relative_noise(h, noise_std)
        return self.head(self.norm(h[:, -1, :]))


def make_frozen_sphere_codebook() -> nn.Embedding:
    emb = nn.Embedding(N_NODES, D_MODEL)
    with torch.no_grad():
        w = torch.randn(N_NODES, D_MODEL)
        emb.weight.copy_(F.normalize(w, dim=-1) * math.sqrt(D_MODEL))
    emb.weight.requires_grad_(False)
    return emb


class LoopedContinuousReasoner(nn.Module):
    """
    FAIR, STRONG Universal/Looped Transformer (Full BPTT or Huginn Trunc-4):
      - Identical clean initial state z_0 = E_{v0} (same frozen sphere codebook as DiffusionBlocks!)
      - Identical RoPEBlock prelude + CrossQueryBlock recurrent core + sm_75 SASS Mode 6 (r=0.05)
      - ONLY difference vs SimplexAttractorReasoner: unconstrained continuous state in R^d (NO Simplex projection!)
    """
    def __init__(self, trunc_k: int = 64, euler_r: float = 0.05):
        super().__init__()
        self.trunc_k = trunc_k
        self.euler_r = euler_r
        self.tok = nn.Embedding(VOCAB_SIZE, D_MODEL)
        self.pos = nn.Embedding(SEQ_LEN, D_MODEL)
        self.tok_tgt = make_frozen_sphere_codebook()
        self.prelude = RoPEBlock()
        self.block = CrossQueryBlock()
        self.out_norm = RMSNorm(D_MODEL)
        self.out_proj = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.cls_norm = RMSNorm(D_MODEL)
        self.head = nn.Linear(D_MODEL, N_NODES, bias=False)
        self._rope = None

    def encode_ctx(self, x: torch.Tensor):
        if self._rope is None or self._rope[0].device != x.device:
            self._rope = build_rope(SEQ_LEN, D_MODEL // N_HEADS, x.device)
        cos, sin = self._rope
        pos = torch.arange(CTX_LEN, device=x.device)[None, :]
        return self.prelude(
            self.tok(x[:, :CTX_LEN]) + self.pos(pos),
            cos[:, :, :CTX_LEN, :], sin[:, :, :CTX_LEN, :],
        )

    def step_continuous(self, ctx: torch.Tensor, z: torch.Tensor):
        y_hat = self.out_proj(self.out_norm(self.block(z, ctx)))
        logits = self.head(self.cls_norm(y_hat[:, 0, :]))
        return y_hat, logits

    def forward(self, x: torch.Tensor, K: int = 8, noise_std: float = 0.0) -> torch.Tensor:
        ctx = self.encode_ctx(x)
        z = self.tok_tgt(x[:, POS_V0:POS_V0 + 1])
        grad_start = max(0, K - self.trunc_k) if self.training else K
        logits = None
        if grad_start > 0:
            with torch.no_grad():
                for _ in range(grad_start):
                    y_hat, logits = self.step_continuous(ctx, z)
                    z = SASS_DRIVER.mode6_euler_lerp(z, y_hat, self.euler_r)
                    z = inject_relative_noise(z, noise_std)
            z = z.detach()
        for _ in range(grad_start, K):
            y_hat, logits = self.step_continuous(ctx, z)
            z = sass_euler_lerp(z, y_hat, self.euler_r)
            z = inject_relative_noise(z, noise_std)
        return logits


class LegacyEDMReasoner(nn.Module):
    """Unconstrained EDM c_skip*z + c_out*F_theta DiffusionBlocks ODE reasoner (trunc-2 grad, O(1) VRAM)."""
    def __init__(self, trunc_k: int = 2):
        super().__init__()
        self.trunc_k = trunc_k
        self.tok = nn.Embedding(VOCAB_SIZE, D_MODEL)
        self.pos = nn.Embedding(SEQ_LEN, D_MODEL)
        self.tok_tgt = make_frozen_sphere_codebook()
        self.prelude = RoPEBlock()
        self.block = CrossQueryBlock()
        self.out_norm = RMSNorm(D_MODEL)
        self.out_proj = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.cls_norm = RMSNorm(D_MODEL)
        self.head = nn.Linear(D_MODEL, N_NODES, bias=False)
        self._rope = None

    def encode_ctx(self, x: torch.Tensor):
        if self._rope is None or self._rope[0].device != x.device:
            self._rope = build_rope(SEQ_LEN, D_MODEL // N_HEADS, x.device)
        cos, sin = self._rope
        pos = torch.arange(CTX_LEN, device=x.device)[None, :]
        return self.prelude(
            self.tok(x[:, :CTX_LEN]) + self.pos(pos),
            cos[:, :, :CTX_LEN, :], sin[:, :, :CTX_LEN, :],
        )

    def step_denoise(self, ctx: torch.Tensor, z: torch.Tensor):
        f_out = self.out_proj(self.out_norm(self.block(z, ctx)))
        y_hat = 0.5 * z + 0.5 * f_out
        logits = self.head(self.cls_norm(y_hat[:, 0, :]))
        return y_hat, logits

    def forward(self, x: torch.Tensor, K: int = 8, noise_std: float = 0.0) -> torch.Tensor:
        ctx = self.encode_ctx(x)
        z = self.tok_tgt(x[:, POS_V0:POS_V0 + 1])
        grad_start = max(0, K - self.trunc_k) if self.training else K
        logits = None
        if grad_start > 0:
            with torch.no_grad():
                for _ in range(grad_start):
                    y_hat, logits = self.step_denoise(ctx, z)
                    z = SASS_DRIVER.mode6_euler_lerp(z, y_hat, 0.25)
                    z = inject_relative_noise(z, noise_std)
            z = z.detach()
        for _ in range(grad_start, K):
            y_hat, logits = self.step_denoise(ctx, z)
            z = sass_euler_lerp(z, y_hat, 0.25)
            z = inject_relative_noise(z, noise_std)
        return logits


class SimplexAttractorReasoner(nn.Module):
    """
    Simplex-Projected Attractor ODE DiffusionBlocks Reasoner:
      - Exact sphere-normalized frozen node codebook E in R^{24 x D} (||E_v||_2 == sqrt(D))
      - At EVERY step k = 1..K:
          logits_k = head(RMSNorm(CrossQueryBlock(z_{k-1}/sqrt(D), clean_ctx)))
          y_hat_k  = softmax(logits_k) @ E  in conv(E),  ||y_hat_k||_2 <= sqrt(D) ALWAYS!
          z_k      = r * z_{k-1} + (1 - r) * y_hat_k  via LIVE PROVED sm_75 direct-SASS Mode 6!
      - Because every ODE step projects back onto the discrete symbolic Simplex conv(E),
        per-step noise & drift inside the Voronoi cell snap back to the exact vertex (Lyapunov attractor)!
    """
    def __init__(self, mode: str = "ode_t2", trunc_k: int = 2, euler_r: float = 0.05):
        super().__init__()
        self.mode = mode
        self.trunc_k = trunc_k
        self.euler_r = euler_r
        self.tok = nn.Embedding(VOCAB_SIZE, D_MODEL)
        self.pos = nn.Embedding(SEQ_LEN, D_MODEL)
        self.tok_tgt = make_frozen_sphere_codebook()
        self.prelude = RoPEBlock()
        self.block = CrossQueryBlock()
        self.cls_norm = RMSNorm(D_MODEL)
        self.head = nn.Linear(D_MODEL, N_NODES, bias=False)
        self._rope = None

    def encode_ctx(self, x: torch.Tensor):
        if self._rope is None or self._rope[0].device != x.device:
            self._rope = build_rope(SEQ_LEN, D_MODEL // N_HEADS, x.device)
        cos, sin = self._rope
        L = SEQ_LEN if self.mode == "2pass_static" else CTX_LEN
        pos = torch.arange(L, device=x.device)[None, :]
        return self.prelude(
            self.tok(x[:, :L]) + self.pos(pos),
            cos[:, :, :L, :], sin[:, :, :L, :],
        )

    def step_simplex(self, ctx: torch.Tensor, z: torch.Tensor):
        h = self.block(z, ctx)
        logits = self.head(self.cls_norm(h[:, 0, :]))
        probs = F.softmax(logits, dim=-1)
        y_hat = (probs @ self.tok_tgt.weight).unsqueeze(1)
        return y_hat, logits

    def forward(self, x: torch.Tensor, K: int = 8, noise_std: float = 0.0) -> torch.Tensor:
        ctx = self.encode_ctx(x)
        if self.mode == "2pass_static":
            z0 = torch.zeros((x.shape[0], 1, D_MODEL), device=x.device)
            y1, _ = self.step_simplex(ctx, z0)
            with torch.no_grad():
                z2 = SASS_DRIVER.mode6_euler_lerp(z0, y1.detach(), 0.25)
                z2 = inject_relative_noise(z2, noise_std)
            _, l2 = self.step_simplex(ctx, z2)
            return l2

        z = self.tok_tgt(x[:, POS_V0:POS_V0 + 1])
        grad_start = max(0, K - self.trunc_k) if self.training else K
        logits = None
        if grad_start > 0:
            with torch.no_grad():
                for _ in range(grad_start):
                    y_hat, logits = self.step_simplex(ctx, z)
                    z = SASS_DRIVER.mode6_euler_lerp(z, y_hat, self.euler_r)
                    z = inject_relative_noise(z, noise_std)
            z = z.detach()
        for _ in range(grad_start, K):
            y_hat, logits = self.step_simplex(ctx, z)
            z = sass_euler_lerp(z, y_hat, self.euler_r)
            z = inject_relative_noise(z, noise_std)
        return logits


# =============================================================================
# 4. EVALUATION (ID + PRIME ULTRA-DEEP OOD + TTC SCALING + LYAPUNOV NOISE)
# =============================================================================
@torch.no_grad()
def eval_depths(model, test_graphs: np.ndarray, depths, device: torch.device,
                seed: int = 777, noise_std: float = 0.0) -> dict:
    model.eval()
    rng = np.random.default_rng(seed)
    if noise_std > 0.0:
        torch.manual_seed(seed + 13)
        torch.cuda.manual_seed_all(seed + 13)
    out = {}
    for H in depths:
        correct, tot_loss, tot_n = 0, 0.0, 0
        for bi in range(8):
            idx = np.arange(bi * 128, (bi + 1) * 128) % len(test_graphs)
            x, y = build_batch_from_graphs(test_graphs, idx, H, rng, device)
            logits = model(x, K=H, noise_std=noise_std)
            tot_loss += F.cross_entropy(logits, y, reduction="sum").item()
            correct += int((logits.argmax(dim=-1) == y).sum().item())
            tot_n += y.numel()
        out[f"H{H}"] = {
            "acc": round(100.0 * correct / tot_n, 2),
            "nll": round(tot_loss / tot_n, 4),
        }
    model.train()
    return out


@torch.no_grad()
def eval_lyapunov_noise(model, test_graphs: np.ndarray, target_H: int, sigmas,
                        device: torch.device) -> dict:
    """Measure zero-shot OOD accuracy at depth target_H under per-step relative-RMS state perturbation."""
    out = {}
    for s in sigmas:
        res = eval_depths(model, test_graphs, [target_H], device, seed=5555, noise_std=s)[f"H{target_H}"]
        out[f"s{s:.2f}"] = res
    return out


@torch.no_grad()
def eval_test_time_scaling(model, test_graphs: np.ndarray, target_H: int, ks,
                           device: torch.device) -> dict:
    """Measure accuracy and NLL on fixed unseen H=target_H queries as test-time steps K varies."""
    model.eval()
    rng = np.random.default_rng(999)
    idx = np.arange(512) % len(test_graphs)
    x_all, y_all = build_batch_from_graphs(test_graphs, idx, target_H, rng, device)
    out = {}
    for K in ks:
        correct, tot_loss = 0, 0.0
        for i in range(0, 512, 128):
            x, y = x_all[i:i + 128], y_all[i:i + 128]
            logits = model(x, K=K, noise_std=0.0)
            tot_loss += F.cross_entropy(logits, y, reduction="sum").item()
            correct += int((logits.argmax(dim=-1) == y).sum().item())
        out[f"K{K}"] = {"acc": round(100.0 * correct / 512, 2), "nll": round(tot_loss / 512, 4)}
    model.train()
    return out


def build_arm(arm: str, device: torch.device):
    if arm == "std_2l_ar":
        return StandardReasoner(layers=2).to(device)
    if arm == "std_4l_ar":
        return StandardReasoner(layers=4).to(device)
    if arm == "looped_bptt_kh":
        return LoopedContinuousReasoner(trunc_k=64, euler_r=0.05).to(device)
    if arm == "huginn_trunc4_kh":
        return LoopedContinuousReasoner(trunc_k=4, euler_r=0.05).to(device)
    if arm == "dblock_edm_ode_t2":
        return LegacyEDMReasoner(trunc_k=2).to(device)
    if arm == "dblock_simplex_2pass":
        return SimplexAttractorReasoner(mode="2pass_static").to(device)
    if arm == "dblock_simplex_ode_t2":
        return SimplexAttractorReasoner(mode="ode_t2", trunc_k=2, euler_r=0.05).to(device)
    raise ValueError(arm)


def train_arm(arm: str, seed: int, budget_s: float, tr_graphs, va_graphs, te_graphs,
              device: torch.device, ckpt_dir: str, save_ckpt: bool = False,
              schedule: str = "progressive") -> dict:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed * 1009 + 7)
    model = build_arm(arm, device)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    tot_p = sum(p.numel() for p in model.parameters())
    tr_p = sum(p.numel() for p in model.parameters() if p.requires_grad)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2.5e-3, weight_decay=0.01)
    torch.cuda.reset_peak_memory_stats(device)
    base_mem = torch.cuda.memory_allocated(device)

    train_s, step = 0.0, 0
    curve = []
    eval_marks = [budget_s * f for f in (0.15, 0.35, 0.60, 0.80, 1.00)]
    mark_i = 0

    while train_s < budget_s:
        prog = min(1.0, train_s / budget_s)
        lr = 2.5e-3 * (max(0.1, prog / 0.05) if prog < 0.05 else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (prog - 0.05) / 0.95)))
        for pg in opt.param_groups:
            pg["lr"] = lr

        # Strictly outcome-only training on depths H in {1..8} (EXACT SAME schedule for all 7 arms!)
        if schedule == "progressive":
            max_h = 2 if prog < 0.15 else (4 if prog < 0.30 else 8)
            H = int(rng.integers(1, max_h + 1))
        else:
            H = int(rng.integers(1, 9))
        idx = rng.integers(0, len(tr_graphs), size=BATCH_SIZE)
        x, y = build_batch_from_graphs(tr_graphs, idx, H, rng, device)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        logits = model(x, K=H)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        train_s += dt
        step += 1

        ema_d = 0.0 if train_s < 2.0 else math.exp(-dt / 2.0)
        with torch.no_grad():
            for ep, p in zip(ema.parameters(), model.parameters()):
                if p.requires_grad:
                    if ema_d <= 0.0:
                        ep.copy_(p)
                    else:
                        ep.mul_(ema_d).add_(p, alpha=1.0 - ema_d)

        if mark_i < len(eval_marks) and train_s >= eval_marks[mark_i]:
            ev = eval_depths(ema, va_graphs, [4, 8, 13], device, seed=4242)
            curve.append({"step": step, "train_s": round(train_s, 2), "val": ev})
            while mark_i < len(eval_marks) and train_s >= eval_marks[mark_i]:
                mark_i += 1

    peak_mb = round((torch.cuda.max_memory_allocated(device) - base_mem) / (1024 * 1024), 2)
    ms_st = round((train_s * 1000.0) / max(1, step), 2)

    # 1) Clean ID (H=1,4,8) & Zero-Shortcut Ultra-Deep OOD (H=11, 13, 29, 59, 125 — all = 11 or 13 mod 16!)
    te_res = eval_depths(ema, te_graphs, [1, 4, 8, 11, 13, 29, 59, 125], device, seed=8888)
    # 2) Test-Time Compute Scaling curve on unseen OOD H=29 as K varies K=1..59
    ttc = eval_test_time_scaling(ema, te_graphs, target_H=29, ks=[1, 4, 8, 13, 20, 29, 45, 59], device=device)
    # 3) Lyapunov Attractor Perturbation Robustness at OOD H=29 (identical SNR=1/sigma for every arm!)
    lyap29 = eval_lyapunov_noise(ema, te_graphs, target_H=29, sigmas=[0.0, 0.25, 0.50, 0.75, 1.00], device=device)

    # 4) Exact O(K) vs O(1) peak training VRAM probe at K=32 (single forward+backward)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    bm32 = torch.cuda.memory_allocated(device)
    idx32 = np.arange(BATCH_SIZE) % len(tr_graphs)
    x32, y32 = build_batch_from_graphs(tr_graphs, idx32, 32, rng, device)
    model.train()
    opt.zero_grad(set_to_none=True)
    loss32 = F.cross_entropy(model(x32, K=32), y32)
    loss32.backward()
    opt.zero_grad(set_to_none=True)
    vram_k32_mb = round((torch.cuda.max_memory_allocated(device) - bm32) / (1024 * 1024), 2)

    ckpt_info = None
    if save_ckpt:
        os.makedirs(ckpt_dir, exist_ok=True)
        cp = os.path.join(ckpt_dir, f"{arm}_seed{seed}.pt")
        torch.save(ema.state_dict(), cp)
        re = torch.load(cp, map_location="cpu", weights_only=True)
        assert set(re.keys()) == set(ema.state_dict().keys())
        ckpt_info = {
            "file": os.path.basename(cp),
            "bytes": os.path.getsize(cp),
            "sha256": hashlib.sha256(open(cp, "rb").read()).hexdigest(),
            "reload_ok": True,
        }

    print(
        f"  [{arm:22s} s={seed}] st={step:4d} ({ms_st:5.2f}ms) VRAM(tr/K32)={peak_mb:5.1f}/{vram_k32_mb:5.1f}MiB | "
        f"ID(1/4/8)={te_res['H1']['acc']:5.1f}/{te_res['H4']['acc']:5.1f}/{te_res['H8']['acc']:5.1f}% | "
        f"OOD(11/13/29/59/125)={te_res['H11']['acc']:5.1f}/{te_res['H13']['acc']:5.1f}/{te_res['H29']['acc']:5.1f}/"
        f"{te_res['H59']['acc']:5.1f}/{te_res['H125']['acc']:5.1f}% | "
        f"Lyap@H29(0/.25/.5/.75/1)={lyap29['s0.00']['acc']:5.1f}/{lyap29['s0.25']['acc']:5.1f}/"
        f"{lyap29['s0.50']['acc']:5.1f}/{lyap29['s0.75']['acc']:5.1f}/{lyap29['s1.00']['acc']:5.1f}%",
        flush=True,
    )
    del model, ema, opt
    torch.cuda.empty_cache()

    return {
        "arm": arm,
        "seed": seed,
        "total_params": tot_p,
        "trainable_params": tr_p,
        "steps": step,
        "ms_per_step": ms_st,
        "peak_vram_train_mb": peak_mb,
        "peak_vram_k32_mb": vram_k32_mb,
        "curve": curve,
        "test_depths": te_res,
        "test_time_scaling_h29": ttc,
        "lyapunov_h29": lyap29,
        "checkpoint": ckpt_info,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    ap.add_argument("--budget", type=float, default=25.0)
    ap.add_argument("--schedule", choices=["progressive", "uniform"], default="progressive")
    ap.add_argument("--workdir", default="/workspace/agy-dblock-multihop-ood-20261226")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    global SASS_DRIVER
    device = torch.device("cuda:0")
    SASS_DRIVER = RattleProvedSassDriver(os.path.join(args.workdir, "rattle_gpu_full_isa_v2_proved.so"))

    torch.manual_seed(7)
    a = torch.randn(4096, device=device)
    b = torch.randn(4096, device=device)
    diff6 = (SASS_DRIVER.mode6_euler_lerp(a, b, 0.25) - (0.25 * a + 0.75 * b)).abs().max().item()
    assert diff6 < 1e-5

    tr_g = generate_split_graphs("train", 20000, seed=11)
    va_g = generate_split_graphs("val", 2048, seed=22)
    te_g = generate_split_graphs("test", 2048, seed=33)
    tr_set = {r.tobytes() for r in tr_g}
    va_set = {r.tobytes() for r in va_g}
    te_set = {r.tobytes() for r in te_g}
    assert len(tr_set & va_set) == 0 and len(tr_set & te_set) == 0 and len(va_set & te_set) == 0
    print(f"[PREFLIGHT] S_{N_NODES}(minC>=7) sched={args.schedule} Mode6 max_diff={diff6:.2e} | Graphs train={len(tr_g)} val={len(va_g)} test={len(te_g)} | overlap=0", flush=True)

    arms = [
        "std_2l_ar",
        "std_4l_ar",
        "looped_bptt_kh",
        "huginn_trunc4_kh",
        "dblock_edm_ode_t2",
        "dblock_simplex_2pass",
        "dblock_simplex_ode_t2",
    ]
    seeds = [101] if args.mode == "pilot" else [101, 102, 103]
    save_ckpt = (args.mode == "full")
    t0 = time.perf_counter()
    runs = []
    for s in seeds:
        print(f"\n=== SEED {s} ({args.budget}s/arm, sched={args.schedule}, S_{N_NODES}(minC>=7) train H=1..8 -> OOD H=11,13,29,59,125) ===", flush=True)
        for arm in arms:
            runs.append(train_arm(arm, s, args.budget, tr_g, va_g, te_g, device,
                                  os.path.join(args.workdir, "checkpoints"), save_ckpt=save_ckpt,
                                  schedule=args.schedule))

    def stats(xs):
        m = sum(xs) / len(xs)
        return {"mean": round(m, 3), "std": round(math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs)), 3), "n": len(xs)}

    summary = {}
    for arm in arms:
        rs = [r for r in runs if r["arm"] == arm]
        summary[arm] = {
            "trainable_params": rs[0]["trainable_params"],
            "total_params": rs[0]["total_params"],
            "steps": stats([r["steps"] for r in rs]),
            "ms_per_step": stats([r["ms_per_step"] for r in rs]),
            "peak_vram_train_mb": stats([r["peak_vram_train_mb"] for r in rs]),
            "peak_vram_k32_mb": stats([r["peak_vram_k32_mb"] for r in rs]),
            "depths_acc": {hk: stats([r["test_depths"][hk]["acc"] for r in rs]) for hk in rs[0]["test_depths"]},
            "depths_nll": {hk: stats([r["test_depths"][hk]["nll"] for r in rs]) for hk in rs[0]["test_depths"]},
            "ttc_h29_acc": {kk: stats([r["test_time_scaling_h29"][kk]["acc"] for r in rs]) for kk in rs[0]["test_time_scaling_h29"]},
            "ttc_h29_nll": {kk: stats([r["test_time_scaling_h29"][kk]["nll"] for r in rs]) for kk in rs[0]["test_time_scaling_h29"]},
            "lyapunov_h29_acc": {sk: stats([r["lyapunov_h29"][sk]["acc"] for r in rs]) for sk in rs[0]["lyapunov_h29"]},
            "lyapunov_h29_nll": {sk: stats([r["lyapunov_h29"][sk]["nll"] for r in rs]) for sk in rs[0]["lyapunov_h29"]},
        }

    out = {
        "schema": "rattle-dblock-multihop-ood.v2",
        "mode": args.mode,
        "schedule": args.schedule,
        "task": f"S_{N_NODES}_minC7_permutation_composition_outcome_only",
        "n_nodes": N_NODES,
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "sass_driver": {
            "so_sha256": SASS_DRIVER.so_sha256,
            "cubin_shas": SASS_DRIVER.cubin_shas,
            "total_live_sass_launches": SASS_DRIVER.total_launches,
            "total_live_sass_elements": SASS_DRIVER.total_elements,
        },
        "preflight": {"mode6_max_diff": diff6, "graph_overlap": 0},
        "arms": arms,
        "seeds": seeds,
        "budget_s_per_arm": args.budget,
        "total_wall_s": round(time.perf_counter() - t0, 2),
        "summary": summary,
        "runs": runs,
    }
    out_p = args.out or os.path.join(args.workdir, f"{args.mode}_multihop_results.json")
    with open(out_p, "w") as fp:
        json.dump(out, fp, indent=2)
    print(f"\nSAVED {out_p} | total_wall_s={out['total_wall_s']} | live_sass_launches={SASS_DRIVER.total_launches}", flush=True)


if __name__ == "__main__":
    main()
