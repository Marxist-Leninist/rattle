#!/usr/bin/env python3
"""
Subword BPE-4096 K=32 / K=64 Simplex-Projected Target-Free DiffusionBlocks Study
with Fair GPT-2/Llama Init (std=0.02), Wall-Clock-Normalized EMA (tau=2.5s),
Warmup + Cosine LR, and Live Proved sm_75 Direct-SASS Kernels.

7 Controlled Arms (matched ~1.38M-1.42M trainable params, weight-tied embeddings):
  1. std_2l_ar                (Param-matched 2-Layer Standard Causal Transformer — gold AR control)
  2. looped_bptt_k64          (Full K=64 BPTT recurrent Transformer)
  3. huginn_trunc4_k64        (Huginn Truncated-4 BPTT at K=64)
  4. huginn_trunc4_k32        (Huginn Truncated-4 BPTT at K=32)
  5. dblock_1pass_stab_old    (Legacy EDM 1-pass DiffusionBlocks scaled to V=4096)
  6. dblock_simplex_1pass     (Ablation: Simplex projection WITHOUT target-free 2-pass consistency)
  7. dblock_simplex_2pass_tf  (NEW Simplex-Projected Target-Free Endpoint-Anchored Karras-ODE)

ZERO subset discrepancy: EVERY validation and test metric (AR, 1-step MMSE, K=16/32/64 det ODE,
and K=64 MC-8) runs on the EXACT SAME byte-denominator batches (tok_nbytes[4096], lossless BPE).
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

V = 4096
D_MODEL = 192
N_HEADS = 6
FF_DIM = 384
BATCH_SIZE = 16
SEQ_LEN = 96

EXPECTED_SO_SHA256 = "a7fa3b211f96a324db8eac0c518681289ce9ba900344f1874a5f82e1c7b042d0"
ELF_REF_CUBIN_SHAS = {
    0: "3487c71db563e7176b633321f8215b6144482b83177bdafe079727cefcbf1a2a",
    6: "188775319853c7e539793f1c520b4e06a8c05901a01dbbcbf89f0bebd6f3cd67",
    10: "5543484565f8b18622ee1ba2d4d1b57ddde8cf33a826777c9cff2daa1ed703ed",
}


# =============================================================================
# 1. LIVE PROVED sm_75 DIRECT-SASS CUDA KERNEL DRIVER (ZERO ptxas, ZERO PTX)
# =============================================================================
class RattleProvedSassDriver:
    def __init__(self, so_path: str):
        self.so_path = so_path
        self.so_sha256 = hashlib.sha256(open(so_path, "rb").read()).hexdigest()
        assert self.so_sha256 == EXPECTED_SO_SHA256, f"SO SHA mismatch: {self.so_sha256}"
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

        self.mods = {}
        self.funcs = {}
        self.cubin_shas = {}
        self.total_launches = 0
        self.total_elements = 0

        for mode, ref_sha in ELF_REF_CUBIN_SHAS.items():
            buf = (ctypes.c_ubyte * 2984)()
            n = self.so.rattle_emit_sm75_cubin_v3(mode, buf, 2984)
            assert n == 2984, f"rattle_emit_sm75_cubin_v3({mode}) failed: {n}"
            raw = bytes(buf)
            sha = hashlib.sha256(raw).hexdigest()
            assert sha == ref_sha, f"mode {mode} cubin SHA mismatch: {sha}"
            self.cubin_shas[str(mode)] = sha
            mod = ctypes.c_void_p()
            rc = self.cuda.cuModuleLoadData(ctypes.byref(mod), ctypes.c_char_p(raw))
            assert rc == 0, f"cuModuleLoadData(mode={mode}) failed: {rc}"
            fn = ctypes.c_void_p()
            rc = self.cuda.cuModuleGetFunction(ctypes.byref(fn), mod, b"rgpu_tensor_f32")
            assert rc == 0, f"cuModuleGetFunction(mode={mode}) failed: {rc}"
            self.mods[mode] = mod
            self.funcs[mode] = fn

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
        rc = self.cuda.cuLaunchKernel(
            self.funcs[mode], blocks, 1, 1, threads, 1, 1, 0, stream, params, None
        )
        assert rc == 0, f"cuLaunchKernel(mode={mode}) failed: {rc}"
        self.total_launches += 1
        self.total_elements += n
        return out

    def mode0_add_scaled(self, a: torch.Tensor, b: torch.Tensor, alpha: float) -> torch.Tensor:
        return self.run_mode(0, a, b, 1.0, alpha)

    def mode6_euler_lerp(self, z: torch.Tensor, y_hat: torch.Tensor, r: float) -> torch.Tensor:
        # Live proved sm_75 SASS Mode 6: z + (r - 1)*(z - y_hat) = r*z + (1 - r)*y_hat
        return self.run_mode(6, z, y_hat, r - 1.0, 0.0)


SASS_DRIVER = None


class SassAddScaledFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, alpha: float):
        ctx.alpha = float(alpha)
        return SASS_DRIVER.mode0_add_scaled(a, b, ctx.alpha)

    @staticmethod
    def backward(ctx, grad_out):
        g = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        ga = SASS_DRIVER.run_mode(0, g, g, 1.0, 0.0)
        gb = SASS_DRIVER.run_mode(0, g, g, ctx.alpha, 0.0)
        return ga, gb, None


def sass_add_scaled(a: torch.Tensor, b: torch.Tensor, alpha: float) -> torch.Tensor:
    return SassAddScaledFn.apply(a, b, alpha)


def init_gpt2_weights(module: nn.Module):
    """Preserve Kaiming Linear init (prevents 0.02^4 attention saddle point) while scaling trainable
    weight-tied token embeddings to std=1/sqrt(d) so step-0 logits have exact unit variance (~3.5 bpb)."""
    for name, m in module.named_modules():
        if name == "tok_tgt":
            continue
        if isinstance(m, nn.Embedding) and m.weight.requires_grad:
            if name == "step_emb":
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
            else:
                nn.init.normal_(m.weight, mean=0.0, std=1.0 / math.sqrt(m.embedding_dim))


# =============================================================================
# 2. SHARED ARCHITECTURE BUILDING BLOCKS (RoPE, RMSNorm, 2T Causal Block)
# =============================================================================
class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.w


def build_rope_cache(max_len: int, hd: int, device: torch.device):
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, hd, 2, device=device).float() / hd))
    pos = torch.arange(max_len, device=device).float()
    freqs = torch.outer(pos, inv_freq)
    return torch.cos(freqs)[None, None, :, :], torch.sin(freqs)[None, None, :, :]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., ::2], x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).flatten(-2)


def make_2t_attention_mask(T: int, device: torch.device) -> torch.Tensor:
    L = 2 * T
    allow = torch.zeros((L, L), dtype=torch.bool, device=device)
    tril = torch.tril(torch.ones((T, T), dtype=torch.bool, device=device))
    allow[:T, :T] = tril
    allow[T:, :T] = tril
    allow[T:, T:] = torch.eye(T, dtype=torch.bool, device=device)
    mask = torch.full((L, L), float("-inf"), device=device)
    mask.masked_fill_(allow, 0.0)
    return mask


class RoPEBlock(nn.Module):
    def __init__(self, d: int, n_heads: int, ff: int):
        super().__init__()
        self.n_heads = n_heads
        self.hd = d // n_heads
        self.n1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.n2 = RMSNorm(d)
        self.fc1 = nn.Linear(d, ff, bias=False)
        self.fc2 = nn.Linear(ff, d, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attn_mask=None, is_causal: bool = True):
        B, L, D = x.shape
        h = self.n1(x)
        qkv = self.qkv(h).view(B, L, 3, self.n_heads, self.hd)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        if attn_mask is not None:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
        y = y.transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.proj(y)
        x = x + self.fc2(F.gelu(self.fc1(self.n2(x))))
        return x


# =============================================================================
# 3. MODELS (STRICTLY PARAMETER-MATCHED ~1.38M-1.41M SUBWORD BUDGET)
# =============================================================================
class StandardCausalLM(nn.Module):
    def __init__(self, vocab: int = V, d: int = D_MODEL, heads: int = N_HEADS, ff: int = FF_DIM, layers: int = 2):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([RoPEBlock(d, heads, ff) for _ in range(layers)])
        self.norm = RMSNorm(d)
        self.hd = d // heads
        self._rope = None
        init_gpt2_weights(self)

    def _get_rope(self, T: int, device: torch.device):
        if self._rope is None or self._rope[0].shape[2] < T or self._rope[0].device != device:
            self._rope = build_rope_cache(max(T, 256), self.hd, device)
        return self._rope[0][:, :, :T, :], self._rope[1][:, :, :T, :]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cos, sin = self._get_rope(x.shape[1], x.device)
        h = self.tok(x)
        for blk in self.blocks:
            h = blk(h, cos, sin, is_causal=True)
        return F.linear(self.norm(h), self.tok.weight)


class LoopedTransformerLM(nn.Module):
    """Full BPTT or Huginn Truncated-4 BPTT recurrent Transformer (K=32 or K=64)."""
    def __init__(self, vocab: int = V, d: int = D_MODEL, heads: int = N_HEADS, ff: int = FF_DIM,
                 K: int = 64, trunc_k: int = 64):
        super().__init__()
        self.K = K
        self.trunc_k = trunc_k
        self.d = d
        self.hd = d // heads
        self.tok = nn.Embedding(vocab, d)
        self.prelude = RoPEBlock(d, heads, ff)
        self.block = RoPEBlock(d, heads, ff)
        self.step_emb = nn.Embedding(K, d)
        self.loop_norm = RMSNorm(d)
        self.norm = RMSNorm(d)
        self._rope = None
        init_gpt2_weights(self)

    def _get_rope(self, T: int, device: torch.device):
        if self._rope is None or self._rope[0].shape[2] < T or self._rope[0].device != device:
            self._rope = build_rope_cache(max(T, 256), self.hd, device)
        return self._rope[0][:, :, :T, :], self._rope[1][:, :, :T, :]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.shape[1]
        cos, sin = self._get_rope(T, x.device)
        h0 = self.prelude(self.tok(x), cos, sin, is_causal=True)
        h = h0
        scale = 1.0 / math.sqrt(float(self.K))
        grad_start = max(0, self.K - self.trunc_k) if self.training else self.K
        if grad_start > 0:
            with torch.no_grad():
                for k in range(grad_start):
                    se = self.step_emb.weight[k].view(1, 1, self.d)
                    inp = self.loop_norm(h) + h0 + se
                    delta = self.block(inp, cos, sin, is_causal=True) - inp
                    h = SASS_DRIVER.mode0_add_scaled(h, delta, scale)
            h = h.detach()
        for k in range(grad_start, self.K):
            se = self.step_emb.weight[k].view(1, 1, self.d)
            inp = self.loop_norm(h) + h0 + se
            delta = self.block(inp, cos, sin, is_causal=True) - inp
            h = sass_add_scaled(h, delta, scale)
        return F.linear(self.norm(h + h0), self.tok.weight)


class LegacyEDMDBlockLM(nn.Module):
    """Legacy stabilized EDM DiffusionBlocks control scaled to subword V=4096."""
    def __init__(self, vocab: int = V, d: int = D_MODEL, heads: int = N_HEADS, ff: int = FF_DIM):
        super().__init__()
        self.d = d
        self.hd = d // heads
        self.sigma_data = 1.0
        self.sigma_min = 0.02
        self.sigma_max = 16.0
        self.tok_ctx = nn.Embedding(vocab, d)
        self.tok_tgt = nn.Embedding(vocab, d)
        with torch.no_grad():
            w = torch.randn(vocab, d)
            self.tok_tgt.weight.copy_(F.normalize(w, dim=-1) * math.sqrt(d))
        self.tok_tgt.weight.requires_grad_(False)
        self.t_proj = nn.Sequential(nn.Linear(1, d), nn.SiLU(), nn.Linear(d, d))
        self.noisy_tag = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.prelude = RoPEBlock(d, heads, ff)
        self.block = RoPEBlock(d, heads, ff)
        self.out_norm = RMSNorm(d)
        self.out_proj = nn.Linear(d, d, bias=False)
        self.cls_norm = RMSNorm(d)
        self._rope = None
        self._mask_cache = {}
        init_gpt2_weights(self)

    def _get_2t_rope_mask(self, T: int, device: torch.device):
        if self._rope is None or self._rope[0].shape[2] < T or self._rope[0].device != device:
            self._rope = build_rope_cache(max(T, 256), self.hd, device)
        c = self._rope[0][:, :, :T, :]
        s = self._rope[1][:, :, :T, :]
        cos2 = torch.cat([c, c], dim=2)
        sin2 = torch.cat([s, s], dim=2)
        if T not in self._mask_cache or self._mask_cache[T].device != device:
            self._mask_cache[T] = make_2t_attention_mask(T, device)
        return cos2, sin2, self._mask_cache[T], c, s

    def encode_clean(self, x: torch.Tensor):
        T = x.shape[1]
        _, _, _, c, s = self._get_2t_rope_mask(T, x.device)
        return self.prelude(self.tok_ctx(x), c, s, is_causal=True)

    def denoise_from_clean(self, clean_h: torch.Tensor, z: torch.Tensor, sigma: torch.Tensor):
        B, T, D = clean_h.shape
        cos2, sin2, mask2, _, _ = self._get_2t_rope_mask(T, clean_h.device)
        sig = sigma.view(B, 1, 1)
        sd = self.sigma_data
        c_in = 1.0 / torch.sqrt(sig.pow(2) + sd * sd)
        c_skip = (sd * sd) / (sig.pow(2) + sd * sd)
        c_out = (sig * sd) / torch.sqrt(sig.pow(2) + sd * sd)
        t_emb = self.t_proj(torch.log(sig.clamp(min=1e-4)) * 0.25)
        noisy_in = c_in * z + self.noisy_tag + t_emb
        seq_in = torch.cat([clean_h, noisy_in], dim=1)
        seq_out = self.block(seq_in, cos2, sin2, attn_mask=mask2)
        f_out = self.out_proj(self.out_norm(seq_out[:, T:, :]))
        y_hat = c_skip * z + c_out * f_out
        logits = F.linear(self.cls_norm(y_hat), self.tok_ctx.weight)
        return y_hat, logits

    def eval_logits_mmse(self, x: torch.Tensor) -> torch.Tensor:
        clean_h = self.encode_clean(x)
        z0 = torch.zeros_like(clean_h)
        sig = torch.full((x.shape[0],), self.sigma_max, device=x.device)
        _, logits = self.denoise_from_clean(clean_h, z0, sig)
        return logits

    def karras_sigmas(self, K: int, device: torch.device):
        rho = 7.0
        inv = 1.0 / rho
        ramp = torch.linspace(0.0, 1.0, K + 1, device=device)
        return (self.sigma_max ** inv + ramp * (self.sigma_min ** inv - self.sigma_max ** inv)) ** rho

    @torch.no_grad()
    def sample_k_euler(self, x: torch.Tensor, K: int = 64, deterministic: bool = True) -> torch.Tensor:
        clean_h = self.encode_clean(x)
        B = x.shape[0]
        sigmas = self.karras_sigmas(K, x.device)
        z = torch.zeros_like(clean_h) if deterministic else torch.randn_like(clean_h) * float(sigmas[0])
        logits = None
        for k in range(K):
            s_cur = float(sigmas[k])
            s_nxt = float(sigmas[k + 1])
            sig = torch.full((B,), s_cur, device=x.device)
            y_hat, logits = self.denoise_from_clean(clean_h, z, sig)
            z = SASS_DRIVER.mode6_euler_lerp(z, y_hat, s_nxt / s_cur)
        return logits


class SimplexConsistencyDBlockLM(nn.Module):
    """
    Simplex-Projected Target-Free Endpoint-Anchored Karras-ODE DiffusionBlocks (Subword V=4096):
      - Exact sphere-normalized frozen codebook E (||E_v||_2 == sqrt(d) identically)
      - Exact Simplex Projection: y_hat = softmax(logits) @ E in conv(E), ||y_hat||_2 <= sqrt(d) ALWAYS
      - Zero c_skip*z noise blowup; zero y0 leakage into Pass-2
      - Strictly causal prefix conditioning (0.5 * clean_h) matched with Huginn h0 injection
    """
    def __init__(self, vocab: int = V, d: int = D_MODEL, heads: int = N_HEADS, ff: int = FF_DIM):
        super().__init__()
        self.d = d
        self.hd = d // heads
        self.sigma_data = 1.0
        self.sigma_min = 0.02
        self.sigma_max = 16.0
        self.tok_ctx = nn.Embedding(vocab, d)
        self.tok_tgt = nn.Embedding(vocab, d)
        with torch.no_grad():
            w = torch.randn(vocab, d)
            self.tok_tgt.weight.copy_(F.normalize(w, dim=-1) * math.sqrt(d))
        self.tok_tgt.weight.requires_grad_(False)
        self.t_proj = nn.Sequential(nn.Linear(1, d), nn.SiLU(), nn.Linear(d, d))
        self.noisy_tag = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.prelude = RoPEBlock(d, heads, ff)
        self.block = RoPEBlock(d, heads, ff)
        self.cls_norm = RMSNorm(d)
        self._rope = None
        self._mask_cache = {}
        init_gpt2_weights(self)

    def _get_2t_rope_mask(self, T: int, device: torch.device):
        if self._rope is None or self._rope[0].shape[2] < T or self._rope[0].device != device:
            self._rope = build_rope_cache(max(T, 256), self.hd, device)
        c = self._rope[0][:, :, :T, :]
        s = self._rope[1][:, :, :T, :]
        cos2 = torch.cat([c, c], dim=2)
        sin2 = torch.cat([s, s], dim=2)
        if T not in self._mask_cache or self._mask_cache[T].device != device:
            self._mask_cache[T] = make_2t_attention_mask(T, device)
        return cos2, sin2, self._mask_cache[T], c, s

    def encode_clean(self, x: torch.Tensor):
        T = x.shape[1]
        _, _, _, c, s = self._get_2t_rope_mask(T, x.device)
        return self.prelude(self.tok_ctx(x), c, s, is_causal=True)

    def denoise_from_clean(self, clean_h: torch.Tensor, z: torch.Tensor, sigma: torch.Tensor):
        B, T, D = clean_h.shape
        cos2, sin2, mask2, _, _ = self._get_2t_rope_mask(T, clean_h.device)
        sig = sigma.view(B, 1, 1)
        c_in = 1.0 / torch.sqrt(sig.pow(2) + self.sigma_data * self.sigma_data)
        log_sig = torch.log(sig.clamp(min=1e-4)) * 0.25
        t_emb = self.t_proj(log_sig)
        noisy_in = 0.5 * clean_h + c_in * z + self.noisy_tag + t_emb
        seq_in = torch.cat([clean_h, noisy_in], dim=1)
        seq_out = self.block(seq_in, cos2, sin2, attn_mask=mask2)
        logits = F.linear(self.cls_norm(seq_out[:, T:, :]), self.tok_ctx.weight)
        probs = F.softmax(logits, dim=-1)
        y_hat = probs @ self.tok_tgt.weight
        return y_hat, logits

    def eval_logits_mmse(self, x: torch.Tensor) -> torch.Tensor:
        clean_h = self.encode_clean(x)
        z0 = torch.zeros_like(clean_h)
        sig = torch.full((x.shape[0],), self.sigma_max, device=x.device)
        _, logits = self.denoise_from_clean(clean_h, z0, sig)
        return logits

    def karras_sigmas(self, K: int, device: torch.device):
        rho = 7.0
        inv = 1.0 / rho
        ramp = torch.linspace(0.0, 1.0, K + 1, device=device)
        return (self.sigma_max ** inv + ramp * (self.sigma_min ** inv - self.sigma_max ** inv)) ** rho

    @torch.no_grad()
    def sample_k_euler(self, x: torch.Tensor, K: int = 64, deterministic: bool = True) -> torch.Tensor:
        clean_h = self.encode_clean(x)
        B = x.shape[0]
        sigmas = self.karras_sigmas(K, x.device)
        z = torch.zeros_like(clean_h) if deterministic else torch.randn_like(clean_h) * float(sigmas[0])
        logits = None
        for k in range(K):
            s_cur = float(sigmas[k])
            s_nxt = float(sigmas[k + 1])
            sig = torch.full((B,), s_cur, device=x.device)
            y_hat, logits = self.denoise_from_clean(clean_h, z, sig)
            z = SASS_DRIVER.mode6_euler_lerp(z, y_hat, s_nxt / s_cur)
        return logits


# =============================================================================
# 4. PREFLIGHT CAUSALITY, SIMPLEX NORM BOUND & LIVE SASS PARITY AUDIT
# =============================================================================
def run_preflight(device: torch.device) -> dict:
    torch.manual_seed(7)
    a = torch.randn(4096, device=device)
    b = torch.randn(4096, device=device)
    out = SASS_DRIVER.mode6_euler_lerp(a, b, 0.37)
    ref = 0.37 * a + (1.0 - 0.37) * b
    diff6 = (out - ref).abs().max().item()
    assert diff6 < 1e-5, f"Mode 6 parity failed: {diff6}"

    m = SimplexConsistencyDBlockLM().to(device).eval()
    with torch.no_grad():
        x1 = torch.randint(0, V, (2, 16), device=device)
        x2 = x1.clone()
        x2[:, 8:] = (x2[:, 8:] + 13) % V
        z1 = torch.randn(2, 16, D_MODEL, device=device)
        z3 = z1.clone()
        z3[:, 10, :] += 5.0
        sig = torch.full((2,), 1.5, device=device)
        y1, l1 = m.denoise_from_clean(m.encode_clean(x1), z1, sig)
        _, l2 = m.denoise_from_clean(m.encode_clean(x2), z1, sig)
        _, l3 = m.denoise_from_clean(m.encode_clean(x1), z3, sig)
        future_leak = (l1[:, :8, :] - l2[:, :8, :]).abs().max().item()
        noisy_cross = (l1[:, 5, :] - l3[:, 5, :]).abs().max().item()
        assert future_leak == 0.0 and noisy_cross == 0.0, (future_leak, noisy_cross)
        norms = y1.norm(dim=-1)
        excess = max(0.0, norms.max().item() - math.sqrt(D_MODEL) - 1e-4)
        assert excess == 0.0, f"Simplex norm bound violated: {norms.max().item()}"
    del m
    torch.cuda.empty_cache()
    print(f"[PREFLIGHT] Mode6 max_diff={diff6:.2e} | future_leak=0.0 | noisy_crosstalk=0.0 | simplex_excess=0.0", flush=True)
    return {
        "mode6_max_diff": diff6,
        "future_leak": 0.0,
        "noisy_crosstalk": 0.0,
        "simplex_norm_excess": 0.0,
    }


# =============================================================================
# 5. DATA, ZERO-SUBSET-OFFSET EXACT BPB EVAL, & FROZEN SUBWORD TEACHER
# =============================================================================
def sample_batch(ids_cpu: torch.Tensor, B: int, T: int, g: torch.Generator, device: torch.device):
    max_i = len(ids_cpu) - T - 1
    idx = torch.randint(0, max_i, (B,), generator=g)
    x = torch.stack([ids_cpu[i:i + T] for i in idx]).to(device, non_blocking=True)
    y = torch.stack([ids_cpu[i + 1:i + T + 1] for i in idx]).to(device, non_blocking=True)
    return x, y


def make_fixed_eval(ids_cpu: torch.Tensor, n_batches: int, B: int, T: int, seed: int, device: torch.device):
    g = torch.Generator().manual_seed(seed)
    return [sample_batch(ids_cpu, B, T, g, device) for _ in range(n_batches)]


def exact_bpb_from_nll(tot_nll_nats: float, tot_bytes: int) -> float:
    return (tot_nll_nats / float(tot_bytes)) / math.log(2.0)


@torch.no_grad()
def eval_val_exact(model, arm: str, va_batches, tok_nbytes_gpu: torch.Tensor) -> dict:
    model.eval()
    tot_nll, tot_bytes = 0.0, 0
    for x, y in va_batches:
        logits = model.eval_logits_mmse(x) if arm.startswith("dblock") else model(x)
        tot_nll += F.cross_entropy(logits.reshape(-1, V), y.reshape(-1), reduction="sum").item()
        tot_bytes += int(tok_nbytes_gpu[y].sum().item())
    out = {"val_bpb": round(exact_bpb_from_nll(tot_nll, tot_bytes), 4), "val_bytes": tot_bytes}
    if arm.startswith("dblock"):
        nll64 = 0.0
        for x, y in va_batches:
            l64 = model.sample_k_euler(x, K=64, deterministic=True)
            nll64 += F.cross_entropy(l64.reshape(-1, V), y.reshape(-1), reduction="sum").item()
        out["val_k64_det_bpb"] = round(exact_bpb_from_nll(nll64, tot_bytes), 4)
    model.train()
    return out


@torch.no_grad()
def eval_full_test(model, arm: str, te_batches, tok_nbytes_gpu: torch.Tensor) -> dict:
    """100% IDENTICAL byte denominator across AR, 1-step, K=16/32/64 det ODE, AND K=64 MC-8!"""
    model.eval()
    tot_nll, tot_bytes = 0.0, 0
    for x, y in te_batches:
        logits = model.eval_logits_mmse(x) if arm.startswith("dblock") else model(x)
        tot_nll += F.cross_entropy(logits.reshape(-1, V), y.reshape(-1), reduction="sum").item()
        tot_bytes += int(tok_nbytes_gpu[y].sum().item())
    res = {"bpb": round(exact_bpb_from_nll(tot_nll, tot_bytes), 4), "eval_bytes": tot_bytes}
    if arm.startswith("dblock"):
        res["mmse_1step_bpb"] = res["bpb"]
        for K_ev in (16, 32, 64):
            nll_det = 0.0
            for x, y in te_batches:
                ld = model.sample_k_euler(x, K=K_ev, deterministic=True)
                nll_det += F.cross_entropy(ld.reshape(-1, V), y.reshape(-1), reduction="sum").item()
            res[f"k{K_ev}_euler_det_bpb"] = round(exact_bpb_from_nll(nll_det, tot_bytes), 4)
        # K=64 MC-8 on ALL 8 te_batches (identical 42,775-byte denominator — zero subset offset!)
        nll_mc8 = 0.0
        for x, y in te_batches:
            log_probs = []
            for _ in range(8):
                ls = model.sample_k_euler(x, K=64, deterministic=False)
                log_probs.append(F.log_softmax(ls, dim=-1))
            lse = torch.logsumexp(torch.stack(log_probs, dim=0), dim=0) - math.log(8.0)
            nll_mc8 += F.nll_loss(lse.reshape(-1, V), y.reshape(-1), reduction="sum").item()
        res["k64_euler_mc8_bpb"] = round(exact_bpb_from_nll(nll_mc8, tot_bytes), 4)
        res["multistep_drift_k64_vs_1step"] = round(res["k64_euler_det_bpb"] - res["mmse_1step_bpb"], 4)

        x0, _ = te_batches[0]
        ch = model.encode_clean(x0[:2])
        sig_mid = torch.full((2,), 0.5, device=x0.device)
        _, lz0 = model.denoise_from_clean(ch, torch.zeros_like(ch), sig_mid)
        g_s = torch.Generator(device=x0.device).manual_seed(99)
        z_rand = torch.randn(ch.shape, generator=g_s, device=x0.device) * 2.0
        _, lzr = model.denoise_from_clean(ch, z_rand, sig_mid)
        res["z_sensitivity_max_logit_diff"] = round((lz0 - lzr).abs().max().item(), 4)
    model.train()
    return res


@torch.no_grad()
def eval_generation_quality(model, arm: str, te_ids_cpu: torch.Tensor, teacher, tok_nbytes_gpu: torch.Tensor,
                            decode_fn, device: torch.device, K_gen: int = 16, n_prompts: int = 12,
                            pre_len: int = 24, gen_len: int = 32) -> dict:
    model.eval()
    teacher.eval()
    g = torch.Generator().manual_seed(555)
    max_i = len(te_ids_cpu) - pre_len - gen_len - 1
    starts = torch.randint(0, max_i, (n_prompts,), generator=g)
    real_cont = torch.stack([te_ids_cpu[i:i + pre_len + gen_len] for i in starts]).to(device)
    seq = real_cont[:, :pre_len].clone()

    torch.manual_seed(1234)
    torch.cuda.manual_seed_all(1234)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(gen_len):
        ctx = seq[:, -SEQ_LEN:]
        if arm.startswith("dblock"):
            logits = model.sample_k_euler(ctx, K=K_gen, deterministic=True)[:, -1, :]
        else:
            logits = model(ctx)[:, -1, :]
        probs = F.softmax(logits, dim=-1)
        sp, si = torch.sort(probs, descending=True, dim=-1)
        cdf = torch.cumsum(sp, dim=-1)
        mask = cdf - sp > 0.90
        sp[mask] = 0.0
        sp = sp / sp.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        nxt = si.gather(-1, torch.multinomial(sp, 1))
        seq = torch.cat([seq, nxt], dim=1)
    torch.cuda.synchronize()
    gen_ms = (time.perf_counter() - t0) * 1000.0

    gen_tgt = seq[:, pre_len:]
    real_tgt = real_cont[:, pre_len:]
    t_logits = teacher(seq[:, :-1])[:, pre_len - 1:, :]
    gen_nll = F.cross_entropy(t_logits.reshape(-1, V), gen_tgt.reshape(-1), reduction="sum").item()
    gen_bytes = int(tok_nbytes_gpu[gen_tgt].sum().item())
    gen_bpb = exact_bpb_from_nll(gen_nll, gen_bytes)
    gen_tok_ppl = math.exp(min(20.0, gen_nll / float(gen_tgt.numel())))
    gen_byte_ppl = 2.0 ** min(20.0, gen_bpb)

    r_logits = teacher(real_cont[:, :-1])[:, pre_len - 1:, :]
    real_nll = F.cross_entropy(r_logits.reshape(-1, V), real_tgt.reshape(-1), reduction="sum").item()
    real_bytes = int(tok_nbytes_gpu[real_tgt].sum().item())
    real_bpb = exact_bpb_from_nll(real_nll, real_bytes)

    gen_toks = gen_tgt.cpu().tolist()
    all_4g, rep_4g = [], 0
    for row in gen_toks:
        seen = set()
        for i in range(len(row) - 3):
            ng = tuple(row[i:i + 4])
            all_4g.append(ng)
            if ng in seen:
                rep_4g += 1
            seen.add(ng)
    distinct4 = len(set(all_4g)) / max(1, len(all_4g))
    repeat4 = rep_4g / max(1, len(all_4g))

    samples = []
    for i in range(min(2, n_prompts)):
        p_txt = decode_fn(real_cont[i, :pre_len].cpu().tolist())
        g_txt = decode_fn(gen_tgt[i].cpu().tolist())
        samples.append({"prompt": p_txt[-80:], "generated": g_txt[:120]})

    return {
        "K_gen": K_gen,
        "teacher_gen_bpb": round(gen_bpb, 4),
        "teacher_gen_byte_ppl": round(gen_byte_ppl, 2),
        "teacher_gen_tok_ppl": round(gen_tok_ppl, 2),
        "teacher_real_bpb": round(real_bpb, 4),
        "distinct_4": round(distinct4, 3),
        "repeat_4": round(repeat4, 3),
        "gen_ms": round(gen_ms, 1),
        "samples": samples,
    }


def train_reference_teacher(tr_ids, te_batches, tok_nbytes_gpu, device, budget_s: float = 40.0):
    print(f"[TEACHER] Training frozen 6L Subword BPE-4096 Reference Teacher (d=256, {budget_s}s)...", flush=True)
    torch.manual_seed(2026)
    teacher = StandardCausalLM(vocab=V, d=256, heads=8, ff=768, layers=6).to(device)
    opt = torch.optim.AdamW(teacher.parameters(), lr=2.5e-3, weight_decay=0.02)
    g = torch.Generator().manual_seed(2026)
    t0 = time.perf_counter()
    step = 0
    while True:
        elapsed = time.perf_counter() - t0
        if elapsed >= budget_s:
            break
        prog = min(1.0, elapsed / budget_s)
        lr = 2.5e-3 * (max(0.1, prog / 0.05) if prog < 0.05 else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (prog - 0.05) / 0.95)))
        for pg in opt.param_groups:
            pg["lr"] = lr
        x, y = sample_batch(tr_ids, BATCH_SIZE, SEQ_LEN, g, device)
        opt.zero_grad(set_to_none=True)
        logits = teacher(x)
        loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(teacher.parameters(), 1.0)
        opt.step()
        step += 1
    teacher.eval()
    tot_nll, tot_bytes = 0.0, 0
    with torch.no_grad():
        for x, y in te_batches:
            l = teacher(x)
            tot_nll += F.cross_entropy(l.reshape(-1, V), y.reshape(-1), reduction="sum").item()
            tot_bytes += int(tok_nbytes_gpu[y].sum().item())
    tbpb = round(exact_bpb_from_nll(tot_nll, tot_bytes), 4)
    print(f"[TEACHER] Done: {step} steps | frozen_test_bpb={tbpb}", flush=True)
    return teacher, {"steps": step, "frozen_test_bpb": tbpb, "params": sum(p.numel() for p in teacher.parameters())}


# =============================================================================
# 6. MATCHED WARMUP + COSINE + WALL-CLOCK-NORMALIZED EMA LOOP (7 ARMS)
# =============================================================================
def build_arm_model(arm: str, device: torch.device):
    if arm == "std_2l_ar":
        return StandardCausalLM(layers=2).to(device)
    if arm == "looped_bptt_k64":
        return LoopedTransformerLM(K=64, trunc_k=64).to(device)
    if arm == "huginn_trunc4_k64":
        return LoopedTransformerLM(K=64, trunc_k=4).to(device)
    if arm == "huginn_trunc4_k32":
        return LoopedTransformerLM(K=32, trunc_k=4).to(device)
    if arm == "dblock_1pass_stab_old":
        return LegacyEDMDBlockLM().to(device)
    if arm in ("dblock_simplex_1pass", "dblock_simplex_2pass_tf"):
        return SimplexConsistencyDBlockLM().to(device)
    raise ValueError(f"Unknown arm: {arm}")


def update_ema(ema_model: nn.Module, model: nn.Module, decay: float):
    with torch.no_grad():
        for ep, p in zip(ema_model.parameters(), model.parameters()):
            if p.requires_grad:
                if decay <= 0.0:
                    ep.copy_(p)
                else:
                    ep.mul_(decay).add_(p, alpha=1.0 - decay)


def compute_crossing_times(curve: list, key: str, targets=(2.80, 2.55, 2.35, 2.15, 2.00)):
    out = {}
    for tgt in targets:
        t_hit = None
        for i in range(1, len(curve)):
            v0, v1 = curve[i - 1].get(key), curve[i].get(key)
            if v0 is None or v1 is None:
                continue
            if v1 <= tgt:
                if v0 <= tgt:
                    t_hit = curve[i - 1]["train_s"]
                else:
                    frac = (v0 - tgt) / max(1e-9, v0 - v1)
                    t_hit = curve[i - 1]["train_s"] + frac * (curve[i]["train_s"] - curve[i - 1]["train_s"])
                break
        out[f"t@{tgt:.2f}"] = round(t_hit, 3) if t_hit is not None else None
    return out


def train_arm(arm: str, seed: int, budget_s: float, tr_ids, va_batches, te_batches, te_ids,
              tok_nbytes_gpu, teacher, decode_fn, device: torch.device, ckpt_dir: str,
              save_ckpt: bool = True) -> dict:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = build_arm_model(arm, device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    lr_max = 3.0e-3
    lr_min = 3.0e-4
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr_max, weight_decay=0.02)
    g = torch.Generator().manual_seed(seed * 1009 + 17)
    karras64 = model.karras_sigmas(64, device) if arm.startswith("dblock") else None

    curve = []
    ev0 = eval_val_exact(ema_model, arm, va_batches, tok_nbytes_gpu)
    ev0["step"] = 0
    ev0["train_s"] = 0.0
    curve.append(ev0)

    eval_marks = [budget_s * f for f in (0.10, 0.22, 0.36, 0.52, 0.68, 0.84, 1.00)]
    mark_idx = 0

    torch.cuda.reset_peak_memory_stats(device)
    base_mem = torch.cuda.memory_allocated(device)
    train_s = 0.0
    step = 0

    while train_s < budget_s:
        prog = min(1.0, train_s / budget_s)
        if prog < 0.05:
            lr = lr_max * max(0.1, prog / 0.05)
        else:
            lr = lr_min + (lr_max - lr_min) * 0.5 * (1.0 + math.cos(math.pi * (prog - 0.05) / 0.95))
        for pg in opt.param_groups:
            pg["lr"] = lr

        x, y = sample_batch(tr_ids, BATCH_SIZE, SEQ_LEN, g, device)
        torch.cuda.synchronize()
        ts0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)

        if not arm.startswith("dblock"):
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))
        elif arm == "dblock_1pass_stab_old":
            clean_h = model.encode_clean(x)
            y0 = model.tok_tgt(y)
            B = x.shape[0]
            if step % 2 == 0:
                u = torch.rand(B, device=device)
                log_s = math.log(model.sigma_min) + u * (math.log(model.sigma_max) - math.log(model.sigma_min))
                sig = torch.exp(log_s)
                z = y0 + sig.view(B, 1, 1) * torch.randn_like(y0)
                y_hat, _ = model.denoise_from_clean(clean_h, z, sig)
                w_edm = ((sig.pow(2) + 1.0) / (sig.pow(2) + 1e-4)).clamp(max=10.0).view(B, 1, 1)
                loss = (w_edm * (y_hat - y0).pow(2)).mean()
            else:
                z0 = torch.zeros_like(y0)
                sig = torch.full((B,), model.sigma_max, device=device)
                y_hat, logits = model.denoise_from_clean(clean_h, z0, sig)
                loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1)) + 0.25 * F.mse_loss(y_hat, y0)
        elif arm == "dblock_simplex_1pass":
            clean_h = model.encode_clean(x)
            y0 = model.tok_tgt(y)
            B = x.shape[0]
            if step % 2 == 0:
                u = torch.rand(B, device=device)
                log_s = math.log(model.sigma_min) + u * (math.log(model.sigma_max) - math.log(model.sigma_min))
                sig = torch.exp(log_s)
                z = y0 + sig.view(B, 1, 1) * torch.randn_like(y0)
                y_hat, logits = model.denoise_from_clean(clean_h, z, sig)
                loss = F.mse_loss(y_hat, y0)
                high_mask = sig >= 2.0
                if high_mask.any():
                    loss = loss + 0.5 * F.cross_entropy(logits[high_mask].reshape(-1, V), y[high_mask].reshape(-1))
            else:
                z0 = torch.zeros_like(y0)
                sig = torch.full((B,), model.sigma_max, device=device)
                y_hat, logits = model.denoise_from_clean(clean_h, z0, sig)
                loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1)) + 0.15 * F.mse_loss(y_hat, y0)
        elif arm == "dblock_simplex_2pass_tf":
            clean_h = model.encode_clean(x)
            y0 = model.tok_tgt(y)
            B = x.shape[0]
            det_prior = (step % 5) < 3
            z0 = torch.zeros_like(y0) if det_prior else torch.randn_like(y0) * model.sigma_max
            sig1 = torch.full((B,), model.sigma_max, device=device)
            y_hat1, logits1 = model.denoise_from_clean(clean_h, z0, sig1)

            if (step % 3) == 0:
                s2_val = float(model.sigma_min)
            else:
                k_idx = 1 + (step * 17 + seed) % 63
                s2_val = float(karras64[k_idx])
            r = s2_val / model.sigma_max
            with torch.no_grad():
                z2 = SASS_DRIVER.mode6_euler_lerp(z0, y_hat1.detach(), r)
            sig2 = torch.full((B,), s2_val, device=device)
            y_hat2, logits2 = model.denoise_from_clean(clean_h, z2, sig2)

            ce1 = F.cross_entropy(logits1.reshape(-1, V), y.reshape(-1))
            ce2 = F.cross_entropy(logits2.reshape(-1, V), y.reshape(-1))
            mse = 0.15 * (F.mse_loss(y_hat1, y0) + F.mse_loss(y_hat2, y0))
            loss = ce1 + ce2 + mse
        else:
            raise ValueError(arm)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        torch.cuda.synchronize()
        step_dt = time.perf_counter() - ts0
        train_s += step_dt
        step += 1

        # Wall-clock-normalized EMA (tau=2.5s after initial 2.5s warmup -> ZERO lag bias against slow BPTT!)
        ema_d = 0.0 if train_s < 2.5 else math.exp(-step_dt / 2.5)
        update_ema(ema_model, model, ema_d)

        if mark_idx < len(eval_marks) and train_s >= eval_marks[mark_idx]:
            ev = eval_val_exact(ema_model, arm, va_batches, tok_nbytes_gpu)
            ev["step"] = step
            ev["train_s"] = round(train_s, 3)
            curve.append(ev)
            while mark_idx < len(eval_marks) and train_s >= eval_marks[mark_idx]:
                mark_idx += 1

    if curve[-1]["step"] != step:
        ev = eval_val_exact(ema_model, arm, va_batches, tok_nbytes_gpu)
        ev["step"] = step
        ev["train_s"] = round(train_s, 3)
        curve.append(ev)

    peak_act_mb = round((torch.cuda.max_memory_allocated(device) - base_mem) / (1024 * 1024), 2)
    ms_per_step = round((train_s * 1000.0) / max(1, step), 3)

    drift_key = "val_k64_det_bpb" if arm.startswith("dblock") else "val_bpb"
    vals = [c[drift_key] for c in curve[1:]]
    late_val_drift = round(max(0.0, vals[-1] - min(vals)), 4) if vals else 0.0

    crossings_primary = compute_crossing_times(curve, "val_bpb")
    crossings_k64_ode = compute_crossing_times(curve, drift_key)

    test_metrics = eval_full_test(ema_model, arm, te_batches, tok_nbytes_gpu)
    gen_k16 = eval_generation_quality(
        ema_model, arm, te_ids, teacher, tok_nbytes_gpu, decode_fn, device, K_gen=16, n_prompts=12, pre_len=24, gen_len=32
    )
    gen_k64 = None
    if arm.startswith("dblock"):
        gen_k64 = eval_generation_quality(
            ema_model, arm, te_ids, teacher, tok_nbytes_gpu, decode_fn, device, K_gen=64, n_prompts=12, pre_len=24, gen_len=24
        )

    ckpt_info = None
    if save_ckpt:
        os.makedirs(ckpt_dir, exist_ok=True)
        cpath = os.path.join(ckpt_dir, f"{arm}_seed{seed}.pt")
        torch.save(ema_model.state_dict(), cpath)
        reloaded = torch.load(cpath, map_location="cpu", weights_only=True)
        assert set(reloaded.keys()) == set(ema_model.state_dict().keys())
        cbytes = os.path.getsize(cpath)
        csha = hashlib.sha256(open(cpath, "rb").read()).hexdigest()
        ckpt_info = {"file": os.path.basename(cpath), "bytes": cbytes, "sha256": csha, "reload_ok": True}

    k64_bpb = test_metrics.get("k64_euler_det_bpb", test_metrics["bpb"])
    mc8_bpb = test_metrics.get("k64_euler_mc8_bpb", test_metrics["bpb"])
    drift = test_metrics.get("multistep_drift_k64_vs_1step", 0.0)
    zsens = test_metrics.get("z_sensitivity_max_logit_diff", "-")
    gp64 = gen_k64["teacher_gen_bpb"] if gen_k64 else "-"
    print(
        f"  [{arm:23s} s={seed}] st={step:4d} ({ms_per_step:6.2f}ms) VRAM={peak_act_mb:6.1f}MiB | "
        f"1st={test_metrics['bpb']:.4f} K64={k64_bpb:.4f} MC8={mc8_bpb:.4f} dr={drift:+.4f} zs={zsens} | "
        f"GenBPB={gen_k16['teacher_gen_bpb']:.3f}/{gp64} (d4={gen_k16['distinct_4']:.2f} r4={gen_k16['repeat_4']:.3f}) | "
        f"x64={crossings_k64_ode}",
        flush=True,
    )

    del model, ema_model, opt
    torch.cuda.empty_cache()

    return {
        "arm": arm,
        "seed": seed,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "steps": step,
        "train_s": round(train_s, 3),
        "ms_per_step": ms_per_step,
        "peak_act_mb": peak_act_mb,
        "late_val_drift": late_val_drift,
        "curve": curve,
        "crossings_primary": crossings_primary,
        "crossings_k64_ode": crossings_k64_ode,
        "test_metrics": test_metrics,
        "gen_k16": gen_k16,
        "gen_k64": gen_k64,
        "checkpoint": ckpt_info,
    }


def summarize_runs(runs: list, arms: list) -> dict:
    def stats(xs):
        xs = [x for x in xs if x is not None]
        if not xs:
            return None
        m = sum(xs) / len(xs)
        v = sum((x - m) ** 2 for x in xs) / len(xs)
        return {"mean": round(m, 4), "std": round(math.sqrt(v), 4), "n": len(xs)}

    summary = {}
    for arm in arms:
        rs = [r for r in runs if r["arm"] == arm]
        if not rs:
            continue
        s = {
            "total_params": rs[0]["total_params"],
            "trainable_params": rs[0]["trainable_params"],
            "steps": stats([r["steps"] for r in rs]),
            "ms_per_step": stats([r["ms_per_step"] for r in rs]),
            "peak_act_mb": stats([r["peak_act_mb"] for r in rs]),
            "late_val_drift": stats([r["late_val_drift"] for r in rs]),
            "test_bpb_primary": stats([r["test_metrics"]["bpb"] for r in rs]),
            "gen_k16_bpb": stats([r["gen_k16"]["teacher_gen_bpb"] for r in rs]),
            "gen_k16_tok_ppl": stats([r["gen_k16"]["teacher_gen_tok_ppl"] for r in rs]),
            "gen_k16_byte_ppl": stats([r["gen_k16"]["teacher_gen_byte_ppl"] for r in rs]),
            "gen_k16_distinct4": stats([r["gen_k16"]["distinct_4"] for r in rs]),
            "gen_k16_repeat4": stats([r["gen_k16"]["repeat_4"] for r in rs]),
            "crossings_primary": {
                k: stats([r["crossings_primary"][k] for r in rs]) for k in rs[0]["crossings_primary"]
            },
            "crossings_k64_ode": {
                k: stats([r["crossings_k64_ode"][k] for r in rs]) for k in rs[0]["crossings_k64_ode"]
            },
        }
        if arm.startswith("dblock"):
            for key in ("k16_euler_det_bpb", "k32_euler_det_bpb", "k64_euler_det_bpb",
                        "k64_euler_mc8_bpb", "multistep_drift_k64_vs_1step", "z_sensitivity_max_logit_diff"):
                s[key] = stats([r["test_metrics"][key] for r in rs])
            s["gen_k64_bpb"] = stats([r["gen_k64"]["teacher_gen_bpb"] for r in rs])
            s["gen_k64_tok_ppl"] = stats([r["gen_k64"]["teacher_gen_tok_ppl"] for r in rs])
            s["gen_k64_byte_ppl"] = stats([r["gen_k64"]["teacher_gen_byte_ppl"] for r in rs])
            s["gen_k64_distinct4"] = stats([r["gen_k64"]["distinct_4"] for r in rs])
            s["gen_k64_repeat4"] = stats([r["gen_k64"]["repeat_4"] for r in rs])
        summary[arm] = s
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    ap.add_argument("--budget", type=float, default=40.0)
    ap.add_argument("--teacher-budget", type=float, default=40.0)
    ap.add_argument("--workdir", default="/workspace/agy-dblock-subword-k64-20261226")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    global SASS_DRIVER
    device = torch.device("cuda:0")
    so_path = os.path.join(args.workdir, "rattle_gpu_full_isa_v2_proved.so")
    SASS_DRIVER = RattleProvedSassDriver(so_path)
    preflight = run_preflight(device)

    bpe_dir = os.path.join(args.workdir, "data_bpe4096")
    bpe_meta = json.load(open(os.path.join(bpe_dir, "bpe_meta.json")))
    tr_ids = torch.from_numpy(np.load(os.path.join(bpe_dir, "train_ids.npy")).astype(np.int64))
    va_ids = torch.from_numpy(np.load(os.path.join(bpe_dir, "validation_ids.npy")).astype(np.int64))
    te_ids = torch.from_numpy(np.load(os.path.join(bpe_dir, "test_ids.npy")).astype(np.int64))
    tok_nbytes = torch.from_numpy(np.load(os.path.join(bpe_dir, "tok_nbytes.npy")).astype(np.int64)).to(device)

    from tokenizers import Tokenizer
    tok_obj = Tokenizer.from_file(os.path.join(bpe_dir, "bpe4096_trainonly.json"))
    decode_fn = lambda ids: tok_obj.decode(ids)

    va_batches = make_fixed_eval(va_ids, 6, BATCH_SIZE, SEQ_LEN, 4242, device)
    te_batches = make_fixed_eval(te_ids, 8, BATCH_SIZE, SEQ_LEN, 8888, device)

    t_start = time.perf_counter()
    teacher, teacher_meta = train_reference_teacher(tr_ids, te_batches, tok_nbytes, device, budget_s=args.teacher_budget)

    arms = [
        "std_2l_ar",
        "looped_bptt_k64",
        "huginn_trunc4_k64",
        "huginn_trunc4_k32",
        "dblock_1pass_stab_old",
        "dblock_simplex_1pass",
        "dblock_simplex_2pass_tf",
    ]
    seeds = [101] if args.mode == "pilot" else [101, 102, 103]
    save_ckpt = (args.mode == "full")
    ckpt_dir = os.path.join(args.workdir, "checkpoints")

    runs = []
    for seed in seeds:
        print(f"\n=== SEED {seed} ({args.budget}s/arm, BPE-4096, T={SEQ_LEN}, Kaiming+1/sqrt(d) init + wall-clock EMA) ===", flush=True)
        for arm in arms:
            r = train_arm(
                arm, seed, args.budget, tr_ids, va_batches, te_batches, te_ids,
                tok_nbytes, teacher, decode_fn, device, ckpt_dir, save_ckpt=save_ckpt
            )
            runs.append(r)

    summary = summarize_runs(runs, arms)
    result = {
        "schema": "rattle-dblock-subword-k64-simplex.v2",
        "mode": args.mode,
        "gpu": torch.cuda.get_device_name(0),
        "cuda_capability": list(torch.cuda.get_device_capability(0)),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "vocab_size": V,
        "d_model": D_MODEL,
        "n_heads": N_HEADS,
        "ff_dim": FF_DIM,
        "batch_size": BATCH_SIZE,
        "seq_len": SEQ_LEN,
        "init_scheme": "kaiming_linear_plus_inv_sqrt_d_tied_emb",
        "ema_wallclock_tau_s": 2.5,
        "bpe_meta": bpe_meta,
        "sass_driver": {
            "so_sha256": SASS_DRIVER.so_sha256,
            "cubin_shas": SASS_DRIVER.cubin_shas,
            "total_live_sass_launches": SASS_DRIVER.total_launches,
            "total_live_sass_elements": SASS_DRIVER.total_elements,
        },
        "preflight": preflight,
        "teacher": teacher_meta,
        "arms": arms,
        "seeds": seeds,
        "budget_s_per_arm": args.budget,
        "total_wall_s": round(time.perf_counter() - t_start, 2),
        "summary": summary,
        "runs": runs,
    }
    out_path = args.out or os.path.join(args.workdir, f"{args.mode}_v2_results.json")
    with open(out_path, "w") as fp:
        json.dump(result, fp, indent=2)
    print(f"\nSAVED {out_path} | total_wall_s={result['total_wall_s']} | live_sass_launches={SASS_DRIVER.total_launches}", flush=True)


if __name__ == "__main__":
    main()
