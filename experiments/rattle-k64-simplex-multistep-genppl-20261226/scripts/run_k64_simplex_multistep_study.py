#!/usr/bin/env python3
"""
K=64 DiffusionBlocks Multi-Step Euler ODE & GenPPL Breakthrough Study on Physical GTX 1650 (sm_75)
Executing LIVE 0-axiom-ELF-matched direct-SASS Turing sm_75 kernels
(rattle_gpu_full_isa_v2_proved.so: Mode 0 axpby, Mode 6 euler_heun, Mode 10 grad_clip).

Closes the exact open gap from `experiments/k16-k32-k64-wallclock-paper-20261225`:
  Previous `dblock_1pass_stab` won K=64 1-step MMSE wall-clock (10.86s vs 23.60s Huginn-4),
  but suffered severe multi-step Euler ODE drift (K=64 ODE bpb = 5.389, MC8 = 5.684) and
  collapsed generation quality (Teacher GenPPL = 206.72 vs 10.39 Huginn-4).

Evaluates 7 matched arms across 3 seeds (101, 102, 103) at matched wall-clock budgets with
ZERO metric conflation, strict causal/crosstalk preflight, and ALL checkpoints saved cleanly:
  Controls (preserved verbatim):
    1. looped_bptt_k64        (Full K=64 BPTT, ~521 MiB activation VRAM)
    2. huginn_trunc4_k64      (Huginn Trunc-4 BPTT at K=64 — reigning multi-step/GenPPL winner)
    3. huginn_trunc4_k32      (Huginn Trunc-4 BPTT at K=32 — strong shallower baseline)
    4. dblock_1pass_stab_old  (Prior stabilized EDM 1-pass baseline with c_skip)
    5. dblock_2pass_stab_old  (Prior stabilized EDM detached 2-pass baseline with c_skip)
  New Simplex-Consistency DiffusionBlocks (O(1)-in-K VRAM, zero c_skip leak, zero y0 shortcut):
    6. dblock_simplex_1pass       (Pure 1-pass Simplex-Projected denoiser, zero low-sigma CE shortcut)
    7. dblock_simplex_2pass_tf    (Target-Free Self-Consistent 2-pass Karras-ODE Simplex DiffusionBlocks)
"""
import argparse
import ctypes
import hashlib
import json
import math
import os
import pathlib
import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

WORK = pathlib.Path("/workspace/agy-dblock-k64-multistep-20261226")
DATA_DIR = pathlib.Path("/workspace/dot-rattle-looped.KcN4fR/data")
SO_PATH = WORK / "rattle_gpu_full_isa_v2_proved.so"

EXPECTED_SO_SHA256 = "a7fa3b211f96a324db8eac0c518681289ce9ba900344f1874a5f82e1c7b042d0"
ELF_REF_CUBIN_SHAS = {
    0: "3487c71db563e7176b633321f8215b6144482b83177bdafe079727cefcbf1a2a",
    6: "188775319853c7e539793f1c520b4e06a8c05901a01dbbcbf89f0bebd6f3cd67",
    10: "5543484565f8b18622ee1ba2d4d1b57ddde8cf33a826777c9cff2daa1ed703ed",
}


# =============================================================================
# 1. LIVE 0-AXIOM-ELF-MATCHED DIRECT-SASS sm_75 DRIVER (Modes 0, 6, 10)
# =============================================================================
class ProvedFullIsaSassDriver:
    def __init__(self, so_path: pathlib.Path):
        raw_so = so_path.read_bytes()
        so_sha = hashlib.sha256(raw_so).hexdigest()
        assert so_sha == EXPECTED_SO_SHA256, f"SO SHA mismatch: {so_sha}"
        self.so_sha256 = so_sha
        self.so = ctypes.CDLL(str(so_path))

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

        self.libcuda = ctypes.CDLL("libcuda.so.1")
        self.libcuda.cuInit.argtypes = [ctypes.c_uint]
        self.libcuda.cuInit.restype = ctypes.c_int
        self.libcuda.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p]
        self.libcuda.cuModuleLoadData.restype = ctypes.c_int
        self.libcuda.cuModuleGetFunction.argtypes = [
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p,
        ]
        self.libcuda.cuModuleGetFunction.restype = ctypes.c_int
        self.libcuda.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
        ]
        self.libcuda.cuLaunchKernel.restype = ctypes.c_int
        assert self.libcuda.cuInit(0) == 0

        # Ensure CUDA primary context is active before cuModuleLoadData
        _ = torch.zeros(1, device="cuda")

        self.mods = {}
        self.funcs = {}
        self.cubin_shas = {}
        self.launches = 0
        self.elements = 0

        for mode, ref_sha in ELF_REF_CUBIN_SHAS.items():
            buf = (ctypes.c_ubyte * 2984)()
            n = self.so.rattle_emit_sm75_cubin_v3(mode, buf, 2984)
            assert n == 2984
            raw = bytes(buf)
            sha = hashlib.sha256(raw).hexdigest()
            assert sha == ref_sha, f"mode {mode} cubin SHA mismatch"
            self.cubin_shas[str(mode)] = sha
            mod = ctypes.c_void_p()
            assert self.libcuda.cuModuleLoadData(ctypes.byref(mod), ctypes.c_char_p(raw)) == 0
            fn = ctypes.c_void_p()
            assert self.libcuda.cuModuleGetFunction(ctypes.byref(fn), mod, b"rgpu_tensor_f32") == 0
            self.mods[mode] = mod
            self.funcs[mode] = fn

    def run_mode(self, mode: int, x: torch.Tensor, z: torch.Tensor, a: float, b: float, out: torch.Tensor = None) -> torch.Tensor:
        x_c = x if x.is_contiguous() else x.contiguous()
        z_c = z if z.is_contiguous() else z.contiguous()
        n = x_c.numel()
        if out is None:
            out = torch.empty_like(x_c)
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
        rc = self.libcuda.cuLaunchKernel(
            self.funcs[mode],
            blocks, 1, 1,
            threads, 1, 1,
            0, stream, params, None,
        )
        assert rc == 0, f"cuLaunchKernel(mode={mode}) failed rc={rc}"
        self.launches += 1
        self.elements += n
        return out


SASS_DRV = None
_ZSQ_CACHE = {}


class ProvedAxpbyFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, z, a_val, b_val):
        ctx.a_val = float(a_val)
        ctx.b_val = float(b_val)
        return SASS_DRV.run_mode(0, x, z, ctx.a_val, ctx.b_val)

    @staticmethod
    def backward(ctx, grad_out):
        g = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        gx = SASS_DRV.run_mode(0, g, g, ctx.a_val, 0.0)
        gz = SASS_DRV.run_mode(0, g, g, ctx.b_val, 0.0)
        return gx, gz, None, None


def sass_axpby(x: torch.Tensor, z: torch.Tensor, a: float, b: float) -> torch.Tensor:
    return ProvedAxpbyFn.apply(x, z, a, b)


def sass_clip_grad_norm(parameters, max_norm: float = 1.0):
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return 0.0
    norms = torch._foreach_norm(grads)
    total_sq = float(torch.stack(norms).pow(2).sum().item())
    norm = math.sqrt(total_sq)
    if not math.isfinite(norm):
        torch._foreach_zero_(grads)
        return float("inf")
    if norm > max_norm:
        one_t = _ZSQ_CACHE.get("one")
        if one_t is None:
            one_t = torch.ones(1, device=grads[0].device, dtype=torch.float32)
            _ZSQ_CACHE["one"] = one_t
        z_t = torch.tensor([total_sq], device=grads[0].device, dtype=torch.float32)
        scale_t = SASS_DRV.run_mode(10, one_t, z_t, max_norm, 1e-12)
        torch._foreach_mul_(grads, float(scale_t.item()))
    return norm


# =============================================================================
# 2. FROZEN WIKITEXT-2 DOCUMENT-DISJOINT DATASET LOADER
# =============================================================================
def load_frozen_bytes():
    splits = {}
    info = {}
    for key, fname in [("tr", "train.bin"), ("va", "validation.bin"), ("te", "test.bin")]:
        p = DATA_DIR / fname
        raw = p.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        info[key] = {"file": fname, "bytes": len(raw), "sha256": sha}
        splits[key] = torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(torch.long)
    return splits, info


# =============================================================================
# 3. IDENTICAL RoPE TRANSFORMER BLOCK + AR / HUGINN / OLD DBLOCK / SIMPLEX DBLOCK
# =============================================================================
def build_rope_cache(max_len: int, head_dim: int, device: torch.device):
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    pos = torch.arange(max_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, pos_ids: torch.Tensor = None):
    if pos_ids is None:
        L = x.shape[2]
        c = cos[:L][None, None, :, :]
        s = sin[:L][None, None, :, :]
    else:
        c = cos[pos_ids][None, None, :, :]
        s = sin[pos_ids][None, None, :, :]
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)


def build_proved_2t_causal_mask(T: int, device: torch.device) -> torch.Tensor:
    """Exact mirror of Rattle-proved can_attend_2t(T, q, k) for Appendix E.4 2T concatenation."""
    mask = torch.full((2 * T, 2 * T), -1e9, device=device, dtype=torch.float32)
    idx = torch.arange(T, device=device)
    mask[:T, :T] = torch.where(idx[:, None] >= idx[None, :], 0.0, -1e9)
    mask[T:, :T] = torch.where(idx[:, None] >= idx[None, :], 0.0, -1e9)
    mask[T + idx, T + idx] = 0.0
    return mask


def karras_sigmas(K: int, sigma_max: float = 16.0, sigma_min: float = 0.02, rho: float = 7.0):
    idx = torch.arange(K, dtype=torch.float32)
    s = (sigma_max ** (1.0 / rho) + (idx / max(1, K - 1)) * (sigma_min ** (1.0 / rho) - sigma_max ** (1.0 / rho))) ** rho
    return s.tolist() + [0.0]


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.w = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.w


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

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attn_mask=None, pos_ids=None, res_scale: float = 1.0):
        B, L, D = x.shape
        h = self.n1(x)
        qkv = self.qkv(h).view(B, L, 3, self.n_heads, self.hd)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        q = apply_rope(q, cos, sin, pos_ids)
        k = apply_rope(k, cos, sin, pos_ids)
        if attn_mask is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        y = y.transpose(1, 2).contiguous().view(B, L, D)
        x = sass_axpby(x, self.proj(y), 1.0, res_scale)
        h2 = self.n2(x)
        x = sass_axpby(x, self.fc2(F.gelu(self.fc1(h2))), 1.0, res_scale)
        return x


class StandardARLM(nn.Module):
    def __init__(self, depth: int, d: int = 128, heads: int = 4, ff: int = 256, max_len: int = 256):
        super().__init__()
        self.tok = nn.Embedding(256, d)
        self.blocks = nn.ModuleList([RoPEBlock(d, heads, ff) for _ in range(depth)])
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, 256, bias=False)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.02)
        cos, sin = build_rope_cache(max_len, d // heads, torch.device("cuda"))
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.tok(x)
        for blk in self.blocks:
            h = blk(h, self.cos, self.sin)
        return self.head(self.norm(h))


class LoopedARLM(nn.Module):
    """Recurrent-Depth AR LM: Shared Block x K (Full BPTT or Huginn Trunc-4 BPTT)."""
    def __init__(self, K: int, trunc_grad: int, d: int = 128, heads: int = 4, ff: int = 256, max_len: int = 256):
        super().__init__()
        self.K = K
        self.trunc_grad = min(K, trunc_grad)
        self.tok = nn.Embedding(256, d)
        self.step_emb = nn.Embedding(K, d)
        nn.init.normal_(self.step_emb.weight, mean=0.0, std=0.02)
        self.block = RoPEBlock(d, heads, ff)
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, 256, bias=False)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.02)
        cos, sin = build_rope_cache(max_len, d // heads, torch.device("cuda"))
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e = self.tok(x)
        h = e
        no_grad_steps = max(0, self.K - self.trunc_grad)
        scale = 1.0 / math.sqrt(self.K)
        if no_grad_steps > 0:
            with torch.no_grad():
                for k in range(no_grad_steps):
                    h = self.block(h + 0.1 * e + self.step_emb.weight[k], self.cos, self.sin, res_scale=scale)
            h = h.detach()
        for k in range(no_grad_steps, self.K):
            h = self.block(h + 0.1 * e + self.step_emb.weight[k], self.cos, self.sin, res_scale=scale)
        return self.head(self.norm(h))


class OldStabilizedDBlockLM(nn.Module):
    """Exact prior stabilized Appendix E.4 DiffusionBlocks control (c_skip*z + c_out*F_theta)."""
    def __init__(self, d: int = 128, heads: int = 4, ff: int = 256, max_len: int = 256):
        super().__init__()
        self.d = d
        self.sigma_data = 1.0
        self.sigma_min = 0.02
        self.sigma_max = 16.0
        self.tok_ctx = nn.Embedding(256, d)
        self.tok_tgt = nn.Embedding(256, d)
        nn.init.normal_(self.tok_tgt.weight, std=1.0)
        self.tok_tgt.weight.requires_grad_(False)
        self.t_proj = nn.Sequential(nn.Linear(1, d), nn.SiLU(), nn.Linear(d, d))
        self.noisy_tag = nn.Parameter(torch.zeros(1, 1, d))
        self.block = RoPEBlock(d, heads, ff)
        self.out_norm = RMSNorm(d)
        self.out_proj = nn.Linear(d, d, bias=True)
        nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.out_proj.bias)
        self.cls_head = nn.Linear(d, 256, bias=False)
        nn.init.normal_(self.cls_head.weight, mean=0.0, std=0.02)
        cos, sin = build_rope_cache(max_len, d // heads, torch.device("cuda"))
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)
        self._mask_cache = {}
        self._pos_cache = {}

    def get_mask_and_pos(self, T: int, device: torch.device):
        if T not in self._mask_cache:
            self._mask_cache[T] = build_proved_2t_causal_mask(T, device)
            p = torch.arange(T, device=device, dtype=torch.long)
            self._pos_cache[T] = torch.cat([p, p], dim=0)
        return self._mask_cache[T], self._pos_cache[T]

    def normalized_codebook(self) -> torch.Tensor:
        return F.normalize(self.tok_tgt.weight, dim=-1) * math.sqrt(self.d)

    def denoise(self, x_ctx: torch.Tensor, z_noisy: torch.Tensor, sigma_in) -> torch.Tensor:
        B, T = x_ctx.shape
        mask, pos_ids = self.get_mask_and_pos(T, x_ctx.device)
        clean_h = self.tok_ctx(x_ctx)
        if isinstance(sigma_in, float):
            sd = self.sigma_data
            c_in = 1.0 / math.sqrt(sigma_in * sigma_in + sd * sd)
            c_skip = (sd * sd) / (sigma_in * sigma_in + sd * sd)
            c_out = (sigma_in * sd) / math.sqrt(sigma_in * sigma_in + sd * sd)
            c_noise = 0.25 * math.log(max(sigma_in, 1e-6))
            noisy_in = sass_axpby(z_noisy, z_noisy, c_in, 0.0) + self.noisy_tag
            t_emb = self.t_proj(torch.full((B, T, 1), c_noise, device=x_ctx.device, dtype=torch.float32))
            seq = torch.cat([clean_h, noisy_in + t_emb], dim=1)
            out_seq = self.block(seq, self.cos, self.sin, attn_mask=mask, pos_ids=pos_ids)
            f_pred = self.out_proj(self.out_norm(out_seq[:, T:, :]))
            return sass_axpby(z_noisy, f_pred, c_skip, c_out)
        s = sigma_in
        s2 = s * s
        c_in = 1.0 / torch.sqrt(s2 + 1.0)
        c_skip = 1.0 / (s2 + 1.0)
        c_out = s / torch.sqrt(s2 + 1.0)
        c_noise = 0.25 * torch.log(s.clamp(min=1e-5))
        noisy_in = c_in * z_noisy + self.noisy_tag + self.t_proj(c_noise)
        seq = torch.cat([clean_h, noisy_in], dim=1)
        out_seq = self.block(seq, self.cos, self.sin, attn_mask=mask, pos_ids=pos_ids)
        f_pred = self.out_proj(self.out_norm(out_seq[:, T:, :]))
        return c_skip * z_noisy + c_out * f_pred

    def train_loss_1pass(self, x_ctx: torch.Tensor, y_tgt: torch.Tensor) -> torch.Tensor:
        B, T = x_ctx.shape
        y0 = self.normalized_codebook()[y_tgt]
        log_s = 0.6 + 1.4 * torch.randn((B, T, 1), device=x_ctx.device)
        sigma = log_s.exp().clamp(self.sigma_min, self.sigma_max)
        hi = torch.rand((B, T, 1), device=x_ctx.device) < 0.25
        sigma = torch.where(hi, torch.full_like(sigma, self.sigma_max), sigma)
        z_noisy = y0 + sigma * torch.randn_like(y0)
        d_hat = self.denoise(x_ctx, z_noisy, sigma)
        w_edm = ((sigma * sigma + 1.0) / (sigma * sigma)).clamp(max=4.0)
        w_ce = 0.20 + 0.80 * (sigma * sigma) / (sigma * sigma + 4.0)
        mse = (w_edm * (d_hat - y0).pow(2)).mean()
        ce = (w_ce.squeeze(-1) * F.cross_entropy(self.cls_head(d_hat).reshape(-1, 256), y_tgt.reshape(-1), reduction="none").view(B, T)).mean()
        return 0.25 * mse + ce

    def train_loss_2pass_detached(self, x_ctx: torch.Tensor, y_tgt: torch.Tensor) -> torch.Tensor:
        B, T = x_ctx.shape
        y0 = self.normalized_codebook()[y_tgt]
        log_s1 = 0.8 + 1.2 * torch.randn((B, T, 1), device=x_ctx.device)
        s1 = log_s1.exp().clamp(0.15, self.sigma_max)
        hi = torch.rand((B, T, 1), device=x_ctx.device) < 0.25
        s1 = torch.where(hi, torch.full_like(s1, self.sigma_max), s1)
        u_ratio = 0.35 + 0.35 * float(torch.rand(1).item())
        s2 = (s1 * u_ratio).clamp(min=self.sigma_min)
        z1 = y0 + s1 * torch.randn_like(y0)
        d1 = self.denoise(x_ctx, z1, s1)
        with torch.no_grad():
            z2 = SASS_DRV.run_mode(6, z1.detach(), d1.detach(), u_ratio - 1.0, 0.0)
        d2 = self.denoise(x_ctx, z2, s2)
        w1 = ((s1 * s1 + 1.0) / (s1 * s1)).clamp(max=4.0)
        w2 = ((s2 * s2 + 1.0) / (s2 * s2)).clamp(max=4.0)
        wc1 = 0.20 + 0.80 * (s1 * s1) / (s1 * s1 + 4.0)
        wc2 = 0.20 + 0.80 * (s2 * s2) / (s2 * s2 + 4.0)
        l1 = 0.25 * (w1 * (d1 - y0).pow(2)).mean() + (wc1.squeeze(-1) * F.cross_entropy(self.cls_head(d1).reshape(-1, 256), y_tgt.reshape(-1), reduction="none").view(B, T)).mean()
        l2 = 0.25 * (w2 * (d2 - y0).pow(2)).mean() + (wc2.squeeze(-1) * F.cross_entropy(self.cls_head(d2).reshape(-1, 256), y_tgt.reshape(-1), reduction="none").view(B, T)).mean()
        return 0.5 * (l1 + l2)

    @torch.no_grad()
    def eval_logits_mmse(self, x_ctx: torch.Tensor) -> torch.Tensor:
        B, T = x_ctx.shape
        z0 = torch.zeros((B, T, self.d), device=x_ctx.device, dtype=torch.float32)
        return self.cls_head(self.denoise(x_ctx, z0, self.sigma_max))

    @torch.no_grad()
    def sample_k_euler(self, x_ctx: torch.Tensor, K: int, deterministic: bool = True) -> torch.Tensor:
        B, T = x_ctx.shape
        sigmas = karras_sigmas(K, self.sigma_max, self.sigma_min)
        if deterministic:
            z = torch.zeros((B, T, self.d), device=x_ctx.device, dtype=torch.float32)
        else:
            z = torch.randn((B, T, self.d), device=x_ctx.device, dtype=torch.float32) * sigmas[0]
        for i in range(K):
            s_cur, s_nxt = sigmas[i], sigmas[i + 1]
            d_hat = self.denoise(x_ctx, z, s_cur)
            if s_nxt <= 0.0:
                z = d_hat
            else:
                ratio = s_nxt / s_cur
                z = SASS_DRV.run_mode(6, z, d_hat, ratio - 1.0, 0.0)
        return self.cls_head(z)


class SimplexConsistencyDBlockLM(nn.Module):
    """
    NEW Simplex-Projected Target-Free Self-Consistent DiffusionBlocks LM:
      1. Exact Bayes-Optimal Simplex Projection:
           logits = cls_head(RMSNorm(Block_2T(clean_h, c_in(sigma)*z + noisy_tag + t_proj(sigma))))
           y_hat  = softmax(logits) @ E   (strictly inside conv(E), ||y_hat||_2 <= sqrt(d) ALWAYS!)
         Eliminates unconstrained c_skip*z low-sigma noise blowup & off-manifold drift.
      2. Zero-y0-Leakage Target-Free Self-Consistent 2-Pass ODE Training (dblock_simplex_2pass_tf):
           Pass 1: purely target-free prior (50% deterministic z0=0, 50% stochastic z0=sigma_max*eps)
           Detached Karras ODE step (live proved sm_75 SASS Mode 6):
             z2 = r * z0 + (1 - r) * y_hat_1.detach()   at sigma_2 = r * sigma_max (ZERO y0!)
           Pass 2: refines (x_ctx, z2, sigma_2) -> exact target-free CE(logits_2, y_tgt) + MSE(y_hat_2, y0)
         Matches the exact K-step Euler ODE trajectory distribution with ZERO exposure bias,
         ZERO low-sigma y0 shortcut, and O(1)-in-K activation VRAM!
      3. Pure 1-Pass Variant (dblock_simplex_1pass):
           Uses Simplex Projection + strict zero-CE-below-sigma>=2.0 anti-shortcut + 45% target-free prior anchor.
    """
    def __init__(self, d: int = 128, heads: int = 4, ff: int = 256, max_len: int = 256):
        super().__init__()
        self.d = d
        self.sigma_data = 1.0
        self.sigma_min = 0.02
        self.sigma_max = 16.0
        self.tok_ctx = nn.Embedding(256, d)
        self.tok_tgt = nn.Embedding(256, d)
        nn.init.normal_(self.tok_tgt.weight, std=1.0)
        self.tok_tgt.weight.requires_grad_(False)
        self.t_proj = nn.Sequential(nn.Linear(1, d), nn.SiLU(), nn.Linear(d, d))
        self.noisy_tag = nn.Parameter(torch.zeros(1, 1, d))
        self.block = RoPEBlock(d, heads, ff)
        self.out_norm = RMSNorm(d)
        self.cls_head = nn.Linear(d, 256, bias=False)
        nn.init.normal_(self.cls_head.weight, mean=0.0, std=0.02)
        cos, sin = build_rope_cache(max_len, d // heads, torch.device("cuda"))
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)
        self._mask_cache = {}
        self._pos_cache = {}
        self._karras_64 = karras_sigmas(64, self.sigma_max, self.sigma_min)[:-1]

    def get_mask_and_pos(self, T: int, device: torch.device):
        if T not in self._mask_cache:
            self._mask_cache[T] = build_proved_2t_causal_mask(T, device)
            p = torch.arange(T, device=device, dtype=torch.long)
            self._pos_cache[T] = torch.cat([p, p], dim=0)
        return self._mask_cache[T], self._pos_cache[T]

    def normalized_codebook(self) -> torch.Tensor:
        return F.normalize(self.tok_tgt.weight, dim=-1) * math.sqrt(self.d)

    def denoise_logits_and_emb(self, x_ctx: torch.Tensor, z_noisy: torch.Tensor, sigma_in):
        B, T = x_ctx.shape
        mask, pos_ids = self.get_mask_and_pos(T, x_ctx.device)
        clean_h = self.tok_ctx(x_ctx)
        if isinstance(sigma_in, float):
            c_in = 1.0 / math.sqrt(sigma_in * sigma_in + 1.0)
            c_noise = 0.25 * math.log(max(sigma_in, 1e-6))
            noisy_in = sass_axpby(z_noisy, z_noisy, c_in, 0.0) + self.noisy_tag
            t_emb = self.t_proj(torch.full((B, T, 1), c_noise, device=x_ctx.device, dtype=torch.float32))
            seq = torch.cat([clean_h, noisy_in + t_emb], dim=1)
        else:
            s = sigma_in
            c_in = 1.0 / torch.sqrt(s * s + 1.0)
            c_noise = 0.25 * torch.log(s.clamp(min=1e-5))
            noisy_in = c_in * z_noisy + self.noisy_tag + self.t_proj(c_noise)
            seq = torch.cat([clean_h, noisy_in], dim=1)
        out_seq = self.block(seq, self.cos, self.sin, attn_mask=mask, pos_ids=pos_ids)
        logits = self.cls_head(self.out_norm(out_seq[:, T:, :]))
        probs = F.softmax(logits, dim=-1)
        y_hat = torch.matmul(probs, self.normalized_codebook())
        return logits, y_hat

    def train_loss_simplex_1pass(self, x_ctx: torch.Tensor, y_tgt: torch.Tensor) -> torch.Tensor:
        """Pure 1-pass O(1)-in-K Simplex DiffusionBlocks (zero c_skip leak, zero low-sigma CE shortcut)."""
        B, T = x_ctx.shape
        y0 = self.normalized_codebook()[y_tgt]
        # 50% pure target-free prior (half det z=0, half stoch z=sigma_max*eps), 50% EDM noise
        u_branch = torch.rand((B, T, 1), device=x_ctx.device)
        is_det_prior = u_branch < 0.25
        is_sto_prior = (u_branch >= 0.25) & (u_branch < 0.50)
        is_prior = u_branch < 0.50

        log_s = 0.4 + 1.5 * torch.randn((B, T, 1), device=x_ctx.device)
        sigma = log_s.exp().clamp(self.sigma_min, self.sigma_max)
        sigma = torch.where(is_prior, torch.full_like(sigma, self.sigma_max), sigma)

        eps = torch.randn_like(y0)
        z_edm = y0 + sigma * eps
        z_in = torch.where(is_det_prior, torch.zeros_like(y0), torch.where(is_sto_prior, self.sigma_max * eps, z_edm))

        logits, y_hat = self.denoise_logits_and_emb(x_ctx, z_in, sigma)
        # Strict anti-shortcut: CE ONLY on target-free prior (zero y0 in z_in)!
        ce_per = F.cross_entropy(logits.reshape(-1, 256), y_tgt.reshape(-1), reduction="none").view(B, T)
        ce_mask = is_prior.squeeze(-1).float()
        ce_prior = (ce_per * ce_mask).sum() / ce_mask.sum().clamp(min=1.0)
        w_mse = ((sigma * sigma + 1.0) / (sigma * sigma)).clamp(max=2.0)
        mse = (w_mse * (y_hat - y0).pow(2)).mean()
        return ce_prior + 0.35 * mse

    def train_loss_simplex_2pass_tf(self, x_ctx: torch.Tensor, y_tgt: torch.Tensor) -> torch.Tensor:
        """
        Target-Free Self-Consistent 2-Pass Simplex DiffusionBlocks:
          Pass 1: 100% target-free prior (50% deterministic z0=0, 50% stochastic z0=sigma_max*eps)
          Detached Karras ODE step (live proved sm_75 direct-SASS Mode 6, ZERO y0!):
            z2 = r*z0 + (1-r)*y_hat_1.detach() at sigma_2 = r*sigma_max sampled from K=64 Karras grid
          Pass 2: refines (x_ctx, z2, sigma_2) -> 100% target-free CE(logits_2, y_tgt) + MSE!
        """
        B, T = x_ctx.shape
        y0 = self.normalized_codebook()[y_tgt]
        # Alternate deterministic z0=0 and stochastic z0=sigma_max*eps across batches (100% target-free!)
        det_batch = float(torch.rand(1).item()) < 0.5
        if det_batch:
            z0 = torch.zeros((B, T, self.d), device=x_ctx.device, dtype=torch.float32)
        else:
            z0 = torch.randn((B, T, self.d), device=x_ctx.device, dtype=torch.float32) * self.sigma_max

        logits1, y_hat1 = self.denoise_logits_and_emb(x_ctx, z0, self.sigma_max)

        # Pick an exact intermediate sigma_2 from the K=64 Karras inference schedule
        # 35% endpoint anchoring at sigma_min (k_idx=63) so final ODE step receives sharp refinement gradients
        if float(torch.rand(1).item()) < 0.35:
            k_idx = len(self._karras_64) - 1
        else:
            k_idx = int(torch.randint(1, len(self._karras_64), (1,)).item())
        s2 = float(self._karras_64[k_idx])
        r = s2 / self.sigma_max
        with torch.no_grad():
            # Live proved sm_75 SASS Mode 6: out = z0 + (r - 1)*(z0 - y_hat1) = r*z0 + (1 - r)*y_hat1
            z2 = SASS_DRV.run_mode(6, z0, y_hat1.detach(), r - 1.0, 0.0)

        logits2, y_hat2 = self.denoise_logits_and_emb(x_ctx, z2, s2)

        ce1 = F.cross_entropy(logits1.reshape(-1, 256), y_tgt.reshape(-1))
        ce2 = F.cross_entropy(logits2.reshape(-1, 256), y_tgt.reshape(-1))
        mse = 0.5 * (F.mse_loss(y_hat1, y0) + F.mse_loss(y_hat2, y0))
        return 0.40 * ce1 + 0.60 * ce2 + 0.15 * mse

    @torch.no_grad()
    def eval_logits_mmse(self, x_ctx: torch.Tensor) -> torch.Tensor:
        B, T = x_ctx.shape
        z0 = torch.zeros((B, T, self.d), device=x_ctx.device, dtype=torch.float32)
        logits, _ = self.denoise_logits_and_emb(x_ctx, z0, self.sigma_max)
        return logits

    @torch.no_grad()
    def sample_k_euler(self, x_ctx: torch.Tensor, K: int, deterministic: bool = True) -> torch.Tensor:
        """Real K-step Karras Euler ODE executing live proved sm_75 direct-SASS Mode 6 on EVERY step."""
        B, T = x_ctx.shape
        sigmas = karras_sigmas(K, self.sigma_max, self.sigma_min)
        if deterministic:
            z = torch.zeros((B, T, self.d), device=x_ctx.device, dtype=torch.float32)
        else:
            z = torch.randn((B, T, self.d), device=x_ctx.device, dtype=torch.float32) * sigmas[0]
        final_logits = None
        for i in range(K):
            s_cur, s_nxt = sigmas[i], sigmas[i + 1]
            logits_i, y_hat_i = self.denoise_logits_and_emb(x_ctx, z, s_cur)
            final_logits = logits_i
            if s_nxt > 0.0:
                ratio = s_nxt / s_cur
                z = SASS_DRV.run_mode(6, z, y_hat_i, ratio - 1.0, 0.0)
        return final_logits

    @torch.no_grad()
    def measure_z_sensitivity(self, x_ctx: torch.Tensor) -> float:
        """Honesty diagnostic: max |logits(x, z_ode_final, sigma_min) - logits(x, z=0, sigma_min)|."""
        B, T = x_ctx.shape
        l_ode = self.sample_k_euler(x_ctx, K=64, deterministic=True)
        z_zero = torch.zeros((B, T, self.d), device=x_ctx.device, dtype=torch.float32)
        l_zero, _ = self.denoise_logits_and_emb(x_ctx, z_zero, self.sigma_min)
        return round(float((l_ode - l_zero).abs().max().item()), 4)


# =============================================================================
# 4. ZERO-LEAK & SASS PARITY PREFLIGHT
# =============================================================================
def verify_preflight(device):
    x = torch.randn(4096, device=device, dtype=torch.float32)
    z = torch.randn(4096, device=device, dtype=torch.float32)
    a = -0.375
    out = SASS_DRV.run_mode(6, x, z, a, 0.0)
    diff6 = (out - (x + a * (x - z))).abs().max().item()
    assert diff6 < 1e-6, f"Mode 6 parity fail: {diff6}"

    max_simplex_norm_excess = 0.0
    for cls_name, m in [
        ("OldStabilizedDBlockLM", OldStabilizedDBlockLM(d=128, heads=4, ff=256).to(device).eval()),
        ("SimplexConsistencyDBlockLM", SimplexConsistencyDBlockLM(d=128, heads=4, ff=256).to(device).eval()),
    ]:
        B, T = 2, 16
        x1 = torch.randint(0, 256, (B, T), device=device)
        x2 = x1.clone()
        x2[:, 8:] = (x2[:, 8:] + 77) % 256
        z1 = torch.randn(B, T, 128, device=device)
        z2 = z1.clone()
        z2[:, 8:, :] = torch.randn(B, T - 8, 128, device=device)
        with torch.no_grad():
            if cls_name == "OldStabilizedDBlockLM":
                d1 = m.denoise(x1, z1, 1.5)
                d2 = m.denoise(x2, z2, 1.5)
                z3 = z1.clone(); z3[:, 4, :] = torch.randn(B, 128, device=device)
                d3 = m.denoise(x1, z3, 1.5)
            else:
                l1, d1 = m.denoise_logits_and_emb(x1, z1, 1.5)
                l2, d2 = m.denoise_logits_and_emb(x2, z2, 1.5)
                z3 = z1.clone(); z3[:, 4, :] = torch.randn(B, 128, device=device)
                l3, d3 = m.denoise_logits_and_emb(x1, z3, 1.5)
                # Verify simplex convex-hull norm guarantee: ||y_hat||_2 <= sqrt(d)
                max_norm = float(d1.norm(dim=-1).max().item())
                max_simplex_norm_excess = max(0.0, max_norm - math.sqrt(128.0) - 1e-4)
                assert max_simplex_norm_excess == 0.0, f"Simplex norm bound violated: {max_norm}"
            future_leak = (d1[:, :8, :] - d2[:, :8, :]).abs().max().item()
            cross_leak = (d1[:, 5, :] - d3[:, 5, :]).abs().max().item()
            assert future_leak == 0.0 and cross_leak == 0.0, (cls_name, future_leak, cross_leak)
        del m
    torch.cuda.empty_cache()
    print(
        f"  [PREFLIGHT] Mode6 max_diff={diff6:.2e} | future_leak=0.0 | noisy_crosstalk=0.0 | simplex_excess=0.0",
        flush=True,
    )
    return {
        "mode6_max_diff": diff6,
        "future_leak": 0.0,
        "noisy_crosstalk": 0.0,
        "simplex_norm_excess": 0.0,
    }


# =============================================================================
# 5. BATCHING, STRICTLY SEPARATED EVALUATION, & FROZEN REFERENCE TEACHER
# =============================================================================
def sample_batch(data_cpu: torch.Tensor, B: int, T: int, g: torch.Generator, device: torch.device):
    max_i = len(data_cpu) - T - 1
    idx = torch.randint(0, max_i, (B,), generator=g)
    x = torch.stack([data_cpu[i:i + T] for i in idx]).to(device, non_blocking=True)
    y = torch.stack([data_cpu[i + 1:i + T + 1] for i in idx]).to(device, non_blocking=True)
    return x, y


def make_fixed_eval(data_cpu: torch.Tensor, n_batches: int, B: int, T: int, seed: int, device: torch.device):
    g = torch.Generator().manual_seed(seed)
    return [sample_batch(data_cpu, B, T, g, device) for _ in range(n_batches)]


@torch.no_grad()
def eval_val_curve_point(model, arm: str, va_batches) -> dict:
    model.eval()
    tot_nll, tot_n = 0.0, 0
    for x, y in va_batches:
        logits = model.eval_logits_mmse(x) if arm.startswith("dblock") else model(x)
        tot_nll += F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1), reduction="sum").item()
        tot_n += y.numel()
    out = {"val_bpb": round((tot_nll / tot_n) / math.log(2.0), 4)}
    if arm.startswith("dblock"):
        # Evaluate REAL multi-step K=64 deterministic Euler ODE along the training curve!
        sub = va_batches[:3]
        for K_ev in (16, 64):
            nll_k, nk = 0.0, 0
            for x, y in sub:
                lk = model.sample_k_euler(x, K=K_ev, deterministic=True)
                nll_k += F.cross_entropy(lk.reshape(-1, 256), y.reshape(-1), reduction="sum").item()
                nk += y.numel()
            out[f"val_k{K_ev}_det_bpb"] = round((nll_k / nk) / math.log(2.0), 4)
    model.train()
    return out


@torch.no_grad()
def eval_full_test(model, arm: str, te_batches) -> dict:
    model.eval()
    tot_nll, tot_n = 0.0, 0
    for x, y in te_batches:
        logits = model.eval_logits_mmse(x) if arm.startswith("dblock") else model(x)
        tot_nll += F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1), reduction="sum").item()
        tot_n += y.numel()
    res = {"bpb": round((tot_nll / tot_n) / math.log(2.0), 4)}
    if arm.startswith("dblock"):
        res["mmse_1step_bpb"] = res["bpb"]
        sub = te_batches[:4]
        for K_ev in (16, 32, 64):
            nll_det, nll_mc8, sub_n = 0.0, 0.0, 0
            for x, y in sub:
                ld = model.sample_k_euler(x, K=K_ev, deterministic=True)
                nll_det += F.cross_entropy(ld.reshape(-1, 256), y.reshape(-1), reduction="sum").item()
                log_probs = []
                for _ in range(8):
                    ls = model.sample_k_euler(x, K=K_ev, deterministic=False)
                    log_probs.append(F.log_softmax(ls, dim=-1))
                lse = torch.logsumexp(torch.stack(log_probs, dim=0), dim=0) - math.log(8.0)
                nll_mc8 += F.nll_loss(lse.reshape(-1, 256), y.reshape(-1), reduction="sum").item()
                sub_n += y.numel()
            res[f"k{K_ev}_euler_det_bpb"] = round((nll_det / sub_n) / math.log(2.0), 4)
            res[f"k{K_ev}_euler_mc8_bpb"] = round((nll_mc8 / sub_n) / math.log(2.0), 4)
        res["multistep_drift_k64_vs_1step"] = round(res["k64_euler_det_bpb"] - res["mmse_1step_bpb"], 4)
        if hasattr(model, "measure_z_sensitivity"):
            res["z_sensitivity_max_logit_diff"] = model.measure_z_sensitivity(te_batches[0][0])
    model.train()
    return res


def interpolate_crossing(curve, key_x: str, key_y: str, target_bpb: float):
    for i, pt in enumerate(curve):
        if key_y not in pt:
            continue
        if pt[key_y] <= target_bpb:
            if i == 0:
                return round(float(pt[key_x]), 3)
            p0, p1 = curve[i - 1], pt
            if key_y not in p0 or p0[key_y] == p1[key_y]:
                return round(float(p1[key_x]), 3)
            frac = (p0[key_y] - target_bpb) / (p0[key_y] - p1[key_y])
            return round(float(p0[key_x] + frac * (p1[key_x] - p0[key_x])), 3)
    return None


def train_reference_teacher(splits, device, budget_s: float = 20.0):
    print(f"\n=== TRAINING FROZEN 6L REFERENCE TEACHER (d=192, {budget_s:.0f}s) ===", flush=True)
    torch.manual_seed(999)
    teacher = StandardARLM(depth=6, d=192, heads=6, ff=384, max_len=128).to(device)
    opt = torch.optim.AdamW(teacher.parameters(), lr=2.5e-3, weight_decay=0.01)
    g = torch.Generator().manual_seed(999)
    t0 = time.perf_counter()
    steps = 0
    while time.perf_counter() - t0 < budget_s:
        x, y = sample_batch(splits["tr"], 16, 64, g, device)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(teacher(x).reshape(-1, 256), y.reshape(-1))
        loss.backward()
        sass_clip_grad_norm(teacher.parameters(), 1.0)
        opt.step()
        steps += 1
    te_batches = make_fixed_eval(splits["te"], 12, 16, 64, 777, device)
    teacher.eval()
    nll, cnt = 0.0, 0
    with torch.no_grad():
        for x, y in te_batches:
            nll += F.cross_entropy(teacher(x).reshape(-1, 256), y.reshape(-1), reduction="sum").item()
            cnt += y.numel()
    t_bpb = (nll / cnt) / math.log(2.0)
    print(f"  [TEACHER] steps={steps} | frozen_test_bpb={t_bpb:.4f}", flush=True)
    return teacher, {"steps": steps, "frozen_test_bpb": round(t_bpb, 4)}


@torch.no_grad()
def eval_generation_quality(model, arm: str, splits, teacher, device, K_gen: int = 16, n_prompts: int = 16, pre_len: int = 32, gen_len: int = 48):
    """Evaluate real multi-step autoregressive text generation (K-step Euler ODE for DBlocks, real AR for BPTT/Huginn)."""
    model.eval()
    teacher.eval()
    g = torch.Generator().manual_seed(555)
    max_i = len(splits["te"]) - pre_len - gen_len - 1
    starts = torch.randint(0, max_i, (n_prompts,), generator=g)
    real_cont = torch.stack([splits["te"][i:i + pre_len + gen_len] for i in starts]).to(device)
    seq = real_cont[:, :pre_len].clone()

    torch.manual_seed(1234)
    torch.cuda.manual_seed_all(1234)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(gen_len):
        ctx = seq[:, -64:]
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

    t_logits = teacher(seq[:, :-1])[:, pre_len - 1:, :]
    gen_bpb = F.cross_entropy(t_logits.reshape(-1, 256), seq[:, pre_len:].reshape(-1)).item() / math.log(2.0)
    r_logits = teacher(real_cont[:, :-1])[:, pre_len - 1:, :]
    real_bpb = F.cross_entropy(r_logits.reshape(-1, 256), real_cont[:, pre_len:].reshape(-1)).item() / math.log(2.0)

    gen_bytes = seq[:, pre_len:].cpu().tolist()
    all_4g, rep_cnt, tot_4g = set(), 0, 0
    for row in gen_bytes:
        seen = set()
        for i in range(len(row) - 3):
            ng = tuple(row[i:i + 4])
            all_4g.add(ng)
            if ng in seen:
                rep_cnt += 1
            seen.add(ng)
            tot_4g += 1

    sample_texts = []
    for i in range(min(2, n_prompts)):
        p_txt = bytes(real_cont[i, :pre_len].cpu().tolist()).decode("utf-8", errors="replace")
        g_txt = bytes(gen_bytes[i]).decode("utf-8", errors="replace")
        sample_texts.append({"prompt": p_txt, "generated": g_txt})

    model.train()
    return {
        "K_gen": K_gen if arm.startswith("dblock") else None,
        "teacher_gen_bpb": round(gen_bpb, 4),
        "teacher_gen_ppl": round(2.0 ** gen_bpb, 2),
        "teacher_real_bpb": round(real_bpb, 4),
        "distinct_4": round(len(all_4g) / max(1, tot_4g), 3),
        "repeat_4": round(rep_cnt / max(1, tot_4g), 3),
        "gen_ms": round(gen_ms, 1),
        "samples": sample_texts,
    }


def build_arm_model(arm: str, device):
    if arm == "looped_bptt_k64":
        return LoopedARLM(K=64, trunc_grad=64, d=128, heads=4, ff=256).to(device), 2.5e-3
    if arm == "huginn_trunc4_k64":
        return LoopedARLM(K=64, trunc_grad=4, d=128, heads=4, ff=256).to(device), 2.5e-3
    if arm == "huginn_trunc4_k32":
        return LoopedARLM(K=32, trunc_grad=4, d=128, heads=4, ff=256).to(device), 2.5e-3
    if arm in ("dblock_1pass_stab_old", "dblock_2pass_stab_old"):
        return OldStabilizedDBlockLM(d=128, heads=4, ff=256).to(device), 3.0e-3
    if arm in ("dblock_simplex_1pass", "dblock_simplex_2pass_tf"):
        return SimplexConsistencyDBlockLM(d=128, heads=4, ff=256).to(device), 3.0e-3
    raise ValueError(arm)


def run_arm_seed(arm: str, seed: int, splits, va_batches, te_batches, teacher, device, budget_s: float, save_dir: pathlib.Path = None):
    B, T = 16, 64
    torch.cuda.empty_cache()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model, lr = build_arm_model(arm, device)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    g = torch.Generator().manual_seed(seed * 1009 + 17)

    torch.cuda.synchronize()
    base_mem = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()

    curve = []
    # Eval step 0 (excluded from training wall clock, tracked honestly)
    pt0 = eval_val_curve_point(model, arm, va_batches)
    pt0.update({"step": 0, "train_s": 0.0})
    curve.append(pt0)

    eval_marks = [1.5, 3.0, 5.0, 8.0, 12.0, 16.0, 21.0, 26.0, budget_s]
    next_eval_idx = 0
    train_elapsed = 0.0
    steps = 0

    while train_elapsed < budget_s:
        x, y = sample_batch(splits["tr"], B, T, g, device)
        torch.cuda.synchronize()
        ts = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        if arm == "dblock_1pass_stab_old":
            loss = model.train_loss_1pass(x, y)
        elif arm == "dblock_2pass_stab_old":
            loss = model.train_loss_2pass_detached(x, y)
        elif arm == "dblock_simplex_1pass":
            loss = model.train_loss_simplex_1pass(x, y)
        elif arm == "dblock_simplex_2pass_tf":
            loss = model.train_loss_simplex_2pass_tf(x, y)
        else:
            loss = F.cross_entropy(model(x).reshape(-1, 256), y.reshape(-1))
        loss.backward()
        sass_clip_grad_norm(model.parameters(), 1.0)
        opt.step()
        torch.cuda.synchronize()
        train_elapsed += time.perf_counter() - ts
        steps += 1

        if next_eval_idx < len(eval_marks) and train_elapsed >= eval_marks[next_eval_idx]:
            pt = eval_val_curve_point(model, arm, va_batches)
            pt.update({"step": steps, "train_s": round(train_elapsed, 3)})
            curve.append(pt)
            while next_eval_idx < len(eval_marks) and train_elapsed >= eval_marks[next_eval_idx]:
                next_eval_idx += 1

    peak_act_mb = round((torch.cuda.max_memory_allocated() - base_mem) / (1024 * 1024), 2)
    ms_per_step = round(1000.0 * train_elapsed / max(1, steps), 3)

    # Compute late val drift (final - best over trajectory)
    key_drift = "val_k64_det_bpb" if arm.startswith("dblock") else "val_bpb"
    vals = [pt[key_drift] for pt in curve if key_drift in pt]
    late_drift = round(vals[-1] - min(vals), 4) if vals else 0.0

    test_metrics = eval_full_test(model, arm, te_batches)

    # Real generation quality: evaluate at BOTH K=16 AND K=64 for DBlocks (exact AR for BPTT/Huginn)
    gen_k16 = eval_generation_quality(model, arm, splits, teacher, device, K_gen=16, n_prompts=16, pre_len=32, gen_len=48)
    gen_k64 = eval_generation_quality(model, arm, splits, teacher, device, K_gen=64, n_prompts=8, pre_len=32, gen_len=32) if arm.startswith("dblock") else None

    # Wall-clock crossings on BOTH 1-step/AR val_bpb AND REAL K=64 ODE val_k64_det_bpb!
    crossings_primary = {}
    crossings_k64_ode = {}
    for tgt in (3.80, 3.50, 3.30, 3.10):
        crossings_primary[f"t@{tgt:.2f}"] = interpolate_crossing(curve, "train_s", "val_bpb", tgt)
        if arm.startswith("dblock"):
            crossings_k64_ode[f"t@{tgt:.2f}"] = interpolate_crossing(curve, "train_s", "val_k64_det_bpb", tgt)
        else:
            crossings_k64_ode[f"t@{tgt:.2f}"] = crossings_primary[f"t@{tgt:.2f}"]

    ckpt_info = None
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = save_dir / f"{arm}_seed{seed}.pt"
        payload = {
            "schema": "rattle-dblock-k64-multistep-ckpt.v1",
            "arm": arm,
            "seed": int(seed),
            "steps": int(steps),
            "train_s": round(train_elapsed, 3),
            "total_params": int(total_params),
            "trainable_params": int(trainable_params),
            "test_metrics": test_metrics,
            "gen_k16": {k: v for k, v in gen_k16.items() if k != "samples"},
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        }
        torch.save(payload, ckpt_path)
        raw = ckpt_path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        # Verify strict weights_only=True reload with zero custom safe_globals
        chk = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        assert chk["arm"] == arm and int(chk["steps"]) == int(steps)
        ckpt_info = {"file": ckpt_path.name, "bytes": len(raw), "sha256": sha, "weights_only_verified": True}

    extra = ""
    if arm.startswith("dblock"):
        extra = (
            f" | K64_ODE={test_metrics['k64_euler_det_bpb']:.4f} MC8={test_metrics['k64_euler_mc8_bpb']:.4f}"
            f" | drift={test_metrics['multistep_drift_k64_vs_1step']:+.4f}"
            f" | GenPPL(K16)={gen_k16['teacher_gen_ppl']:.2f} GenPPL(K64)={gen_k64['teacher_gen_ppl']:.2f}"
            f" | K64_t@3.10={crossings_k64_ode['t@3.10']}"
        )
    else:
        extra = f" | GenPPL={gen_k16['teacher_gen_ppl']:.2f} | t@3.10={crossings_primary['t@3.10']}"

    print(
        f"  [{arm:24s} s={seed}] steps={steps:4d} ({ms_per_step:6.2f}ms, {peak_act_mb:5.1f}MiB) "
        f"| test_bpb={test_metrics['bpb']:.4f}{extra}",
        flush=True,
    )

    del model, opt
    torch.cuda.empty_cache()

    return {
        "arm": arm,
        "seed": seed,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "steps": steps,
        "train_s": round(train_elapsed, 3),
        "ms_per_step": ms_per_step,
        "peak_act_mb": peak_act_mb,
        "late_val_drift": late_drift,
        "curve": curve,
        "crossings_primary": crossings_primary,
        "crossings_k64_ode": crossings_k64_ode,
        "test_metrics": test_metrics,
        "gen_k16": gen_k16,
        "gen_k64": gen_k64,
        "checkpoint": ckpt_info,
    }


def aggregate_arms(runs, arms):
    summary = {}
    for arm in arms:
        ar = [r for r in runs if r["arm"] == arm]
        def mean_std(vals):
            vals = [v for v in vals if v is not None]
            if not vals:
                return None
            m = sum(vals) / len(vals)
            s = math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals))
            return {"mean": round(m, 4), "std": round(s, 4), "n": len(vals)}

        row = {
            "total_params": ar[0]["total_params"],
            "trainable_params": ar[0]["trainable_params"],
            "steps": mean_std([r["steps"] for r in ar]),
            "ms_per_step": mean_std([r["ms_per_step"] for r in ar]),
            "peak_act_mb": mean_std([r["peak_act_mb"] for r in ar]),
            "late_val_drift": mean_std([r["late_val_drift"] for r in ar]),
            "test_bpb_primary": mean_std([r["test_metrics"]["bpb"] for r in ar]),
            "gen_k16_ppl": mean_std([r["gen_k16"]["teacher_gen_ppl"] for r in ar]),
            "gen_k16_distinct4": mean_std([r["gen_k16"]["distinct_4"] for r in ar]),
            "crossings_primary": {
                k: mean_std([r["crossings_primary"][k] for r in ar]) for k in ("t@3.80", "t@3.50", "t@3.30", "t@3.10")
            },
            "crossings_k64_ode": {
                k: mean_std([r["crossings_k64_ode"][k] for r in ar]) for k in ("t@3.80", "t@3.50", "t@3.30", "t@3.10")
            },
        }
        if arm.startswith("dblock"):
            row["k16_euler_det_bpb"] = mean_std([r["test_metrics"]["k16_euler_det_bpb"] for r in ar])
            row["k32_euler_det_bpb"] = mean_std([r["test_metrics"]["k32_euler_det_bpb"] for r in ar])
            row["k64_euler_det_bpb"] = mean_std([r["test_metrics"]["k64_euler_det_bpb"] for r in ar])
            row["k64_euler_mc8_bpb"] = mean_std([r["test_metrics"]["k64_euler_mc8_bpb"] for r in ar])
            row["multistep_drift_k64_vs_1step"] = mean_std([r["test_metrics"]["multistep_drift_k64_vs_1step"] for r in ar])
            row["gen_k64_ppl"] = mean_std([r["gen_k64"]["teacher_gen_ppl"] for r in ar])
            row["gen_k64_distinct4"] = mean_std([r["gen_k64"]["distinct_4"] for r in ar])
        summary[arm] = row
    return summary


def main():
    global SASS_DRV
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    ap.add_argument("--budget-s", type=float, default=None)
    args = ap.parse_args()

    device = torch.device("cuda")
    gpu_name = "".join(torch.cuda.get_device_name(0))
    print(f"[INIT] GPU={gpu_name} torch={torch.__version__} cuda={torch.version.cuda} mode={args.mode}", flush=True)

    SASS_DRV = ProvedFullIsaSassDriver(SO_PATH)
    preflight = verify_preflight(device)
    splits, data_info = load_frozen_bytes()

    va_batches = make_fixed_eval(splits["va"], 8, 16, 64, 4242, device)
    te_batches = make_fixed_eval(splits["te"], 12, 16, 64, 8888, device)

    teacher, teacher_info = train_reference_teacher(splits, device, budget_s=15.0 if args.mode == "pilot" else 25.0)

    if args.mode == "pilot":
        arms = ["huginn_trunc4_k64", "dblock_1pass_stab_old", "dblock_simplex_1pass", "dblock_simplex_2pass_tf"]
        seeds = [101]
        budget_s = args.budget_s or 18.0
        save_dir = None
        out_path = WORK / "pilot_results.json"
    else:
        arms = [
            "looped_bptt_k64",
            "huginn_trunc4_k64",
            "huginn_trunc4_k32",
            "dblock_1pass_stab_old",
            "dblock_2pass_stab_old",
            "dblock_simplex_1pass",
            "dblock_simplex_2pass_tf",
        ]
        seeds = [101, 102, 103]
        budget_s = args.budget_s or 30.0
        save_dir = WORK / "checkpoints"
        out_path = WORK / "full_3seed_results.json"

    print(f"\n=== RUNNING {len(arms)} ARMS x {len(seeds)} SEEDS ({budget_s:.1f}s/arm) ===", flush=True)
    t_all = time.perf_counter()
    runs = []
    for seed in seeds:
        for arm in arms:
            runs.append(run_arm_seed(arm, seed, splits, va_batches, te_batches, teacher, device, budget_s, save_dir))

    summary = aggregate_arms(runs, arms)
    report = {
        "schema": "rattle-dblock-k64-simplex-multistep.v1",
        "mode": args.mode,
        "gpu": gpu_name,
        "cuda_capability": list(torch.cuda.get_device_capability(0)),
        "torch_version": "".join(torch.__version__),
        "cuda_version": "".join(str(torch.version.cuda)),
        "sass_driver": {
            "so_sha256": SASS_DRV.so_sha256,
            "cubin_shas": SASS_DRV.cubin_shas,
            "total_live_sass_launches": SASS_DRV.launches,
            "total_live_sass_elements": SASS_DRV.elements,
        },
        "preflight": preflight,
        "data_info": data_info,
        "teacher": teacher_info,
        "arms": arms,
        "seeds": seeds,
        "budget_s_per_arm": budget_s,
        "summary": summary,
        "runs": runs,
        "total_wall_s": round(time.perf_counter() - t_all, 2),
    }
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n[SAVED] {out_path} | live_sass_launches={SASS_DRV.launches:,} | elements={SASS_DRV.elements:,}", flush=True)


if __name__ == "__main__":
    main()
