#!/usr/bin/env python3
"""
Subword Scale (10M params, V=8,192 BPE, T=256 ~1,017 bytes) & Deep K=32 / K=64 Study
on Frozen WikiText-103 with Live Proved Rattle FP32/SASS Stability Integration
and Strictly Separated NLL & Independent SmolLM-135M GenPPL Evaluation.

Directly addresses prior honest scope limits:
  - Scales from 0.2M-2.2M byte-level (T=64, 18s) -> ~10M subword BPE-8192 (T=256 ~1,017 B, 90s/arm)
  - Tests K=32 and K=64 recurrence/ODE depth (including live uncheckpointed VRAM memory wall)
  - NEVER conflates metrics: reports 1-step MMSE, K=32 Euler ODE, K=64 Heun ODE,
    K=32 MC-16 stochastic mixture NLL, and real K=32 multi-step generation SmolLM-135M GenPPL separately.
"""
import argparse
import ctypes
import hashlib
import json
import math
import pathlib
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, AutoTokenizer

WORKDIR = pathlib.Path("/dev/shm/rattle_subword_k32")
SO_PATH = pathlib.Path("/tmp/rattle_gpu_fp32_contracts_proved.so")
SMOLLM_PATH = "/workspace/successor-p040-smollm-sandbox-workflow/model"

# =============================================================================
# 1. Live Proved Rattle FP32/SASS Driver (Zero --unproved, Zero ptxas, Zero libm)
# =============================================================================

class ProvedRattleGpuDriver:
    def __init__(self, so_path: pathlib.Path):
        self.libcuda = ctypes.CDLL("libcuda.so.1")
        self.libcuda.cuInit(0)
        self.rlib = ctypes.CDLL(str(so_path))
        U8P = ctypes.POINTER(ctypes.c_uint8)
        FP = ctypes.POINTER(ctypes.c_float)

        self.c_emit = self.rlib.rattle_emit_sm75_cubin_v2
        self.c_emit.argtypes = [ctypes.c_uint64, U8P]
        self.c_emit.restype = ctypes.c_uint64

        self.c_launch = self.rlib.rattle_gpu_launch_allowed
        self.c_launch.argtypes = [ctypes.c_uint64] * 6
        self.c_launch.restype = ctypes.c_int64

        self.c_edm = self.rlib.rattle_validate_edm_schedule
        self.c_edm.argtypes = [FP, ctypes.c_size_t, ctypes.c_float, FP]
        self.c_edm.restype = ctypes.c_int64

        self.c_rollback = self.rlib.rattle_val_rollback_step
        self.c_rollback.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float, FP]
        self.c_rollback.restype = ctypes.c_int64

        self.mods = {}
        self.funcs = {}
        self.launch_count = 0
        self.elements_processed = 0

        _ = torch.zeros(1, device="cuda")
        torch.cuda.synchronize()
        # Load proved sm_75 direct-SASS kernels: Mode 6 (euler_heun), Mode 8 (add_clamp), Mode 10 (grad_clip)
        for mode in (6, 8, 10):
            buf = (ctypes.c_uint8 * 2984)()
            assert self.c_emit(mode, buf) == 2984
            mod = ctypes.c_void_p()
            assert self.libcuda.cuModuleLoadData(ctypes.byref(mod), bytes(buf)) == 0
            fn = ctypes.c_void_p()
            assert self.libcuda.cuModuleGetFunction(ctypes.byref(fn), mod, b"rgpu_tensor_f32") == 0
            self.mods[mode] = mod
            self.funcs[mode] = fn

    def launch(self, mode: int, x_t: torch.Tensor, z_t: torch.Tensor, a: float, b: float, out_t: torch.Tensor = None) -> torch.Tensor:
        x_c = x_t.contiguous()
        z_c = z_t.contiguous()
        if out_t is None:
            out_t = torch.empty_like(x_c)
        n = x_c.numel()
        threads = 256
        blocks = (n + threads - 1) // threads
        ok = self.c_launch(blocks, threads, n, out_t.data_ptr(), x_c.data_ptr(), z_c.data_ptr())
        assert ok == 1, f"rattle_gpu_launch_allowed rejected mode={mode} n={n}"
        p_out = ctypes.c_uint64(out_t.data_ptr())
        p_x = ctypes.c_uint64(x_c.data_ptr())
        p_z = ctypes.c_uint64(z_c.data_ptr())
        p_a = ctypes.c_float(a)
        p_b = ctypes.c_float(b)
        p_n = ctypes.c_uint64(n)
        params = (ctypes.c_void_p * 6)(
            ctypes.addressof(p_out), ctypes.addressof(p_x), ctypes.addressof(p_z),
            ctypes.addressof(p_a), ctypes.addressof(p_b), ctypes.addressof(p_n),
        )
        rc = self.libcuda.cuLaunchKernel(self.funcs[mode], blocks, 1, 1, threads, 1, 1, 0, None, params, None)
        assert rc == 0, f"cuLaunchKernel failed mode={mode} rc={rc}"
        self.launch_count += 1
        self.elements_processed += n
        return out_t

    def validate_edm_schedule(self, sigmas: list[float], sigma_data: float = 1.0):
        arr = np.zeros(64, dtype=np.float32)
        arr[:len(sigmas)] = np.array(sigmas, dtype=np.float32)
        out = np.zeros(256, dtype=np.float32)
        rc = self.c_edm(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            len(sigmas),
            ctypes.c_float(sigma_data),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        assert rc == 0, f"rattle_validate_edm_schedule rejected schedule len={len(sigmas)} rc={rc}"
        return out[: 4 * len(sigmas)].reshape(len(sigmas), 4)

    def rollback_step(self, best_val: float, cur_val: float, tol: float = 0.015):
        st = np.zeros(4, dtype=np.float32)
        rc = self.c_rollback(
            ctypes.c_float(best_val),
            ctypes.c_float(cur_val),
            ctypes.c_float(tol),
            st.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return int(rc), float(st[0]), float(st[1])

    def clip_grad_norm_sass(self, params, max_norm: float = 1.0):
        grads = [p.grad for p in params if p.grad is not None and p.grad.dtype == torch.float32]
        if not grads:
            return
        sq = sum(float((g * g).sum().item()) for g in grads)
        if not math.isfinite(sq):
            for g in grads:
                g.zero_()
            return
        max_n = max(g.numel() for g in grads)
        if not hasattr(self, "_scratch_sq") or self._scratch_sq.numel() < max_n:
            self._scratch_sq = torch.empty(max_n, device="cuda", dtype=torch.float32)
        self._scratch_sq[:max_n].fill_(float(sq))
        for g in grads:
            n = g.numel()
            if n == 0:
                continue
            self.launch(10, g.view(-1), self._scratch_sq[:n], max_norm, 1e-12, out_t=g.view(-1))

    def clamp_param_sass(self, param: torch.Tensor, lo: float = -4.0, hi: float = 4.0):
        with torch.no_grad():
            if param.dtype == torch.float32 and param.is_cuda:
                n = param.numel()
                if not hasattr(self, "_scratch_z") or self._scratch_z.numel() < n:
                    self._scratch_z = torch.zeros(n, device="cuda", dtype=torch.float32)
                self.launch(8, param.view(-1), self._scratch_z[:n], lo, hi, out_t=param.view(-1))

# =============================================================================
# 2. Subword Transformer / Looped-BPTT / Huginn / DiffusionBlocks Architectures
# =============================================================================

def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, HD], cos/sin: [1, 1, T, HD//2]
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)

def make_rope_cache(max_t: int, hd: int, device):
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, hd, 2, device=device, dtype=torch.float32) / hd))
    t = torch.arange(max_t, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return freqs.cos()[None, None, :, :], freqs.sin()[None, None, :, :]

class FastRMSNorm(nn.Module):
    """Fused CUDA RMSNorm without FP16/FP32 weight-dtype mismatch fallback."""
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.d = d
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (self.d,), self.weight.to(x.dtype), self.eps)

class CausalBlock(nn.Module):
    def __init__(self, d: int, h: int, ff: int):
        super().__init__()
        self.h = h
        self.hd = d // h
        self.n1 = FastRMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.n2 = FastRMSNorm(d)
        self.w1 = nn.Linear(d, ff, bias=False)
        self.w2 = nn.Linear(ff, d, bias=False)
        self.w3 = nn.Linear(d, ff, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).chunk(3, dim=-1)
        q = apply_rope(q.view(B, T, self.h, self.hd).transpose(1, 2), cos[:, :, :T], sin[:, :, :T])
        k = apply_rope(k.view(B, T, self.h, self.hd).transpose(1, 2), cos[:, :, :T], sin[:, :, :T])
        v = v.view(B, T, self.h, self.hd).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(y.transpose(1, 2).contiguous().view(B, T, D))
        h = self.n2(x)
        return x + self.w2(F.silu(self.w1(h)) * self.w3(h))

class CosineTiedHead(nn.Module):
    """Normalized cosine-similarity output head (matches our proved MUFU.RSQ stability layer)."""
    def __init__(self, d: int, init_scale: float = 12.0):
        super().__init__()
        self.norm = FastRMSNorm(d)
        self.log_scale = nn.Parameter(torch.tensor(math.log(init_scale), dtype=torch.float32))

    def forward(self, h: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        hn = F.normalize(self.norm(h).float(), dim=-1, eps=1e-6)
        wn = F.normalize(weight.float(), dim=-1, eps=1e-6)
        scale = self.log_scale.clamp(-1.0, 3.6).exp()
        return F.linear(hn, wn) * scale

class StdTransformerLM(nn.Module):
    def __init__(self, vocab: int, d: int, h: int, ff: int, n_layers: int = 6):
        super().__init__()
        self.vocab = vocab
        self.d = d
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([CausalBlock(d, h, ff) for _ in range(n_layers)])
        self.norm = FastRMSNorm(d)
        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = self.emb(idx)
        for blk in self.blocks:
            x = blk(x, cos, sin)
        return F.linear(self.norm(x), self.emb.weight)

class LoopedRecurrentLM(nn.Module):
    """Unified 2-prelude + 1-shared-core (looped K times) + 2-coda LM for BPTT-K32/K64 and Huginn-K32/K64."""
    def __init__(self, vocab: int, d: int, h: int, ff: int, K: int, trunc: int | None = None,
                 grad_ckpt: bool = False, cosine_head: bool = False):
        super().__init__()
        self.vocab = vocab
        self.d = d
        self.K = K
        self.trunc = trunc
        self.grad_ckpt = grad_ckpt
        self.cosine_head = cosine_head
        self.emb = nn.Embedding(vocab, d)
        self.prelude = nn.ModuleList([CausalBlock(d, h, ff), CausalBlock(d, h, ff)])
        self.core = CausalBlock(d, h, ff)
        self.inject = nn.Linear(2 * d, d, bias=False)  # Geiping/Huginn input injection prevents state collapse at K=32/64!
        self.coda = nn.ModuleList([CausalBlock(d, h, ff), CausalBlock(d, h, ff)])
        if cosine_head:
            self.head = CosineTiedHead(d)
        else:
            self.norm = FastRMSNorm(d)
        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def _core_step(self, s: torch.Tensor, e: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = self.inject(torch.cat([s, e], dim=-1))
        return self.core(x, cos, sin)

    def forward(self, idx: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        e = self.emb(idx)
        for blk in self.prelude:
            e = blk(e, cos, sin)
        s = e
        if self.trunc is not None and self.training:
            no_grad_steps = max(0, self.K - self.trunc)
            with torch.no_grad():
                for _ in range(no_grad_steps):
                    s = self._core_step(s, e, cos, sin)
            s = s.detach().requires_grad_(True)
            for _ in range(self.K - no_grad_steps):
                s = self._core_step(s, e, cos, sin)
        else:
            for _ in range(self.K):
                if self.grad_ckpt and self.training:
                    s = torch.utils.checkpoint.checkpoint(self._core_step, s, e, cos, sin, use_reentrant=False)
                else:
                    s = self._core_step(s, e, cos, sin)
        for blk in self.coda:
            s = blk(s, cos, sin)
        if self.cosine_head:
            return self.head(s, self.emb.weight)
        return F.linear(self.norm(s), self.emb.weight)

class AdaLNBlock(nn.Module):
    """Per-position AdaLN-conditioned residual MLP + causal cross-attention to clean prelude context h_{<=t}.
    ZERO future leakage: noisy target z_t at position t ONLY queries clean prelude keys/values <= t!"""
    def __init__(self, d: int, h: int, ff: int):
        super().__init__()
        self.h = h
        self.hd = d // h
        self.n_q = FastRMSNorm(d)
        self.n_kv = FastRMSNorm(d)
        self.wq = nn.Linear(d, d, bias=False)
        self.wkv = nn.Linear(d, 2 * d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.n2 = FastRMSNorm(d)
        self.w1 = nn.Linear(d, ff, bias=False)
        self.w2 = nn.Linear(ff, d, bias=False)
        self.w3 = nn.Linear(d, ff, bias=False)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d, 4 * d))

    def forward(self, z: torch.Tensor, h_ctx: torch.Tensor, cond: torch.Tensor,
                cos: torch.Tensor, sin: torch.Tensor, single_pos: int | None = None) -> torch.Tensor:
        B, Tq, D = z.shape
        Tk = h_ctx.shape[1]
        g1, b1, g2, b2 = self.ada(cond).chunk(4, dim=-1)
        zq = self.n_q(z) * (1.0 + g1) + b1
        q = self.wq(zq).view(B, Tq, self.h, self.hd).transpose(1, 2)
        k, v = self.wkv(self.n_kv(h_ctx)).chunk(2, dim=-1)
        k = k.view(B, Tk, self.h, self.hd).transpose(1, 2)
        v = v.view(B, Tk, self.h, self.hd).transpose(1, 2)
        if single_pos is not None:
            # Generation step: z has Tq=1 at position single_pos, attends to all clean h_ctx[0..Tk-1] (causal!)
            q = apply_rope(q, cos[:, :, single_pos:single_pos+1], sin[:, :, single_pos:single_pos+1])
            k = apply_rope(k, cos[:, :, :Tk], sin[:, :, :Tk])
            y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        else:
            q = apply_rope(q, cos[:, :, :Tq], sin[:, :, :Tq])
            k = apply_rope(k, cos[:, :, :Tk], sin[:, :, :Tk])
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        z = z + self.wo(y.transpose(1, 2).contiguous().view(B, Tq, D))
        zh = self.n2(z) * (1.0 + g2) + b2
        return z + self.w2(F.silu(self.w1(zh)) * self.w3(zh))

class SubwordDiffusionBlocksLM(nn.Module):
    """0-BPTT Continuous-Embedding EDM DiffusionBlocks LM (1-pass or detached 2-pass self-conditioning).
    Strictly causal by construction: prelude encodes x_{<=t}, denoiser refines z_t attending ONLY to clean h_{<=t}."""
    def __init__(self, vocab: int, d: int, h: int, ff: int, two_pass: bool = False):
        super().__init__()
        self.vocab = vocab
        self.d = d
        self.two_pass = two_pass
        self.sigma_data = 1.0
        self.emb = nn.Embedding(vocab, d)
        self.prelude = nn.ModuleList([CausalBlock(d, h, ff), CausalBlock(d, h, ff)])
        self.sigma_emb = nn.Sequential(nn.Linear(1, d), nn.SiLU(), nn.Linear(d, d))
        self.in_proj = nn.Linear(3 * d, d, bias=False)  # [c_in * z, h_ctx, x_self_cond]
        self.denoise_blocks = nn.ModuleList([AdaLNBlock(d, h, ff), AdaLNBlock(d, h, ff), AdaLNBlock(d, h, ff)])
        self.out_norm = FastRMSNorm(d)
        self.out_proj = nn.Linear(d, d, bias=False)
        self.head = CosineTiedHead(d, init_scale=14.0)
        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def target_embed(self, y: torch.Tensor) -> torch.Tensor:
        # Unit-RMS normalized embedding manifold (RMS = 1.0 -> exact sigma_data = 1.0!)
        w = self.emb(y).float()
        return F.normalize(w, dim=-1, eps=1e-6) * math.sqrt(self.d)

    def encode_context(self, idx: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        h = self.emb(idx)
        for blk in self.prelude:
            h = blk(h, cos, sin)
        return h

    def denoise(self, z: torch.Tensor, sigma: torch.Tensor, h_ctx: torch.Tensor,
                cos: torch.Tensor, sin: torch.Tensor,
                x_sc: torch.Tensor | None = None, single_pos: int | None = None) -> torch.Tensor:
        # EDM preconditioning (Karras et al. 2022, sigma_data = 1.0)
        # sigma shape: [B, Tq, 1]
        s2 = sigma * sigma
        c_skip = 1.0 / (s2 + 1.0)
        c_out = sigma / torch.sqrt(s2 + 1.0)
        c_in = 1.0 / torch.sqrt(s2 + 1.0)
        c_noise = 0.25 * torch.log(sigma.clamp(min=1e-5))
        cond = self.sigma_emb(c_noise)
        h_q = h_ctx[:, single_pos:single_pos+1, :] if single_pos is not None else h_ctx
        if x_sc is None:
            x_sc = torch.zeros_like(z)
        u = self.in_proj(torch.cat([c_in * z, h_q, x_sc], dim=-1))
        for blk in self.denoise_blocks:
            u = blk(u, h_ctx, cond, cos, sin, single_pos=single_pos)
        f_out = self.out_proj(self.out_norm(u))
        return c_skip * z + c_out * f_out

    def logits_from_x0(self, x0_hat: torch.Tensor) -> torch.Tensor:
        return self.head(x0_hat, self.emb.weight)

    def train_loss(self, idx: torch.Tensor, tgt: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        B, T = idx.shape
        h_ctx = self.encode_context(idx, cos, sin)
        x0 = self.target_embed(tgt).detach()  # target manifold
        # Log-normal EDM noise schedule clamped to [0.02, 10.0]
        log_s = torch.randn(B, T, 1, device=idx.device) * 1.2 - 0.4
        sigma = log_s.exp().clamp(0.02, 10.0)
        noise = torch.randn_like(x0)
        z_t = x0 + sigma * noise

        x_sc = None
        if self.two_pass:
            # Strictly detached 2-pass self-conditioning (0-BPTT across passes!)
            with torch.no_grad():
                x_sc = self.denoise(z_t, sigma, h_ctx, cos, sin, x_sc=None).detach()
        x0_hat = self.denoise(z_t, sigma, h_ctx, cos, sin, x_sc=x_sc)
        w_snr = (sigma * sigma + 1.0) / (sigma * sigma).clamp(min=1e-4)
        w_snr = w_snr.clamp(max=10.0)  # stabilized SNR cap
        mse = (w_snr * (x0_hat.float() - x0.float()).pow(2)).mean()
        logits = self.logits_from_x0(x0_hat)
        ce = F.cross_entropy(logits.view(-1, self.vocab), tgt.view(-1))
        # Auxiliary 1-step high-noise CE anchor so x0_hat from pure noise sigma_max is also well-calibrated
        return mse + 0.5 * ce, ce.detach().item(), mse.detach().item()

    @torch.no_grad()
    def sample_ode_logits(self, h_ctx: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                          sigmas: list[float], driver: ProvedRattleGpuDriver,
                          method: str = "euler", single_pos: int | None = None,
                          seed: int = 1234) -> torch.Tensor:
        """Runs REAL multi-step EDM ODE (K=32 Euler or K=64 Heun) using live proved sm_75 SASS Mode 6 kernel."""
        B, _, D = h_ctx.shape
        Tq = 1 if single_pos is not None else h_ctx.shape[1]
        gen = torch.Generator(device=h_ctx.device).manual_seed(seed)
        z = torch.randn((B, Tq, D), generator=gen, device=h_ctx.device, dtype=torch.float32) * sigmas[0]
        x_sc = None
        K = len(sigmas) - 1
        for k in range(K):
            s_cur = sigmas[k]
            s_next = sigmas[k + 1]
            s_t = torch.full((B, Tq, 1), s_cur, device=h_ctx.device, dtype=torch.float32)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                x0_hat = self.denoise(z, s_t, h_ctx, cos, sin, x_sc=x_sc, single_pos=single_pos).float()
            if self.two_pass:
                x_sc = x0_hat
            if s_next <= 0.0:
                z = x0_hat
                break
            # Exact Euler step via LIVE PROVED sm_75 direct-SASS Mode 6 (rgpu_euler_heun_f32):
            # z_next = z + a * (z - x0_hat) + 0, where a = (s_next - s_cur) / s_cur
            a_step = (s_next - s_cur) / s_cur
            z_euler = driver.launch(6, z, x0_hat, a_step, 0.0)
            if method == "heun" and k < K - 1 and s_next > 1e-4:
                # 2nd-order Heun predictor-corrector step
                s_n_t = torch.full((B, Tq, 1), s_next, device=h_ctx.device, dtype=torch.float32)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    x0_next = self.denoise(z_euler, s_n_t, h_ctx, cos, sin, x_sc=x_sc, single_pos=single_pos).float()
                d_cur = (z - x0_hat) / s_cur
                d_nxt = (z_euler - x0_next) / s_next
                z = z + 0.5 * (s_next - s_cur) * (d_cur + d_nxt)
            else:
                z = z_euler
        return self.logits_from_x0(z)

    @torch.no_grad()
    def one_step_mmse_logits(self, h_ctx: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                             sigma_max: float = 10.0, n_avg: int = 4, seed: int = 1234) -> torch.Tensor:
        """Explicitly separated 1-step MMSE estimate (E[x_0 | z_0, h_ctx] in 1 denoising step)."""
        B, T, D = h_ctx.shape
        gen = torch.Generator(device=h_ctx.device).manual_seed(seed)
        s_t = torch.full((B, T, 1), sigma_max, device=h_ctx.device, dtype=torch.float32)
        acc = torch.zeros((B, T, D), device=h_ctx.device, dtype=torch.float32)
        for _ in range(n_avg):
            z0 = torch.randn((B, T, D), generator=gen, device=h_ctx.device, dtype=torch.float32) * sigma_max
            with torch.amp.autocast("cuda", dtype=torch.float16):
                x0_1 = self.denoise(z0, s_t, h_ctx, cos, sin, x_sc=None).float()
                if self.two_pass:
                    x0_1 = self.denoise(z0, s_t, h_ctx, cos, sin, x_sc=x0_1).float()
            acc += x0_1
        return self.logits_from_x0(acc / n_avg)

# =============================================================================
# 3. EDM Schedule Builder (Validated by Proved rattle_validate_edm_schedule!)
# =============================================================================

def make_edm_sigmas(K: int, sigma_max: float = 10.0, sigma_min: float = 0.02, rho: float = 7.0,
                    driver: ProvedRattleGpuDriver = None) -> list[float]:
    inv_rho = 1.0 / rho
    s_max_r = sigma_max ** inv_rho
    s_min_r = sigma_min ** inv_rho
    # K positive strictly decreasing sigmas + terminal 0.0
    pos = [float((s_max_r + (i / max(1, K - 1)) * (s_min_r - s_max_r)) ** rho) for i in range(K)]
    # Validate strictly decreasing positive schedule via PROVED Rattle C-ABI validator (supports up to 64 steps!)
    if driver is not None:
        driver.validate_edm_schedule(pos[:64], sigma_data=1.0)
    return pos + [0.0]

# =============================================================================
# 4. Zero-Leakage Causal Invariance Self-Test
# =============================================================================

@torch.no_grad()
def verify_zero_future_leakage(model, is_dblock: bool, cos, sin, driver):
    model.eval()
    x1 = torch.randint(0, model.vocab, (2, 32), device="cuda")
    x2 = x1.clone()
    x2[:, 16:] = (x2[:, 16:] + 7) % model.vocab
    if is_dblock:
        h1 = model.encode_context(x1, cos, sin)
        h2 = model.encode_context(x2, cos, sin)
        s = make_edm_sigmas(4, driver=driver)
        l1 = model.sample_ode_logits(h1, cos, sin, s, driver, method="euler", seed=42)
        l2 = model.sample_ode_logits(h2, cos, sin, s, driver, method="euler", seed=42)
    else:
        with torch.amp.autocast("cuda", dtype=torch.float16):
            l1 = model(x1, cos, sin).float()
            l2 = model(x2, cos, sin).float()
    diff = float((l1[:, :16] - l2[:, :16]).abs().max().item())
    assert diff < 1e-4, f"CAUSAL LEAKAGE DETECTED: max_diff={diff}"
    model.train()
    return diff

# =============================================================================
# 5. Separated NLL Evaluators + Independent SmolLM-135M GenPPL Evaluator
# =============================================================================

@torch.no_grad()
def eval_ar_nll(model, ids: np.ndarray, bpt: float, T: int, n_seqs: int, cos, sin, batch_size: int = 16):
    model.eval()
    total_nats = 0.0
    total_toks = 0
    for s0 in range(0, n_seqs, batch_size):
        bs = min(batch_size, n_seqs - s0)
        xs = np.stack([ids[(s0 + j) * T : (s0 + j) * T + T] for j in range(bs)]).astype(np.int64)
        ys = np.stack([ids[(s0 + j) * T + 1 : (s0 + j) * T + T + 1] for j in range(bs)]).astype(np.int64)
        xt = torch.from_numpy(xs).cuda()
        yt = torch.from_numpy(ys).cuda()
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(xt, cos, sin).float()
        nats = F.cross_entropy(logits.view(-1, model.vocab), yt.view(-1), reduction="sum").item()
        total_nats += nats
        total_toks += yt.numel()
    avg_nats = total_nats / total_toks
    ppl = math.exp(min(avg_nats, 20.0))
    bpb = avg_nats / (math.log(2.0) * bpt)
    model.train()
    return {"nats_per_tok": round(avg_nats, 5), "ppl": round(ppl, 3), "bpb": round(bpb, 5), "tokens": total_toks}

@torch.no_grad()
def eval_dblock_separated(model: SubwordDiffusionBlocksLM, ids: np.ndarray, bpt: float, T: int,
                          n_seqs_fast: int, n_seqs_ode: int, cos, sin, driver: ProvedRattleGpuDriver,
                          sigmas32: list[float], sigmas64: list[float], full_ode_suite: bool = True):
    """Evaluates ALL FOUR metrics strictly separately (NEVER conflated!):
       1) 1-step MMSE (n_seqs_fast sequences)
       2) K=32 deterministic EDM Euler ODE (n_seqs_ode sequences)
       3) K=64 deterministic EDM Heun ODE (n_seqs_ode sequences, when full_ode_suite=True)
       4) K=32 MC-16 stochastic mixture NLL (n_seqs_ode sequences, M=16 trajectories, when full_ode_suite=True)
    """
    model.eval()
    def finish(nats, toks):
        avg = nats / toks
        return {"nats_per_tok": round(avg, 5), "ppl": round(math.exp(min(avg, 20.0)), 3),
                "bpb": round(avg / (math.log(2.0) * bpt), 5), "tokens": toks}

    # 1. 1-step MMSE
    nats_1s, toks_1s = 0.0, 0
    for s0 in range(0, n_seqs_fast, 8):
        bs = min(8, n_seqs_fast - s0)
        xs = torch.from_numpy(np.stack([ids[(s0+j)*T:(s0+j)*T+T] for j in range(bs)]).astype(np.int64)).cuda()
        ys = torch.from_numpy(np.stack([ids[(s0+j)*T+1:(s0+j)*T+T+1] for j in range(bs)]).astype(np.int64)).cuda()
        with torch.amp.autocast("cuda", dtype=torch.float16):
            hc = model.encode_context(xs, cos, sin).float()
        logits = model.one_step_mmse_logits(hc, cos, sin, sigma_max=10.0, n_avg=4, seed=100 + s0)
        nats_1s += F.cross_entropy(logits.view(-1, model.vocab), ys.view(-1), reduction="sum").item()
        toks_1s += ys.numel()

    # 2, 3, 4: Real K=32 Euler, K=64 Heun, and K=32 MC-16 Mixture on identical disjoint slice
    nats_k32, nats_k64, nats_mc16, nats_mc1_mean, toks_ode = 0.0, 0.0, 0.0, 0.0, 0
    for s0 in range(0, n_seqs_ode, 8):
        bs = min(8, n_seqs_ode - s0)
        xs = torch.from_numpy(np.stack([ids[(s0+j)*T:(s0+j)*T+T] for j in range(bs)]).astype(np.int64)).cuda()
        ys = torch.from_numpy(np.stack([ids[(s0+j)*T+1:(s0+j)*T+T+1] for j in range(bs)]).astype(np.int64)).cuda()
        with torch.amp.autocast("cuda", dtype=torch.float16):
            hc = model.encode_context(xs, cos, sin).float()
        # K=32 deterministic Euler (live proved sm_75 SASS Mode 6!)
        l32 = model.sample_ode_logits(hc, cos, sin, sigmas32, driver, method="euler", seed=200 + s0)
        nats_k32 += F.cross_entropy(l32.view(-1, model.vocab), ys.view(-1), reduction="sum").item()
        if full_ode_suite:
            # K=64 deterministic Heun (live proved sm_75 SASS Mode 6 predictor + Heun corrector!)
            l64 = model.sample_ode_logits(hc, cos, sin, sigmas64, driver, method="heun", seed=300 + s0)
            nats_k64 += F.cross_entropy(l64.view(-1, model.vocab), ys.view(-1), reduction="sum").item()
            # K=32 MC-16 Stochastic Mixture NLL: log(1/M sum_m p_m(y)), vectorized over trajectories in chunks of 4!
            M = 16
            log_probs_y = []
            for j_seq in range(bs):
                hc_rep = hc[j_seq:j_seq+1].expand(8, -1, -1).contiguous()
                y_rep = ys[j_seq:j_seq+1].expand(8, -1)
                seq_lps = []
                for blk_m in range(2):  # 2 x 8 = 16 independent trajectories per sequence
                    lm = model.sample_ode_logits(hc_rep, cos, sin, sigmas32, driver, method="euler",
                                                 seed=1000 + (s0 + j_seq) * 32 + blk_m)
                    lpm = F.log_softmax(lm, dim=-1).gather(-1, y_rep.unsqueeze(-1)).squeeze(-1)  # [8, T]
                    seq_lps.append(lpm)
                all_m = torch.cat(seq_lps, dim=0)  # [16, T]
                nats_mc1_mean += (-all_m).sum().item() / M
                mix_lp = torch.logsumexp(all_m, dim=0) - math.log(M)
                nats_mc16 += (-mix_lp).sum().item()
        toks_ode += ys.numel()

    model.train()
    out = {
        "one_step_mmse": finish(nats_1s, toks_1s),
        "k32_euler_ode": finish(nats_k32, toks_ode),
    }
    if full_ode_suite:
        out["k64_heun_ode"] = finish(nats_k64, toks_ode)
        out["k32_mc16_mixture"] = finish(nats_mc16, toks_ode)
        out["k32_mc16_single_traj_mean"] = finish(nats_mc1_mean, toks_ode)
        out["jensen_mixture_gain_bpb"] = round((nats_mc1_mean - nats_mc16) / (toks_ode * math.log(2.0) * bpt), 5)
    return out

@torch.no_grad()
def generate_continuations(model, is_dblock: bool, prompts: np.ndarray, gen_len: int,
                           cos, sin, driver: ProvedRattleGpuDriver, sigmas32: list[float],
                           mode: str = "greedy", temp: float = 0.8, top_p: float = 0.9):
    """Generates gen_len tokens per prompt in batch.
    For DiffusionBlocks, runs REAL K=32 multi-step EDM Euler ODE sampling at EVERY generated token!"""
    model.eval()
    seq = torch.from_numpy(prompts.astype(np.int64)).cuda()  # [N_p, P]
    B = seq.shape[0]
    t0 = time.time()
    for step in range(gen_len):
        cur_t = seq.shape[1]
        if is_dblock:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                hc = model.encode_context(seq, cos, sin).float()
            logits = model.sample_ode_logits(
                hc, cos, sin, sigmas32, driver, method="euler",
                single_pos=cur_t - 1, seed=5000 + step * 17
            )[:, 0, :]
        else:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(seq, cos, sin)[:, -1, :].float()
        if mode == "greedy":
            nxt = logits.argmax(dim=-1, keepdim=True)
        else:
            probs = F.softmax(logits / temp, dim=-1)
            s_probs, s_idx = torch.sort(probs, descending=True, dim=-1)
            csum = torch.cumsum(s_probs, dim=-1)
            mask = (csum - s_probs) > top_p
            s_probs[mask] = 0.0
            s_probs = s_probs / s_probs.sum(dim=-1, keepdim=True).clamp(min=1e-9)
            pick = torch.multinomial(s_probs, num_samples=1)
            nxt = s_idx.gather(-1, pick)
        seq = torch.cat([seq, nxt], dim=1)
    torch.cuda.synchronize()
    ms_per_tok = (time.time() - t0) * 1000.0 / (B * gen_len)
    model.train()
    return seq.cpu().numpy(), ms_per_tok

def text_diversity_metrics(token_seqs: list[list[int]]):
    bi, tri, rep4_hits, rep4_tot = set(), set(), 0, 0
    tot_bi, tot_tri = 0, 0
    for s in token_seqs:
        for i in range(len(s) - 1):
            bi.add((s[i], s[i+1])); tot_bi += 1
        for i in range(len(s) - 2):
            tri.add((s[i], s[i+1], s[i+2])); tot_tri += 1
        seen4 = set()
        for i in range(len(s) - 3):
            g = (s[i], s[i+1], s[i+2], s[i+3])
            if g in seen4:
                rep4_hits += 1
            seen4.add(g)
            rep4_tot += 1
    return {
        "distinct_2": round(len(bi) / max(1, tot_bi), 4),
        "distinct_3": round(len(tri) / max(1, tot_tri), 4),
        "rep4_pct": round(100.0 * rep4_hits / max(1, rep4_tot), 2),
    }

@torch.no_grad()
def score_with_smollm(judge_model, judge_tok, prompt_texts: list[str], full_texts: list[str]):
    """Computes independent pretrained SmolLM-135M GenPPL strictly on the generated continuation tokens."""
    tot_nats, tot_toks = 0.0, 0
    for p_txt, f_txt in zip(prompt_texts, full_texts):
        p_ids = judge_tok.encode(p_txt, add_special_tokens=False)
        f_ids = judge_tok.encode(f_txt, add_special_tokens=False)
        if len(f_ids) <= len(p_ids) + 2:
            continue
        inp = torch.tensor([f_ids[:512]], dtype=torch.long, device="cuda")
        logits = judge_model(inp).logits[0, :-1, :].float()
        targets = inp[0, 1:]
        start = max(0, len(p_ids) - 1)
        if start >= targets.numel():
            continue
        nats = F.cross_entropy(logits[start:], targets[start:], reduction="sum").item()
        tot_nats += nats
        tot_toks += int(targets[start:].numel())
    avg = tot_nats / max(1, tot_toks)
    return {"smollm135m_gen_ppl": round(math.exp(min(avg, 20.0)), 2), "smollm_nats": round(avg, 4), "scored_judge_toks": tot_toks}

# =============================================================================
# 6. Training Runner & Main Benchmark
# =============================================================================

def train_and_eval_arm(arm_name: str, model: nn.Module, is_dblock: bool, use_rattle_stability: bool,
                       tr_ids: np.ndarray, va_ids: np.ndarray, te_ids: np.ndarray,
                       va_bpt: float, te_bpt: float, budget_s: float, seed: int,
                       B: int, T: int, cos, sin, driver: ProvedRattleGpuDriver,
                       sigmas32: list[float], sigmas64: list[float],
                       prompts: np.ndarray, bpe_tok: Tokenizer, judge_model, judge_tok, prompt_texts: list[str]):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    model = model.cuda()
    nparams = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.05)
    scaler = torch.amp.GradScaler("cuda")

    # Strict causal zero-leakage check BEFORE training!
    leak_diff = verify_zero_future_leakage(model, is_dblock, cos, sin, driver)

    rng = np.random.default_rng(seed)
    max_start = len(tr_ids) - T - 2

    best_val_bpb = 1e9
    best_state = None
    rollback_events = 0
    trajectory = []
    eval_interval = max(30.0, budget_s / 3.0)
    next_eval_t = eval_interval
    step = 0
    t_start = time.time()
    train_elapsed = 0.0
    toks_seen = 0

    while True:
        now = time.time() - t_start
        if now >= budget_s:
            break
        # Cosine LR schedule wrt wall-clock progress
        prog = min(1.0, now / budget_s)
        lr = 1e-3 * (prog / 0.1) if prog < 0.1 else 1e-4 + 0.5 * (1e-3 - 1e-4) * (1.0 + math.cos(math.pi * (prog - 0.1) / 0.9))
        for pg in opt.param_groups:
            pg["lr"] = lr

        starts = rng.integers(0, max_start, size=B)
        xs = np.stack([tr_ids[s : s + T] for s in starts]).astype(np.int64)
        ys = np.stack([tr_ids[s + 1 : s + T + 1] for s in starts]).astype(np.int64)
        xt = torch.from_numpy(xs).cuda(non_blocking=True)
        yt = torch.from_numpy(ys).cuda(non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            if is_dblock:
                loss, _, _ = model.train_loss(xt, yt, cos, sin)
            else:
                logits = model(xt, cos, sin)
                loss = F.cross_entropy(logits.view(-1, model.vocab), yt.view(-1))
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        if use_rattle_stability:
            driver.clip_grad_norm_sass(list(model.parameters()), max_norm=1.0)
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        if use_rattle_stability and (step % 8 == 0):
            # Live proved sm_75 FMNMX weight clamp on embedding table to prevent head norm runaway
            driver.clamp_param_sass(model.emb.weight, -4.0, 4.0)

        step += 1
        toks_seen += B * T

        # Periodic held-out dev checkpoint + proved Rattle rollback check
        elapsed = time.time() - t_start
        if elapsed >= next_eval_t or elapsed >= budget_s:
            t_ev0 = time.time()
            if is_dblock:
                ev = eval_dblock_separated(model, va_ids, va_bpt, T, n_seqs_fast=32, n_seqs_ode=8,
                                           cos=cos, sin=sin, driver=driver, sigmas32=sigmas32, sigmas64=sigmas64,
                                           full_ode_suite=False)
                val_bpb = ev["k32_euler_ode"]["bpb"]
                ev_summary = {"t_s": round(elapsed, 1), "step": step,
                              "val_1step_mmse_bpb": ev["one_step_mmse"]["bpb"],
                              "val_k32_euler_bpb": ev["k32_euler_ode"]["bpb"]}
            else:
                ev = eval_ar_nll(model, va_ids, va_bpt, T, n_seqs=64, cos=cos, sin=sin)
                val_bpb = ev["bpb"]
                ev_summary = {"t_s": round(elapsed, 1), "step": step, "val_bpb": val_bpb, "val_ppl": ev["ppl"]}

            if use_rattle_stability and best_state is not None:
                rc_rb, new_best, drift = driver.rollback_step(best_val_bpb, val_bpb, tol=0.02)
                if rc_rb == 1:
                    rollback_events += 1
                    model.load_state_dict({k: v.cuda() for k, v in best_state.items()})
                elif val_bpb < best_val_bpb:
                    best_val_bpb = val_bpb
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                if val_bpb < best_val_bpb:
                    best_val_bpb = val_bpb
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            trajectory.append(ev_summary)
            # Exclude eval time from training wall-clock budget!
            t_start += (time.time() - t_ev0)
            next_eval_t += eval_interval
            train_elapsed = time.time() - t_start

    torch.cuda.synchronize()
    peak_vram_mib = torch.cuda.max_memory_allocated() / 1e6
    head_norm = float(model.emb.weight.detach().float().norm().item())

    # Restore best dev checkpoint before final disjoint test evaluation
    if best_state is not None:
        model.load_state_dict({k: v.cuda() for k, v in best_state.items()})

    # Final disjoint test-split evaluation (65,536 tokens = 256 seqs for AR; 128 seqs 1-step + 16 seqs K=32/64 ODE + MC-16)
    if is_dblock:
        test_metrics = eval_dblock_separated(model, te_ids, te_bpt, T, n_seqs_fast=128, n_seqs_ode=16,
                                             cos=cos, sin=sin, driver=driver, sigmas32=sigmas32, sigmas64=sigmas64,
                                             full_ode_suite=True)
    else:
        test_metrics = {"ar_exact_nll": eval_ar_nll(model, te_ids, te_bpt, T, n_seqs=256, cos=cos, sin=sin)}

    # Real generation evaluation: 32 held-out WikiText-103 test prompts x 64 generated tokens (greedy & top-p=0.9)
    # Note: for DiffusionBlocks, generates via REAL K=32 multi-step EDM Euler ODE at EVERY token!
    gen_res = {}
    for gmode in ("greedy", "top_p"):
        seqs_np, ms_tok = generate_continuations(
            model, is_dblock, prompts, gen_len=64, cos=cos, sin=sin,
            driver=driver, sigmas32=sigmas32, mode=gmode, temp=0.8, top_p=0.9
        )
        cont_toks = [s[prompts.shape[1]:].tolist() for s in seqs_np]
        full_texts = [bpe_tok.decode(s.tolist()) for s in seqs_np]
        div = text_diversity_metrics(cont_toks)
        jppl = score_with_smollm(judge_model, judge_tok, prompt_texts, full_texts)
        gen_res[gmode] = {**jppl, **div, "gen_ms_per_tok": round(ms_tok, 2),
                          "sample_text": full_texts[0][:240]}

    res = {
        "arm": arm_name,
        "seed": seed,
        "params": int(nparams),
        "params_M": round(nparams / 1e6, 2),
        "is_dblock": is_dblock,
        "proved_rattle_stability": use_rattle_stability,
        "causal_leakage_max_diff": leak_diff,
        "steps": step,
        "tokens_seen": toks_seen,
        "ms_per_step": round(budget_s * 1000.0 / max(1, step), 2),
        "peak_vram_mib": round(peak_vram_mib, 1),
        "head_weight_norm": round(head_norm, 2),
        "rollback_events": rollback_events,
        "trajectory": trajectory,
        "test_metrics": test_metrics,
        "generation": gen_res,
    }
    print(f"[DONE {arm_name} seed={seed}] params={res['params_M']}M steps={step} vram={res['peak_vram_mib']}MiB "
          f"test={json.dumps(test_metrics)} gen_greedy_ppl={gen_res['greedy']['smollm135m_gen_ppl']} "
          f"gen_topp_ppl={gen_res['top_p']['smollm135m_gen_ppl']}", flush=True)
    del model, opt, scaler, best_state
    torch.cuda.empty_cache()
    return res

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-s", type=float, default=90.0)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--arms", type=str, default="all")
    ap.add_argument("--out", type=str, default=str(WORKDIR / "results_seed2026.json"))
    args = ap.parse_args()

    meta = json.loads((WORKDIR / "meta.json").read_text())
    tr_ids = np.load(WORKDIR / "train_ids.npy")
    va_ids = np.load(WORKDIR / "valid_ids.npy")
    te_ids = np.load(WORKDIR / "test_ids.npy")
    bpe_tok = Tokenizer.from_file(str(WORKDIR / "bpe8192_wt103.json"))

    V = meta["vocab_size"]
    D, H, FF, T, B = 320, 5, 1024, 256, 8
    cos, sin = make_rope_cache(T + 128, D // H, torch.device("cuda"))

    driver = ProvedRattleGpuDriver(SO_PATH)
    sigmas32 = make_edm_sigmas(32, sigma_max=10.0, sigma_min=0.02, rho=7.0, driver=driver)
    sigmas64 = make_edm_sigmas(64, sigma_max=10.0, sigma_min=0.02, rho=7.0, driver=driver)

    # Load independent pretrained SmolLM-135M judge once in FP16 (~287 MiB VRAM)
    judge_tok = AutoTokenizer.from_pretrained(SMOLLM_PATH)
    judge_model = AutoModelForCausalLM.from_pretrained(SMOLLM_PATH, dtype=torch.float16).cuda().eval()

    # Build 32 fixed disjoint WikiText-103 test prompts (32 prompt tokens + 64 gold continuation tokens)
    n_prompts, p_len, g_len = 32, 32, 64
    stride = (len(te_ids) - p_len - g_len - 10) // n_prompts
    prompts = np.stack([te_ids[i * stride : i * stride + p_len] for i in range(n_prompts)])
    gold_full = [bpe_tok.decode(te_ids[i * stride : i * stride + p_len + g_len].tolist()) for i in range(n_prompts)]
    prompt_texts = [bpe_tok.decode(p.tolist()) for p in prompts]
    gold_genppl = score_with_smollm(judge_model, judge_tok, prompt_texts, gold_full)
    gold_div = text_diversity_metrics([te_ids[i * stride + p_len : i * stride + p_len + g_len].tolist() for i in range(n_prompts)])
    print("HUMAN GOLD WIKITEXT-103 CEILING:", {**gold_genppl, **gold_div}, flush=True)

    arm_specs = [
        ("std_transformer_6L",          lambda: StdTransformerLM(V, D, H, FF, n_layers=6),                                      False, False),
        ("loop_bptt_k32",               lambda: LoopedRecurrentLM(V, D, H, FF, K=32, trunc=None, grad_ckpt=True, cosine_head=False), False, False),
        ("loop_bptt_k64",               lambda: LoopedRecurrentLM(V, D, H, FF, K=64, trunc=None, grad_ckpt=True, cosine_head=False), False, False),
        ("huginn_k32_trunc4_proved",    lambda: LoopedRecurrentLM(V, D, H, FF, K=32, trunc=4, grad_ckpt=False, cosine_head=True),    False, True),
        ("huginn_k64_trunc4_proved",    lambda: LoopedRecurrentLM(V, D, H, FF, K=64, trunc=4, grad_ckpt=False, cosine_head=True),    False, True),
        ("dblock_1pass_k32_k64_proved", lambda: SubwordDiffusionBlocksLM(V, D, H, FF, two_pass=False),                               True,  True),
        ("dblock_2pass_k32_k64_proved", lambda: SubwordDiffusionBlocksLM(V, D, H, FF, two_pass=True),                                True,  True),
    ]
    selected = [a.strip() for a in args.arms.split(",")] if args.arms != "all" else [x[0] for x in arm_specs]

    # Measure uncheckpointed K=32 vs K=64 memory wall at D=320, T=256 for B=8 and B=16 (showing exact hardware OOM wall!)
    mem_wall = {}
    wall_specs = [
        ("bptt_K32_nockpt_B8_mib",  8,  lambda: LoopedRecurrentLM(V, D, H, FF, K=32, trunc=None, grad_ckpt=False, cosine_head=False), False),
        ("bptt_K64_nockpt_B8_mib",  8,  lambda: LoopedRecurrentLM(V, D, H, FF, K=64, trunc=None, grad_ckpt=False, cosine_head=False), False),
        ("huginn_K64_tr4_B8_mib",   8,  lambda: LoopedRecurrentLM(V, D, H, FF, K=64, trunc=4, grad_ckpt=False, cosine_head=True),     False),
        ("dblock_2pass_B8_mib",     8,  lambda: SubwordDiffusionBlocksLM(V, D, H, FF, two_pass=True),                                 True),
        ("bptt_K32_nockpt_B16_mib", 16, lambda: LoopedRecurrentLM(V, D, H, FF, K=32, trunc=None, grad_ckpt=False, cosine_head=False), False),
        ("bptt_K64_nockpt_B16_mib", 16, lambda: LoopedRecurrentLM(V, D, H, FF, K=64, trunc=None, grad_ckpt=False, cosine_head=False), False),
        ("huginn_K64_tr4_B16_mib",  16, lambda: LoopedRecurrentLM(V, D, H, FF, K=64, trunc=4, grad_ckpt=False, cosine_head=True),     False),
        ("dblock_2pass_B16_mib",    16, lambda: SubwordDiffusionBlocksLM(V, D, H, FF, two_pass=True),                                 True),
    ]
    for k_name, bw, ctor_w, is_db_w in wall_specs:
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        try:
            mw = ctor_w().cuda()
            x_w = torch.randint(0, V, (bw, T), device="cuda")
            y_w = torch.randint(0, V, (bw, T), device="cuda")
            with torch.amp.autocast("cuda", dtype=torch.float16):
                if is_db_w:
                    loss_w, _, _ = mw.train_loss(x_w, y_w, cos, sin)
                else:
                    loss_w = F.cross_entropy(mw(x_w, cos, sin).view(-1, V), y_w.view(-1))
            loss_w.backward()
            mem_wall[k_name] = round(torch.cuda.max_memory_allocated() / 1e6, 1)
            del mw, loss_w, x_w, y_w
        except Exception as e:
            mem_wall[k_name] = f"OOM ({type(e).__name__}: {str(e)[:70]})"
        torch.cuda.empty_cache()
    print("UNCHECKPOINTED MEMORY WALL (D=320, T=256):", mem_wall, flush=True)

    results = {
        "gpu_name": torch.cuda.get_device_name(0),
        "so_sha256": hashlib.sha256(SO_PATH.read_bytes()).hexdigest(),
        "dataset": "WikiText-103 (Salesforce/wikitext b08601e04326c79dfdd32d625aee71d232d685c3)",
        "tokenizer_meta": meta,
        "config": {"V": V, "D": D, "H": H, "FF": FF, "T": T, "B": B,
                   "effective_bytes_per_seq": round(T * meta["test_bytes_per_token"], 1),
                   "budget_s_per_arm": args.budget_s, "seed": args.seed},
        "uncheckpointed_memory_wall_D320": mem_wall,
        "human_gold_wikitext103_genppl": {**gold_genppl, **gold_div},
        "arms": {},
    }

    t_all = time.time()
    for name, ctor, is_db, use_rat in arm_specs:
        if name not in selected:
            continue
        r = train_and_eval_arm(
            name, ctor(), is_db, use_rat, tr_ids, va_ids, te_ids,
            meta["valid_bytes_per_token"], meta["test_bytes_per_token"],
            args.budget_s, args.seed, B, T, cos, sin, driver, sigmas32, sigmas64,
            prompts, bpe_tok, judge_model, judge_tok, prompt_texts
        )
        results["arms"][name] = r
        # Save incrementally after each arm
        pathlib.Path(args.out).write_text(json.dumps(results, indent=2))

    results["rattle_proved_sass_launches"] = driver.launch_count
    results["rattle_proved_sass_elements"] = driver.elements_processed
    results["total_wall_s"] = round(time.time() - t_all, 1)
    pathlib.Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"STUDY_COMPLETE total_wall_s={results['total_wall_s']} sass_launches={driver.launch_count} sass_elems={driver.elements_processed:,}", flush=True)

if __name__ == "__main__":
    main()
