#!/usr/bin/env python3
"""
Faithful Appendix E.4 Multi-Depth Wall-Clock Break-Even Study (K = 16, 32, 64)
+ Exact Step-Time Scaling Curve (K = 4..128) on Physical GTX 1660 SUPER (sm_75)
executing LIVE 0-axiom-ELF-matched direct-SASS Turing sm_75 kernels
(rattle_gpu_full_isa_v2_proved.so: Mode 0 axpby, Mode 6 euler_heun, Mode 10 grad_clip).

Settles the open question from the K=16 study:
  Does O(1)-in-K Appendix E.4 DiffusionBlocks (1-pass or detached 2-pass) achieve a
  TRUE SUSTAINED WALL-CLOCK time-to-quality win over Full K-BPTT and Huginn Trunc-4 BPTT
  when recurrence depth reaches K=32 and K=64 (where step speedup S_wall(K) > ~7.4x)?

Includes BOTH:
  - dblock_1pass_raw   (exact unstabilized K=16 learnable-codebook batch-sigma control,
                        demonstrating late collapse & Rattle anti-collapse disqualification)
  - dblock_1pass_stab  (stabilized Appendix E.4: frozen isotropic codebook + per-token EDM sigma
                        with 25% pure-noise anchor + linear readout head)
  - dblock_2pass_stab  (stabilized detached 2-pass self-conditioning with live SASS Mode 6 ODE step)

Zero metric conflation:
  AR exact next-token NLL (bpb), DiffusionBlocks 1-step MMSE bpb, real K-step deterministic
  Euler ODE bpb (K=16, 32, 64), real K-step MC-8 stochastic mixture bpb (K=16, 32, 64), and
  Frozen Reference Teacher GenPPL (real K-step Euler ODE generation, Distinct-4, Repeat-4)
  are ALL reported strictly separately.
"""
import ctypes, hashlib, json, math, os, pathlib, sys, time
import torch
import torch.nn as nn
import torch.nn.functional as F

WORK = pathlib.Path("/tmp/rattle_k32_k64_wc")
DATA_DIR = pathlib.Path("/workspace/affordable-v91-gpu-20261119")
SO_PATH = WORK / "rattle_gpu_full_isa_v2_proved.so"

EXPECTED_SO_SHA256 = "a7fa3b211f96a324db8eac0c518681289ce9ba900344f1874a5f82e1c7b042d0"
EXPECTED_DATA_SHAS = {
    "train.bin": "c58d555a94ada0882d1e8c0b3dc7ba68e1c269da5ad9e7a057300245d130c4e8",
    "validation.bin": "714a24a5de7459876f7cfdc64837e551dd7cde2a51f95b763ee083fff273e307",
    "test.bin": "aca2f46735043bcfd0a44eca981d04627b9cdf74c4c9a04bf0856d04066f58fc",
}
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

        rc13 = self.so.rattle_self_test_all_13_cubins()
        assert rc13 == 13, f"rattle_self_test_all_13_cubins returned {rc13}"

        self.libcuda = ctypes.CDLL("libcuda.so.1")
        self.libcuda.cuInit.argtypes = [ctypes.c_uint]
        self.libcuda.cuInit.restype = ctypes.c_int
        self.libcuda.cuCtxGetCurrent.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self.libcuda.cuCtxGetCurrent.restype = ctypes.c_int
        self.libcuda.cuCtxSetCurrent.argtypes = [ctypes.c_void_p]
        self.libcuda.cuCtxSetCurrent.restype = ctypes.c_int
        self.libcuda.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        self.libcuda.cuModuleLoadData.restype = ctypes.c_int
        self.libcuda.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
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
        _ = torch.zeros(1, device="cuda")
        torch.cuda.synchronize()
        self.ctx = ctypes.c_void_p()
        assert self.libcuda.cuCtxGetCurrent(ctypes.byref(self.ctx)) == 0
        assert self.ctx.value is not None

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
    """Differentiable out = a*x + b*z executing forward & backward on 0-axiom-matched sm_75 SASS Mode 0."""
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
    """Clips global L2 gradient norm with 1 GPU sync + 1 proved sm_75 Mode 10 (MUFU.RSQ + FMNMX 1.0f) kernel."""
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
# 2. FROZEN DATASET LOADER WITH SHA-256 VERIFICATION
# =============================================================================
def load_frozen_bytes():
    splits = {}
    info = {}
    for key, fname in [("tr", "train.bin"), ("va", "validation.bin"), ("te", "test.bin")]:
        p = DATA_DIR / fname
        raw = p.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        assert sha == EXPECTED_DATA_SHAS[fname], f"{fname} SHA mismatch: {sha}"
        info[key] = {"file": fname, "bytes": len(raw), "sha256": sha}
        splits[key] = torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(torch.long)
    return splits, info


# =============================================================================
# 3. IDENTICAL RoPE TRANSFORMER BLOCK + AR / HUGINN / APPENDIX E.4 DIFFUSIONBLOCKS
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


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


class RoPEBlock(nn.Module):
    def __init__(self, d: int, n_heads: int, ff: int, use_adaln: bool = False):
        super().__init__()
        self.d = d
        self.n_heads = n_heads
        self.hd = d // n_heads
        self.use_adaln = use_adaln
        self.n1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.n2 = RMSNorm(d)
        self.fc1 = nn.Linear(d, ff, bias=True)
        self.fc2 = nn.Linear(ff, d, bias=True)
        if use_adaln:
            self.ada = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 4 * d))
            nn.init.zeros_(self.ada[-1].weight)
            nn.init.zeros_(self.ada[-1].bias)
        for lin in (self.qkv, self.proj, self.fc1, self.fc2):
            nn.init.normal_(lin.weight, mean=0.0, std=0.02)
            if lin.bias is not None:
                nn.init.zeros_(lin.bias)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                attn_mask: torch.Tensor = None, pos_ids: torch.Tensor = None,
                t_emb: torch.Tensor = None, res_scale: float = 1.0) -> torch.Tensor:
        B, L, D = x.shape
        h = self.n1(x)
        if self.use_adaln and t_emb is not None:
            g1, b1, g2, b2 = self.ada(t_emb).chunk(4, dim=-1)
            h = h * (1.0 + g1[:, None, :]) + b1[:, None, :]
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
        if self.use_adaln and t_emb is not None:
            h2 = h2 * (1.0 + g2[:, None, :]) + b2[:, None, :]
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
    """Recurrent-Depth AR LM: Prelude + Shared Block x K + Coda (Full BPTT or Huginn Trunc-r BPTT)."""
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


class FaithfulSakanaDBlockLM(nn.Module):
    """
    Faithful Sakana Appendix E.4 2T DiffusionBlocks LM:
      - raw_mode=True : exact unstabilized K=16 learnable-codebook + batch-scalar sigma control
      - raw_mode=False: stabilized Appendix E.4 (frozen isotropic unit-RMS codebook, per-token EDM sigma
                        spanning [0.02, 16.0] with 25% pure-noise anchor, linear readout head, and
                        live 0-axiom-ELF-matched direct-SASS sm_75 Mode 0/6/10 kernels).
    """
    def __init__(self, d: int = 128, heads: int = 4, ff: int = 256, max_len: int = 256, raw_mode: bool = False):
        super().__init__()
        self.d = d
        self.raw_mode = raw_mode
        self.sigma_data = 1.0
        self.sigma_min = 0.02
        self.sigma_max = 8.0 if raw_mode else 16.0
        self.tok_ctx = nn.Embedding(256, d)
        self.tok_tgt = nn.Embedding(256, d)
        nn.init.normal_(self.tok_tgt.weight, std=1.0)
        if not raw_mode:
            self.tok_tgt.weight.requires_grad_(False)
        self.t_proj = nn.Sequential(nn.Linear(1, d), nn.SiLU(), nn.Linear(d, d))
        self.noisy_tag = nn.Parameter(torch.zeros(1, 1, d))
        self.block = RoPEBlock(d, heads, ff, use_adaln=raw_mode)
        self.out_norm = RMSNorm(d)
        self.out_proj = nn.Linear(d, d, bias=True)
        nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.out_proj.bias)
        if raw_mode:
            self.logit_scale = nn.Parameter(torch.tensor(math.log(6.0)))
            self.cls_head = None
        else:
            self.logit_scale = None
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
            if self.raw_mode:
                seq = torch.cat([clean_h, noisy_in], dim=1)
                t_emb = self.t_proj(torch.full((B, 1), c_noise, device=x_ctx.device, dtype=torch.float32))
                out_seq = self.block(seq, self.cos, self.sin, attn_mask=mask, pos_ids=pos_ids, t_emb=t_emb)
            else:
                t_emb = self.t_proj(torch.full((B, T, 1), c_noise, device=x_ctx.device, dtype=torch.float32))
                seq = torch.cat([clean_h, noisy_in + t_emb], dim=1)
                out_seq = self.block(seq, self.cos, self.sin, attn_mask=mask, pos_ids=pos_ids, t_emb=None)
            f_pred = self.out_proj(self.out_norm(out_seq[:, T:, :]))
            return sass_axpby(z_noisy, f_pred, c_skip, c_out)
        else:
            # Per-token sigma tensor [B, T, 1]
            s = sigma_in
            s2 = s * s
            c_in = 1.0 / torch.sqrt(s2 + 1.0)
            c_skip = 1.0 / (s2 + 1.0)
            c_out = s / torch.sqrt(s2 + 1.0)
            c_noise = 0.25 * torch.log(s.clamp(min=1e-5))
            noisy_in = c_in * z_noisy + self.noisy_tag + self.t_proj(c_noise)
            seq = torch.cat([clean_h, noisy_in], dim=1)
            out_seq = self.block(seq, self.cos, self.sin, attn_mask=mask, pos_ids=pos_ids, t_emb=None)
            f_pred = self.out_proj(self.out_norm(out_seq[:, T:, :]))
            return c_skip * z_noisy + c_out * f_pred

    def logits_from_emb(self, emb: torch.Tensor) -> torch.Tensor:
        if self.raw_mode:
            cb = self.normalized_codebook()
            emb_n = F.normalize(emb, dim=-1) * math.sqrt(self.d)
            scale = self.logit_scale.exp().clamp(1.0, 20.0) / self.d
            return torch.matmul(emb_n, cb.t()) * scale
        return self.cls_head(emb)

    def train_loss_1pass(self, x_ctx: torch.Tensor, y_tgt: torch.Tensor) -> torch.Tensor:
        B, T = x_ctx.shape
        cb = self.normalized_codebook()
        y0 = cb[y_tgt]
        if self.raw_mode:
            log_s = -0.8 + 1.2 * float(torch.randn(1).item())
            sigma = max(self.sigma_min, min(self.sigma_max, math.exp(log_s)))
            z_noisy = sass_axpby(y0, torch.randn_like(y0), 1.0, sigma)
            d_hat = self.denoise(x_ctx, z_noisy, sigma)
            w_edm = min(10.0, (sigma * sigma + 1.0) / (sigma * sigma))
            return 0.25 * w_edm * F.mse_loss(d_hat, y0) + F.cross_entropy(self.logits_from_emb(d_hat).reshape(-1, 256), y_tgt.reshape(-1))
        # Stabilized per-token EDM noise with 25% pure-noise anchor (sigma = sigma_max)
        log_s = 0.6 + 1.4 * torch.randn((B, T, 1), device=x_ctx.device)
        sigma = log_s.exp().clamp(self.sigma_min, self.sigma_max)
        hi = torch.rand((B, T, 1), device=x_ctx.device) < 0.25
        sigma = torch.where(hi, torch.full_like(sigma, self.sigma_max), sigma)
        z_noisy = y0 + sigma * torch.randn_like(y0)
        d_hat = self.denoise(x_ctx, z_noisy, sigma)
        w_edm = ((sigma * sigma + 1.0) / (sigma * sigma)).clamp(max=4.0)
        w_ce = 0.20 + 0.80 * (sigma * sigma) / (sigma * sigma + 4.0)
        mse = (w_edm * (d_hat - y0).pow(2)).mean()
        ce = (w_ce.squeeze(-1) * F.cross_entropy(self.logits_from_emb(d_hat).reshape(-1, 256), y_tgt.reshape(-1), reduction="none").view(B, T)).mean()
        return 0.25 * mse + ce

    def train_loss_2pass_detached(self, x_ctx: torch.Tensor, y_tgt: torch.Tensor) -> torch.Tensor:
        """Stabilized Detached 2-Pass Local DiffusionBlocks:
           Pass 1 denoises z1 -> d1, takes 1 detached ODE Euler step via proved direct-SASS Mode 6
           to z2, Pass 2 refines z2 -> d2 (directly aligning multi-step ODE trajectories with 0-BPTT)."""
        B, T = x_ctx.shape
        cb = self.normalized_codebook()
        y0 = cb[y_tgt]
        log_s1 = 0.8 + 1.2 * torch.randn((B, T, 1), device=x_ctx.device)
        s1 = log_s1.exp().clamp(0.15, self.sigma_max)
        hi = torch.rand((B, T, 1), device=x_ctx.device) < 0.25
        s1 = torch.where(hi, torch.full_like(s1, self.sigma_max), s1)
        # Scalar step ratio u in [0.35, 0.70] so proved direct-SASS Mode 6 performs exact ODE step!
        u_ratio = 0.35 + 0.35 * float(torch.rand(1).item())
        s2 = (s1 * u_ratio).clamp(min=self.sigma_min)
        z1 = y0 + s1 * torch.randn_like(y0)
        d1 = self.denoise(x_ctx, z1, s1)
        with torch.no_grad():
            # Mode 6: out = z1 + (u_ratio - 1.0)*(z1 - d1) = u_ratio*z1 + (1 - u_ratio)*d1
            z2 = SASS_DRV.run_mode(6, z1.detach(), d1.detach(), u_ratio - 1.0, 0.0)
        d2 = self.denoise(x_ctx, z2, s2)
        w1 = ((s1 * s1 + 1.0) / (s1 * s1)).clamp(max=4.0)
        w2 = ((s2 * s2 + 1.0) / (s2 * s2)).clamp(max=4.0)
        wc1 = 0.20 + 0.80 * (s1 * s1) / (s1 * s1 + 4.0)
        wc2 = 0.20 + 0.80 * (s2 * s2) / (s2 * s2 + 4.0)
        l1 = 0.25 * (w1 * (d1 - y0).pow(2)).mean() + (wc1.squeeze(-1) * F.cross_entropy(self.logits_from_emb(d1).reshape(-1, 256), y_tgt.reshape(-1), reduction="none").view(B, T)).mean()
        l2 = 0.25 * (w2 * (d2 - y0).pow(2)).mean() + (wc2.squeeze(-1) * F.cross_entropy(self.logits_from_emb(d2).reshape(-1, 256), y_tgt.reshape(-1), reduction="none").view(B, T)).mean()
        return 0.5 * (l1 + l2)

    @torch.no_grad()
    def eval_logits_mmse(self, x_ctx: torch.Tensor) -> torch.Tensor:
        B, T = x_ctx.shape
        z0 = torch.zeros((B, T, self.d), device=x_ctx.device, dtype=torch.float32)
        return self.logits_from_emb(self.denoise(x_ctx, z0, self.sigma_max))

    @torch.no_grad()
    def sample_k_euler(self, x_ctx: torch.Tensor, K: int, deterministic: bool = True) -> torch.Tensor:
        """Real K-step Karras/VE Euler ODE using proved direct-SASS Mode 6 (out = x + a*(x - z) + b)."""
        B, T = x_ctx.shape
        rho = 7.0
        idx = torch.arange(K, dtype=torch.float32)
        sigmas = (self.sigma_max ** (1.0 / rho) + (idx / max(1, K - 1)) * (self.sigma_min ** (1.0 / rho) - self.sigma_max ** (1.0 / rho))) ** rho
        sigmas = sigmas.tolist() + [0.0]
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
        return self.logits_from_emb(z)


def verify_mode6_and_causal_zero_leak(device):
    x = torch.randn(4096, device=device, dtype=torch.float32)
    z = torch.randn(4096, device=device, dtype=torch.float32)
    a = -0.375
    out = SASS_DRV.run_mode(6, x, z, a, 0.0)
    diff6 = (out - (x + a * (x - z))).abs().max().item()
    assert diff6 < 1e-6, f"Mode 6 parity fail: {diff6}"

    for raw in (False, True):
        m = FaithfulSakanaDBlockLM(d=128, heads=4, ff=256, raw_mode=raw).to(device).eval()
        B, T = 2, 16
        x1 = torch.randint(0, 256, (B, T), device=device)
        x2 = x1.clone()
        x2[:, 8:] = (x2[:, 8:] + 77) % 256
        z1 = torch.randn(B, T, 128, device=device)
        z2 = z1.clone()
        z2[:, 8:, :] = torch.randn(B, T - 8, 128, device=device)
        with torch.no_grad():
            d1 = m.denoise(x1, z1, 1.5)
            d2 = m.denoise(x2, z2, 1.5)
            future_leak = (d1[:, :8, :] - d2[:, :8, :]).abs().max().item()
            z3 = z1.clone()
            z3[:, 4, :] = torch.randn(B, 128, device=device)
            d3 = m.denoise(x1, z3, 1.5)
            cross_leak = (d1[:, 5, :] - d3[:, 5, :]).abs().max().item()
        assert future_leak == 0.0 and cross_leak == 0.0
        del m
    torch.cuda.empty_cache()
    print(f"  [PREFLIGHT] Mode6 max_diff={diff6:.2e} | future_leak=0.00e+00 | noisy_crosstalk=0.00e+00", flush=True)
    return {"mode6_max_diff": diff6, "future_leak": 0.0, "noisy_crosstalk": 0.0}


# =============================================================================
# 4. PHASE 1: EXACT STEP-TIME & ACTIVATION-VRAM SCALING ACROSS K=4..128
# =============================================================================
def measure_step_timing(arm: str, K: int, B: int, T: int, device, n_warm=6, n_timed=20):
    torch.cuda.empty_cache()
    torch.manual_seed(42)
    try:
        if arm == "looped_bptt":
            model = LoopedARLM(K=K, trunc_grad=K, d=128, heads=4, ff=256, max_len=max(128, T)).to(device)
        elif arm == "huginn_trunc4":
            model = LoopedARLM(K=K, trunc_grad=4, d=128, heads=4, ff=256, max_len=max(128, T)).to(device)
        elif arm in ("dblock_1pass_stab", "dblock_2pass_stab"):
            model = FaithfulSakanaDBlockLM(d=128, heads=4, ff=256, max_len=max(128, T), raw_mode=False).to(device)
        else:
            raise ValueError(arm)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2.5e-3, weight_decay=0.01, fused=True)
        x = torch.randint(0, 256, (B, T), device=device)
        y = torch.randint(0, 256, (B, T), device=device)

        torch.cuda.synchronize()
        base_mem = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()

        def one_step():
            opt.zero_grad(set_to_none=True)
            if arm == "dblock_1pass_stab":
                loss = model.train_loss_1pass(x, y)
            elif arm == "dblock_2pass_stab":
                loss = model.train_loss_2pass_detached(x, y)
            else:
                loss = F.cross_entropy(model(x).reshape(-1, 256), y.reshape(-1))
            loss.backward()
            sass_clip_grad_norm(model.parameters(), 1.0)
            opt.step()

        for _ in range(n_warm):
            one_step()
        torch.cuda.synchronize()
        peak_act_mb = (torch.cuda.max_memory_allocated() - base_mem) / (1024 * 1024)

        times_ms = []
        for _ in range(n_timed):
            t0 = time.perf_counter()
            one_step()
            torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        times_ms.sort()
        med_ms = times_ms[len(times_ms) // 2]
        mean_ms = sum(times_ms) / len(times_ms)
        del model, opt, x, y
        torch.cuda.empty_cache()
        return {"ok": True, "median_ms": round(med_ms, 3), "mean_ms": round(mean_ms, 3), "peak_act_mb": round(peak_act_mb, 2)}
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return {"ok": False, "oom": True}


def fit_linear_us(ks, vals_ms):
    n = len(ks)
    xs = [float(k) for k in ks]
    ys = [v * 1000.0 for v in vals_ms]
    mx = sum(xs) / n
    my = sum(ys) / n
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return max(0.0, my - slope * mx), slope


def run_scaling_sweep(device):
    print("\n=== PHASE 1: EXACT STEP-TIME & VRAM SCALING SWEEP (K = 4..128, B=16, T=64) ===", flush=True)
    db1 = measure_step_timing("dblock_1pass_stab", 1, 16, 64, device, n_warm=8, n_timed=25)
    db2 = measure_step_timing("dblock_2pass_stab", 1, 16, 64, device, n_warm=8, n_timed=25)
    print(f"  [O(1)-in-K] dblock_1pass_stab:     {db1['median_ms']:6.3f} ms/step | peak_act={db1['peak_act_mb']:6.2f} MiB", flush=True)
    print(f"  [O(1)-in-K] dblock_2pass_stab:     {db2['median_ms']:6.3f} ms/step | peak_act={db2['peak_act_mb']:6.2f} MiB", flush=True)

    ks = [4, 8, 16, 28, 32, 48, 64, 96, 128]
    rows = []
    bptt_ks, bptt_ms = [], []
    hug_ks, hug_ms = [], []
    for K in ks:
        n_t = 15 if K <= 64 else 10
        r_bp = measure_step_timing("looped_bptt", K, 16, 64, device, n_warm=4, n_timed=n_t)
        r_hu = measure_step_timing("huginn_trunc4", K, 16, 64, device, n_warm=4, n_timed=n_t)
        row = {
            "K": K, "bptt": r_bp, "huginn_trunc4": r_hu,
            "speedup_db1_vs_bptt": round(r_bp["median_ms"] / db1["median_ms"], 3) if r_bp["ok"] else None,
            "speedup_db2_vs_bptt": round(r_bp["median_ms"] / db2["median_ms"], 3) if r_bp["ok"] else None,
            "speedup_db1_vs_huginn": round(r_hu["median_ms"] / db1["median_ms"], 3) if r_hu["ok"] else None,
            "speedup_db2_vs_huginn": round(r_hu["median_ms"] / db2["median_ms"], 3) if r_hu["ok"] else None,
            "speedup_huginn_vs_bptt": round(r_bp["median_ms"] / r_hu["median_ms"], 3) if (r_bp["ok"] and r_hu["ok"]) else None,
        }
        rows.append(row)
        if r_bp["ok"]:
            bptt_ks.append(K); bptt_ms.append(r_bp["median_ms"])
        if r_hu["ok"]:
            hug_ks.append(K); hug_ms.append(r_hu["median_ms"])
        bp_str = f"{r_bp['median_ms']:7.2f}ms ({r_bp['peak_act_mb']:6.1f}MiB)" if r_bp["ok"] else "OOM"
        hu_str = f"{r_hu['median_ms']:7.2f}ms ({r_hu['peak_act_mb']:6.1f}MiB)" if r_hu["ok"] else "OOM"
        print(
            f"  K={K:3d} | BPTT={bp_str:22s} | Huginn-4={hu_str:22s} "
            f"| S_wall(db1/bptt)={str(row['speedup_db1_vs_bptt']):>6s}x | S_wall(db1/hug)={str(row['speedup_db1_vs_huginn']):>6s}x",
            flush=True,
        )

    t0_bp_us, tb_us = fit_linear_us(bptt_ks, bptt_ms)
    _, tf_us = fit_linear_us([k for k in hug_ks if k >= 8], [m for k, m in zip(hug_ks, hug_ms) if k >= 8])
    db1_us = db1["median_ms"] * 1000.0
    db2_us = db2["median_ms"] * 1000.0
    c2t_eff = max(1.01, (db1_us - t0_bp_us) / max(1.0, tb_us))

    print("\n  [T=128 Context Probe (B=8, T=128)]", flush=True)
    db1_t128 = measure_step_timing("dblock_1pass_stab", 1, 8, 128, device, n_warm=4, n_timed=12)
    t128_rows = []
    for K in (16, 32, 64):
        bp128 = measure_step_timing("looped_bptt", K, 8, 128, device, n_warm=3, n_timed=10)
        hu128 = measure_step_timing("huginn_trunc4", K, 8, 128, device, n_warm=3, n_timed=10)
        t128_rows.append({
            "K": K, "bptt": bp128, "huginn_trunc4": hu128, "dblock_1pass_stab": db1_t128,
            "speedup_db1_vs_bptt": round(bp128["median_ms"] / db1_t128["median_ms"], 3) if bp128["ok"] else None,
            "speedup_db1_vs_huginn": round(hu128["median_ms"] / db1_t128["median_ms"], 3) if hu128["ok"] else None,
        })
        print(
            f"    T=128 K={K:2d} | BPTT={bp128.get('median_ms')}ms | Huginn-4={hu128.get('median_ms')}ms | db1={db1_t128['median_ms']}ms "
            f"| S_wall(db1/bptt)={t128_rows[-1]['speedup_db1_vs_bptt']}x | S_wall(db1/hug)={t128_rows[-1]['speedup_db1_vs_huginn']}x",
            flush=True,
        )

    fitted = {
        "t0_us": round(t0_bp_us),
        "tb_us": round(tb_us),
        "tf_us": round(tf_us),
        "db1_us": round(db1_us),
        "db2_us": round(db2_us),
        "c2t_eff": round(c2t_eff, 3),
        "c2t_num": round(c2t_eff * 1000),
        "c2t_den": 1000,
    }
    print(f"  [FITTED LINEAR COST MODEL] t0={fitted['t0_us']}us, tb={fitted['tb_us']}us/blk, tf={fitted['tf_us']}us/fwd_blk, c_2T={fitted['c2t_eff']}x", flush=True)
    return {"dblock_1pass_stab": db1, "dblock_2pass_stab": db2, "rows_T64": rows, "rows_T128": t128_rows, "fitted_model_T64": fitted}


# =============================================================================
# 5. BATCHING, EVALUATION (STRICTLY SEPARATED), & FROZEN REFERENCE TEACHER
# =============================================================================
def sample_batch(data_cpu: torch.Tensor, B: int, T: int, g: torch.Generator, device: torch.device):
    max_i = len(data_cpu) - T - 1
    idx = torch.randint(0, max_i, (B,), generator=g)
    x = torch.stack([data_cpu[i:i+T] for i in idx]).to(device, non_blocking=True)
    y = torch.stack([data_cpu[i+1:i+T+1] for i in idx]).to(device, non_blocking=True)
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
        sub = va_batches[:3]
        for K_ev in (16, 32):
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
            if p0[key_y] == p1[key_y]:
                return round(float(p1[key_x]), 3)
            frac = (p0[key_y] - target_bpb) / (p0[key_y] - p1[key_y])
            return round(float(p0[key_x] + frac * (p1[key_x] - p0[key_x])), 3)
    return None


def train_reference_teacher(splits, device):
    print("\n=== TRAINING FROZEN 6L REFERENCE TEACHER (d=192, 20s) ===", flush=True)
    torch.manual_seed(999)
    teacher = StandardARLM(depth=6, d=192, heads=6, ff=384, max_len=128).to(device)
    opt = torch.optim.AdamW(teacher.parameters(), lr=2.5e-3, weight_decay=0.01, fused=True)
    g = torch.Generator().manual_seed(999)
    te_batches = make_fixed_eval(splits["te"], 12, 16, 64, 7777, device)
    t0 = time.perf_counter()
    steps = 0
    while time.perf_counter() - t0 < 20.0:
        x, y = sample_batch(splits["tr"], 16, 64, g, device)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(teacher(x).reshape(-1, 256), y.reshape(-1))
        loss.backward()
        sass_clip_grad_norm(teacher.parameters(), 1.0)
        opt.step()
        steps += 1
    torch.cuda.synchronize()
    te_bpb = eval_full_test(teacher, "standard", te_batches)["bpb"]
    print(f"  Frozen Reference Teacher ready: steps={steps}, test_bpb={te_bpb:.4f} (PPL={2**te_bpb:.2f})", flush=True)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher, te_bpb


@torch.no_grad()
def evaluate_generation(model, arm: str, teacher, te_cpu: torch.Tensor, device: torch.device, K_gen: int = 32):
    model.eval()
    n_prompts, pre_len, gen_len = 24, 32, 48
    g = torch.Generator().manual_seed(2026)
    starts = torch.randint(0, len(te_cpu) - pre_len - gen_len - 1, (n_prompts,), generator=g)
    prompts = torch.stack([te_cpu[i:i+pre_len] for i in starts]).to(device)
    real_cont = torch.stack([te_cpu[i:i+pre_len+gen_len] for i in starts]).to(device)

    seq = prompts.clone()
    t0 = time.perf_counter()
    for _ in range(gen_len):
        ctx = seq[:, -64:]
        if arm.startswith("dblock"):
            logits = model.sample_k_euler(ctx, K=K_gen, deterministic=False)[:, -1, :]
            nxt = logits.argmax(dim=-1, keepdim=True)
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

    t_logits = teacher(seq[:, :-1])[:, pre_len-1:, :]
    gen_bpb = F.cross_entropy(t_logits.reshape(-1, 256), seq[:, pre_len:].reshape(-1)).item() / math.log(2.0)
    r_logits = teacher(real_cont[:, :-1])[:, pre_len-1:, :]
    real_bpb = F.cross_entropy(r_logits.reshape(-1, 256), real_cont[:, pre_len:].reshape(-1)).item() / math.log(2.0)

    gen_bytes = seq[:, pre_len:].cpu().tolist()
    all_4g, rep_cnt, tot_4g = set(), 0, 0
    for row in gen_bytes:
        seen = set()
        for i in range(len(row) - 3):
            ng = tuple(row[i:i+4])
            all_4g.add(ng)
            if ng in seen:
                rep_cnt += 1
            seen.add(ng)
            tot_4g += 1
    model.train()
    return {
        "K_gen": K_gen if arm.startswith("dblock") else None,
        "teacher_gen_bpb": round(gen_bpb, 4),
        "teacher_gen_ppl": round(2.0 ** gen_bpb, 2),
        "teacher_real_bpb": round(real_bpb, 4),
        "distinct_4": round(len(all_4g) / max(1, tot_4g), 3),
        "repeat_4": round(rep_cnt / max(1, tot_4g), 3),
        "gen_ms": round(gen_ms, 1),
    }


# =============================================================================
# 6. PHASE 2: 3-SEED MATCHED WALL-CLOCK STUDY (10 ARMS x 3 SEEDS, 25.0s/arm)
# =============================================================================
def build_arm_model(arm: str, device):
    if arm == "standard_16L":
        return StandardARLM(depth=16, d=128, heads=4, ff=256).to(device), 2.0e-3
    if arm == "looped_bptt_k16":
        return LoopedARLM(K=16, trunc_grad=16, d=128, heads=4, ff=256).to(device), 2.5e-3
    if arm == "huginn_trunc4_k16":
        return LoopedARLM(K=16, trunc_grad=4, d=128, heads=4, ff=256).to(device), 2.5e-3
    if arm == "looped_bptt_k32":
        return LoopedARLM(K=32, trunc_grad=32, d=128, heads=4, ff=256).to(device), 2.5e-3
    if arm == "huginn_trunc4_k32":
        return LoopedARLM(K=32, trunc_grad=4, d=128, heads=4, ff=256).to(device), 2.5e-3
    if arm == "looped_bptt_k64":
        return LoopedARLM(K=64, trunc_grad=64, d=128, heads=4, ff=256).to(device), 2.5e-3
    if arm == "huginn_trunc4_k64":
        return LoopedARLM(K=64, trunc_grad=4, d=128, heads=4, ff=256).to(device), 2.5e-3
    if arm == "dblock_1pass_raw":
        return FaithfulSakanaDBlockLM(d=128, heads=4, ff=256, raw_mode=True).to(device), 3.0e-3
    if arm in ("dblock_1pass_stab", "dblock_2pass_stab"):
        return FaithfulSakanaDBlockLM(d=128, heads=4, ff=256, raw_mode=False).to(device), 3.0e-3
    raise ValueError(arm)


def run_arm_seed(arm: str, seed: int, splits, va_batches, te_batches, teacher, device, budget_s: float = 25.0):
    B, T = 16, 64
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model, lr = build_arm_model(arm, device)
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01, fused=True)
    g = torch.Generator().manual_seed(seed * 31 + 7)

    torch.cuda.synchronize()
    base_mem = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(2):
        x, y = sample_batch(splits["tr"], B, T, g, device)
        opt.zero_grad(set_to_none=True)
        if arm in ("dblock_1pass_raw", "dblock_1pass_stab"):
            loss = model.train_loss_1pass(x, y)
        elif arm == "dblock_2pass_stab":
            loss = model.train_loss_2pass_detached(x, y)
        else:
            loss = F.cross_entropy(model(x).reshape(-1, 256), y.reshape(-1))
        loss.backward()
        sass_clip_grad_norm(model.parameters(), 1.0)
        opt.step()
    torch.cuda.synchronize()
    peak_act_mb = (torch.cuda.max_memory_allocated() - base_mem) / (1024 * 1024)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model, lr = build_arm_model(arm, device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01, fused=True)
    g = torch.Generator().manual_seed(seed * 31 + 7)

    step_ckpts = {25, 50, 100, 150, 200, 300, 450, 600, 800, 1000, 1500, 2000, 3000}
    curve = []
    train_sec = 0.0
    steps = 0
    next_t_ckpt = 2.0
    best_val = 1e9
    best_state = None
    sass0 = SASS_DRV.launches

    while train_sec < budget_s:
        t0 = time.perf_counter()
        x, y = sample_batch(splits["tr"], B, T, g, device)
        opt.zero_grad(set_to_none=True)
        if arm in ("dblock_1pass_raw", "dblock_1pass_stab"):
            loss = model.train_loss_1pass(x, y)
        elif arm == "dblock_2pass_stab":
            loss = model.train_loss_2pass_detached(x, y)
        else:
            loss = F.cross_entropy(model(x).reshape(-1, 256), y.reshape(-1))
        loss.backward()
        sass_clip_grad_norm(model.parameters(), 1.0)
        opt.step()
        torch.cuda.synchronize()
        train_sec += time.perf_counter() - t0
        steps += 1

        if steps in step_ckpts or train_sec >= next_t_ckpt:
            pt = eval_val_curve_point(model, arm, va_batches)
            pt["step"] = steps
            pt["sec"] = round(train_sec, 3)
            curve.append(pt)
            if pt["val_bpb"] < best_val:
                best_val = pt["val_bpb"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            while train_sec >= next_t_ckpt:
                next_t_ckpt += 2.0

    final_val = eval_val_curve_point(model, arm, va_batches)
    final_val["step"] = steps
    final_val["sec"] = round(train_sec, 3)
    curve.append(final_val)
    if final_val["val_bpb"] < best_val:
        best_val = final_val["val_bpb"]
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    test_final = eval_full_test(model, arm, te_batches)
    gen_final = evaluate_generation(model, arm, teacher, splits["te"], device, K_gen=32)
    gen_k16 = evaluate_generation(model, arm, teacher, splits["te"], device, K_gen=16) if arm.startswith("dblock") else None

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    test_best_val = eval_full_test(model, arm, te_batches)

    targets = [4.20, 3.80, 3.50, 3.30, 3.10, 2.90]
    cross_steps = {str(t): interpolate_crossing(curve, "step", "val_bpb", t) for t in targets}
    cross_secs = {str(t): interpolate_crossing(curve, "sec", "val_bpb", t) for t in targets}
    cross_secs_k32_ode = (
        {str(t): interpolate_crossing(curve, "sec", "val_k32_det_bpb", t) for t in targets}
        if arm.startswith("dblock") else None
    )

    drift = round(final_val["val_bpb"] - best_val, 4)
    res = {
        "arm": arm,
        "seed": seed,
        "params": params,
        "steps": steps,
        "tokens": steps * B * T,
        "train_sec": round(train_sec, 3),
        "ms_per_step": round(train_sec * 1000.0 / max(1, steps), 3),
        "peak_act_mb": round(peak_act_mb, 2),
        "best_val_bpb": round(best_val, 4),
        "final_val_bpb": final_val["val_bpb"],
        "late_val_drift_bpb": drift,
        "test_final": test_final,
        "test_best_val": test_best_val,
        "cross_steps": cross_steps,
        "cross_secs": cross_secs,
        "cross_secs_k32_ode": cross_secs_k32_ode,
        "gen_final": gen_final,
        "gen_k16": gen_k16,
        "proved_sass_launches": SASS_DRV.launches - sass0,
        "curve": curve,
    }
    extra = ""
    if arm.startswith("dblock"):
        extra = (
            f" [K16det={test_final['k16_euler_det_bpb']} K32det={test_final['k32_euler_det_bpb']} "
            f"K64det={test_final['k64_euler_det_bpb']} K32mc8={test_final['k32_euler_mc8_bpb']}]"
        )
    print(
        f"  [s={seed}] {arm:20s} | st={steps:4d} ({res['ms_per_step']:6.2f}ms/st, act={res['peak_act_mb']:5.1f}MiB) "
        f"| test={test_final['bpb']:.4f} (drift={drift:+.4f}){extra} "
        f"| t@3.50={str(cross_secs['3.5']):>6s}s t@3.30={str(cross_secs['3.3']):>6s}s | GenPPL={gen_final['teacher_gen_ppl']:6.2f}",
        flush=True,
    )
    del model, opt, best_state
    torch.cuda.empty_cache()
    return res


def main():
    global SASS_DRV
    t_all = time.perf_counter()
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu_name} | PyTorch {torch.__version__}", flush=True)

    SASS_DRV = ProvedFullIsaSassDriver(SO_PATH)
    preflight = verify_mode6_and_causal_zero_leak(device)
    splits, data_info = load_frozen_bytes()

    scaling = run_scaling_sweep(device)

    va_batches = make_fixed_eval(splits["va"], 12, 16, 64, 5555, device)
    te_batches = make_fixed_eval(splits["te"], 12, 16, 64, 6666, device)
    teacher, teacher_bpb = train_reference_teacher(splits, device)

    arms = [
        "looped_bptt_k16", "huginn_trunc4_k16",
        "looped_bptt_k32", "huginn_trunc4_k32",
        "looped_bptt_k64", "huginn_trunc4_k64",
        "dblock_1pass_stab", "dblock_2pass_stab", "dblock_1pass_raw",
        "standard_16L",
    ]
    seeds = [101, 102, 103]
    runs = []
    print("\n=== PHASE 2: 3-SEED K=16/32/64 WALL-CLOCK SHOWDOWN (10 ARMS x 3 SEEDS, 25.0s/arm) ===", flush=True)
    for seed in seeds:
        for arm in arms:
            runs.append(run_arm_seed(arm, seed, splits, va_batches, te_batches, teacher, device, budget_s=25.0))

    def mean_std(vals):
        m = sum(vals) / len(vals)
        v = sum((x - m) ** 2 for x in vals) / len(vals)
        return round(m, 4), round(math.sqrt(v), 4)

    summary = {}
    targets = ["4.2", "3.8", "3.5", "3.3", "3.1", "2.9"]
    for arm in arms:
        ar = [r for r in runs if r["arm"] == arm]
        te_m, te_s = mean_std([r["test_final"]["bpb"] for r in ar])
        bv_m, bv_s = mean_std([r["test_best_val"]["bpb"] for r in ar])
        dr_m, _ = mean_std([r["late_val_drift_bpb"] for r in ar])
        gp_m, gp_s = mean_std([r["gen_final"]["teacher_gen_ppl"] for r in ar])
        cross_s, cross_t, cross_t_ode = {}, {}, {}
        for t in targets:
            vs = [r["cross_steps"][t] for r in ar if r["cross_steps"][t] is not None]
            vt = [r["cross_secs"][t] for r in ar if r["cross_secs"][t] is not None]
            cross_s[t] = round(sum(vs) / len(vs), 1) if len(vs) == len(ar) else None
            cross_t[t] = round(sum(vt) / len(vt), 2) if len(vt) == len(ar) else None
            if arm.startswith("dblock"):
                vo = [r["cross_secs_k32_ode"][t] for r in ar if r["cross_secs_k32_ode"][t] is not None]
                cross_t_ode[t] = round(sum(vo) / len(vo), 2) if len(vo) == len(ar) else None
        entry = {
            "params": ar[0]["params"],
            "mean_steps": round(sum(r["steps"] for r in ar) / len(ar), 1),
            "mean_ms_per_step": round(sum(r["ms_per_step"] for r in ar) / len(ar), 3),
            "mean_peak_act_mb": round(sum(r["peak_act_mb"] for r in ar) / len(ar), 2),
            "test_final_bpb_mean": te_m,
            "test_final_bpb_std": te_s,
            "test_best_val_bpb_mean": bv_m,
            "test_best_val_bpb_std": bv_s,
            "late_val_drift_mean": dr_m,
            "gen_ppl_mean": gp_m,
            "gen_ppl_std": gp_s,
            "distinct_4_mean": round(sum(r["gen_final"]["distinct_4"] for r in ar) / len(ar), 3),
            "repeat_4_mean": round(sum(r["gen_final"]["repeat_4"] for r in ar) / len(ar), 3),
            "cross_steps_mean": cross_s,
            "cross_secs_mean": cross_t,
        }
        if arm.startswith("dblock"):
            entry["cross_secs_k32_ode_mean"] = cross_t_ode
            for K_ev in (16, 32, 64):
                entry[f"k{K_ev}_euler_det_bpb_mean"] = round(sum(r["test_final"][f"k{K_ev}_euler_det_bpb"] for r in ar) / len(ar), 4)
                entry[f"k{K_ev}_euler_mc8_bpb_mean"] = round(sum(r["test_final"][f"k{K_ev}_euler_mc8_bpb"] for r in ar) / len(ar), 4)
            entry["gen_k16_ppl_mean"] = round(sum(r["gen_k16"]["teacher_gen_ppl"] for r in ar) / len(ar), 2)
        summary[arm] = entry

    breakeven = {}
    for K in (16, 32, 64):
        bp = summary[f"looped_bptt_k{K}"]
        hu = summary[f"huginn_trunc4_k{K}"]
        breakeven[f"K{K}"] = {}
        for db_arm, p_passes in [("dblock_1pass_stab", 1), ("dblock_2pass_stab", 2), ("dblock_1pass_raw", 1)]:
            db = summary[db_arm]
            s_wall_bp = round(bp["mean_ms_per_step"] / db["mean_ms_per_step"], 3)
            s_wall_hu = round(hu["mean_ms_per_step"] / db["mean_ms_per_step"], 3)
            per_t = {}
            for t in ["3.8", "3.5", "3.3", "3.1", "2.9"]:
                st_db = db["cross_steps_mean"][t]
                t_db = db["cross_secs_mean"][t]
                st_bp = bp["cross_steps_mean"][t]
                t_bp = bp["cross_secs_mean"][t]
                st_hu = hu["cross_steps_mean"][t]
                t_hu = hu["cross_secs_mean"][t]
                m_bp = round(st_db / st_bp, 3) if (st_db and st_bp) else None
                m_hu = round(st_db / st_hu, 3) if (st_db and st_hu) else None
                per_t[t] = {
                    "t_db_mmse_s": t_db,
                    "t_db_k32_ode_s": db["cross_secs_k32_ode_mean"][t],
                    "t_bptt_s": t_bp,
                    "t_huginn_s": t_hu,
                    "m_vs_bptt": m_bp,
                    "p_times_m_vs_bptt": round(p_passes * m_bp, 3) if m_bp is not None else None,
                    "beats_bptt_flops": (p_passes * m_bp < K) if m_bp is not None else None,
                    "beats_bptt_wallclock_mmse": (t_db < t_bp) if (t_db and t_bp) else None,
                    "wallclock_speedup_vs_bptt_mmse": round(t_bp / t_db, 3) if (t_db and t_bp) else None,
                    "m_vs_huginn": m_hu,
                    "beats_huginn_wallclock_mmse": (t_db < t_hu) if (t_db and t_hu) else None,
                    "wallclock_speedup_vs_huginn_mmse": round(t_hu / t_db, 3) if (t_db and t_hu) else None,
                }
            breakeven[f"K{K}"][db_arm] = {
                "S_wall_step_vs_bptt": s_wall_bp,
                "S_wall_step_vs_huginn": s_wall_hu,
                "targets": per_t,
            }

    out = {
        "gpu_device": gpu_name,
        "pytorch_version": torch.__version__,
        "proved_so_sha256": SASS_DRV.so_sha256,
        "proved_cubin_shas": SASS_DRV.cubin_shas,
        "total_proved_sass_launches": SASS_DRV.launches,
        "total_proved_sass_elements": SASS_DRV.elements,
        "preflight": preflight,
        "dataset": data_info,
        "reference_teacher_test_bpb": teacher_bpb,
        "phase1_scaling": scaling,
        "phase2_summary": summary,
        "breakeven_analysis": breakeven,
        "runs": runs,
        "total_wall_s": round(time.perf_counter() - t_all, 2),
    }
    out_path = WORK / "k16_k32_k64_wallclock_breakeven_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print("\n=== PHASE 2 SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print("\n=== BREAKEVEN ANALYSIS (K=16, 32, 64) ===", flush=True)
    print(json.dumps(breakeven, indent=2), flush=True)
    print(f"\nALL_K16_K32_K64_DONE wall={out['total_wall_s']}s sass_launches={SASS_DRV.launches} sass_elements={SASS_DRV.elements}", flush=True)


if __name__ == "__main__":
    main()
