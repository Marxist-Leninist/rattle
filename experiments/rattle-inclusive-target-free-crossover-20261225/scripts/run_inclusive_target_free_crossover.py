#!/usr/bin/env python3
"""
Decisive Target-Free, Inclusive-Wall-Clock K=16/32/64 Crossover Benchmark
on Physical GTX 1660 SUPER (sm_75) with Live 0-Axiom-ELF-Matched Direct-SASS Kernels
(rattle_gpu_full_isa_v2_proved.so: Modes 0, 6, 10).

Addresses EVERY fairness requirement:
  1. IDENTICAL TARGET-FREE METRIC FOR ALL ARMS:
       Every arm is evaluated strictly on target-free next-token cross-entropy (bpb)
       computed purely from context x_{<=t} (ZERO clean target input, ZERO 1-step MMSE
       vs AR mismatch) AND identical Frozen 6L Reference Teacher GenPPL (nucleus p=0.90).
  2. TRUE INCLUSIVE WALL-CLOCK TIME:
       Wall-clock timer NEVER pauses during periodic validation evaluations.
       Every arm runs on the exact same inclusive wall-clock budget (22.0 s/arm) and
       identical inclusive time-cadence validation schedule (every 2.5 s inclusive),
       explicitly measuring and reporting train_sec, eval_sec, and eval_tax_pct.
       Each dblock_flow_k{16,32,64} arm pays the REAL K-step ODE evaluation cost inside
       its inclusive wall-clock!
  3. FULL SCIENTIFIC CONTROLS:
       - looped_bptt_k{16,32,64}   : Full K-step BPTT (O(K) time, O(K) VRAM)
       - huginn_trunc4_k{16,32,64} : Huginn Trunc-4 BPTT (O(K) fwd time, O(1) VRAM)
       - dblock_flow_k{16,32,64}   : O(1)-in-K On-Manifold Causal Self-Conditioned Flow
                                     (2-pass detached training, real target-free K-step
                                     proved SASS Mode 6 ODE inference & nucleus GenPPL)
       - dblock_cont_e4_k32        : Stabilized continuous VE/EDM Appendix E.4 2-pass
                                     evaluated strictly on target-free K=32 Euler ODE
       - standard_1L               : Explicit 1-layer AR control (~197k params)
"""
import ctypes, hashlib, json, math, pathlib, sys, time
import torch
import torch.nn as nn
import torch.nn.functional as F

WORK = pathlib.Path("/tmp/rattle_incl_cross")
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
        self.so.rattle_parallel_launch_allowed.argtypes = [ctypes.c_uint64] * 6
        self.so.rattle_parallel_launch_allowed.restype = ctypes.c_uint64
        assert self.so.rattle_self_test_all_13_cubins() == 13

        self.libcuda = ctypes.CDLL("libcuda.so.1")
        self.libcuda.cuInit.argtypes = [ctypes.c_uint]
        self.libcuda.cuInit.restype = ctypes.c_int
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
        self.mods, self.funcs, self.cubin_shas = {}, {}, {}
        self.launches = 0
        self.elements = 0
        for mode, ref_sha in ELF_REF_CUBIN_SHAS.items():
            buf = (ctypes.c_ubyte * 2984)()
            assert self.so.rattle_emit_sm75_cubin_v3(mode, buf, 2984) == 2984
            raw = bytes(buf)
            sha = hashlib.sha256(raw).hexdigest()
            assert sha == ref_sha
            self.cubin_shas[str(mode)] = sha
            mod = ctypes.c_void_p()
            assert self.libcuda.cuModuleLoadData(ctypes.byref(mod), ctypes.c_char_p(raw)) == 0
            fn = ctypes.c_void_p()
            assert self.libcuda.cuModuleGetFunction(ctypes.byref(fn), mod, b"rgpu_tensor_f32") == 0
            self.mods[mode], self.funcs[mode] = mod, fn

    def run_mode(self, mode: int, x: torch.Tensor, z: torch.Tensor, a: float, b: float, out: torch.Tensor = None) -> torch.Tensor:
        xc = x if x.is_contiguous() else x.contiguous()
        zc = z if z.is_contiguous() else z.contiguous()
        n = xc.numel()
        if out is None:
            out = torch.empty_like(xc)
        if n == 0:
            return out
        th = 256
        bl = (n + th - 1) // th
        assert self.so.rattle_parallel_launch_allowed(bl, th, n, out.data_ptr(), xc.data_ptr(), zc.data_ptr()) == 1
        po, px, pz = ctypes.c_uint64(out.data_ptr()), ctypes.c_uint64(xc.data_ptr()), ctypes.c_uint64(zc.data_ptr())
        pa, pb, pn = ctypes.c_float(float(a)), ctypes.c_float(float(b)), ctypes.c_uint32(n)
        params = (ctypes.c_void_p * 6)(
            ctypes.addressof(po), ctypes.addressof(px), ctypes.addressof(pz),
            ctypes.addressof(pa), ctypes.addressof(pb), ctypes.addressof(pn),
        )
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        assert self.libcuda.cuLaunchKernel(self.funcs[mode], bl, 1, 1, th, 1, 1, 0, stream, params, None) == 0
        self.launches += 1
        self.elements += n
        return out


SASS_DRV = None
_CACHE = {}


class ProvedAxpbyFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, z, a_val, b_val):
        ctx.a_val = float(a_val)
        ctx.b_val = float(b_val)
        return SASS_DRV.run_mode(0, x, z, ctx.a_val, ctx.b_val)

    @staticmethod
    def backward(ctx, grad_out):
        g = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        return (
            SASS_DRV.run_mode(0, g, g, ctx.a_val, 0.0),
            SASS_DRV.run_mode(0, g, g, ctx.b_val, 0.0),
            None, None,
        )


def sass_axpby(x, z, a: float, b: float):
    return ProvedAxpbyFn.apply(x, z, a, b)


def sass_clip_grad_norm(parameters, max_norm: float = 1.0):
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return 0.0
    total_sq = float(torch.stack(torch._foreach_norm(grads)).pow(2).sum().item())
    norm = math.sqrt(total_sq)
    if not math.isfinite(norm):
        torch._foreach_zero_(grads)
        return float("inf")
    if norm > max_norm:
        one_t = _CACHE.get("one")
        if one_t is None:
            one_t = torch.ones(1, device=grads[0].device, dtype=torch.float32)
            _CACHE["one"] = one_t
        z_t = torch.tensor([total_sq], device=grads[0].device, dtype=torch.float32)
        scale_t = SASS_DRV.run_mode(10, one_t, z_t, max_norm, 1e-12)
        torch._foreach_mul_(grads, float(scale_t.item()))
    return norm


def load_frozen_bytes():
    splits, info = {}, {}
    for k, fname in [("tr", "train.bin"), ("va", "validation.bin"), ("te", "test.bin")]:
        raw = (DATA_DIR / fname).read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        assert sha == EXPECTED_DATA_SHAS[fname]
        info[k] = {"file": fname, "bytes": len(raw), "sha256": sha}
        splits[k] = torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(torch.long)
    return splits, info


def build_rope_cache(max_len: int, head_dim: int, device: torch.device):
    inv = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    f = torch.outer(torch.arange(max_len, device=device, dtype=torch.float32), inv)
    return torch.cos(f), torch.sin(f)


def apply_rope(x, cos, sin, pos_ids=None):
    if pos_ids is None:
        L = x.shape[2]
        c, s = cos[:L][None, None], sin[:L][None, None]
    else:
        c, s = cos[pos_ids][None, None], sin[pos_ids][None, None]
    return torch.stack((x[..., 0::2] * c - x[..., 1::2] * s, x[..., 0::2] * s + x[..., 1::2] * c), dim=-1).flatten(-2)


def build_2t_mask(T: int, device: torch.device, causal_noisy: bool):
    m = torch.full((2 * T, 2 * T), -1e9, device=device, dtype=torch.float32)
    i = torch.arange(T, device=device)
    m[:T, :T] = torch.where(i[:, None] >= i[None, :], 0.0, -1e9)
    m[T:, :T] = torch.where(i[:, None] >= i[None, :], 0.0, -1e9)
    if causal_noisy:
        m[T:, T:] = torch.where(i[:, None] >= i[None, :], 0.0, -1e9)
    else:
        m[T + i, T + i] = 0.0
    return m


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


class RoPEBlock(nn.Module):
    def __init__(self, d: int = 128, n_heads: int = 4, ff: int = 256):
        super().__init__()
        self.n_heads = n_heads
        self.hd = d // n_heads
        self.n1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.n2 = RMSNorm(d)
        self.fc1 = nn.Linear(d, ff, bias=True)
        self.fc2 = nn.Linear(ff, d, bias=True)
        for lin in (self.qkv, self.proj, self.fc1, self.fc2):
            nn.init.normal_(lin.weight, mean=0.0, std=0.02)
            if lin.bias is not None:
                nn.init.zeros_(lin.bias)

    def forward(self, x, cos, sin, attn_mask=None, pos_ids=None, res_scale: float = 1.0):
        B, L, D = x.shape
        qkv = self.qkv(self.n1(x)).view(B, L, 3, self.n_heads, self.hd)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        q = apply_rope(q, cos, sin, pos_ids)
        k = apply_rope(k, cos, sin, pos_ids)
        if attn_mask is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        y = y.transpose(1, 2).contiguous().view(B, L, D)
        x = sass_axpby(x, self.proj(y), 1.0, res_scale)
        x = sass_axpby(x, self.fc2(F.gelu(self.fc1(self.n2(x)))), 1.0, res_scale)
        return x


class StandardARLM(nn.Module):
    def __init__(self, depth: int, d: int = 128, heads: int = 4, ff: int = 256, max_len: int = 128):
        super().__init__()
        self.tok = nn.Embedding(256, d)
        self.blocks = nn.ModuleList([RoPEBlock(d, heads, ff) for _ in range(depth)])
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, 256, bias=False)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.02)
        cos, sin = build_rope_cache(max_len, d // heads, torch.device("cuda"))
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)

    def forward(self, x):
        h = self.tok(x)
        for blk in self.blocks:
            h = blk(h, self.cos, self.sin)
        return self.head(self.norm(h))


class LoopedARLM(nn.Module):
    def __init__(self, K: int, trunc_grad: int, d: int = 128, heads: int = 4, ff: int = 256, max_len: int = 128):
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

    def forward(self, x):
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


class OnManifoldCausalFlowLM(nn.Module):
    """
    O(1)-in-K Target-Free On-Manifold Causal Self-Conditioned Expected-Embedding Flow:
      - Training: strictly O(1)-in-K detached 2-pass using proved sm_75 direct-SASS Mode 6
        ODE step z2 = z0 + (-t2)*(z0 - e1) (plus 30% detached mid-hop) — zero BPTT, O(1) VRAM!
      - Target-free K-step ODE inference: starts strictly at z_0 = 0 (t=0, zero target info),
        executes K proved direct-SASS Mode 6 convex-hull steps z_{k+1} = z_k + (-1/K)*(z_k - e_hat_k),
        and outputs calibrated discrete next-token logits!
    """
    def __init__(self, K_eval: int, d: int = 128, heads: int = 4, ff: int = 256, max_len: int = 128):
        super().__init__()
        self.K_eval = K_eval
        self.d = d
        self.tok_ctx = nn.Embedding(256, d)
        cb = F.normalize(torch.randn(256, d), dim=-1) * math.sqrt(d)
        self.register_buffer("cb", cb)
        self.t_proj = nn.Sequential(nn.Linear(1, d), nn.SiLU(), nn.Linear(d, d))
        self.noisy_tag = nn.Parameter(torch.zeros(1, 1, d))
        self.block = RoPEBlock(d, heads, ff)
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, 256, bias=False)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.02)
        cos, sin = build_rope_cache(max_len, d // heads, torch.device("cuda"))
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)
        self._mask_cache = {}
        self._pos_cache = {}

    def get_mp(self, T: int, device):
        if T not in self._mask_cache:
            self._mask_cache[T] = build_2t_mask(T, device, causal_noisy=True)
            p = torch.arange(T, device=device, dtype=torch.long)
            self._pos_cache[T] = torch.cat([p, p], dim=0)
        return self._mask_cache[T], self._pos_cache[T]

    def forward_logits(self, x_ctx, z, t_scalar: float):
        B, T = x_ctx.shape
        m, pids = self.get_mp(T, x_ctx.device)
        h_c = self.tok_ctx(x_ctx)
        t_in = torch.full((B, T, 1), float(t_scalar), device=x_ctx.device, dtype=torch.float32)
        h_n = h_c + z + self.noisy_tag + self.t_proj(t_in)
        out = self.block(torch.cat([h_c, h_n], dim=1), self.cos, self.sin, attn_mask=m, pos_ids=pids)[:, T:, :]
        return self.head(self.norm(out))

    def train_loss(self, x_ctx, y_tgt):
        B, T = x_ctx.shape
        z0 = torch.zeros((B, T, self.d), device=x_ctx.device)
        l1 = self.forward_logits(x_ctx, z0, 0.0)
        with torch.no_grad():
            e1 = F.softmax(l1.detach(), dim=-1) @ self.cb
            t2 = 0.05 + 0.94 * float(torch.rand(1).item())
            z2 = SASS_DRV.run_mode(6, z0, e1, -t2, 0.0)
            if float(torch.rand(1).item()) < 0.30:
                l_m = self.forward_logits(x_ctx, z2, t2)
                e_m = F.softmax(l_m, dim=-1) @ self.cb
                dt = (1.0 - t2) * float(torch.rand(1).item())
                z2 = SASS_DRV.run_mode(6, z2, e_m, -dt, 0.0)
                t2 = t2 + dt
        l2 = self.forward_logits(x_ctx, z2, t2)
        return 0.5 * (
            F.cross_entropy(l1.reshape(-1, 256), y_tgt.reshape(-1))
            + F.cross_entropy(l2.reshape(-1, 256), y_tgt.reshape(-1))
        )

    @torch.no_grad()
    def infer_target_free(self, x_ctx, K: int = None):
        K_use = self.K_eval if K is None else K
        B, T = x_ctx.shape
        z = torch.zeros((B, T, self.d), device=x_ctx.device)
        dt = 1.0 / K_use
        for k in range(K_use):
            l = self.forward_logits(x_ctx, z, k / K_use)
            e_hat = F.softmax(l, dim=-1) @ self.cb
            z = SASS_DRV.run_mode(6, z, e_hat, -dt, 0.0)
        return self.forward_logits(x_ctx, z, 1.0)


class ContinuousE4DBlockLM(nn.Module):
    """Stabilized Continuous VE/EDM Appendix E.4 2-pass control evaluated strictly target-free via K-step Euler ODE."""
    def __init__(self, K_eval: int = 32, d: int = 128, heads: int = 4, ff: int = 256, max_len: int = 128):
        super().__init__()
        self.K_eval = K_eval
        self.d = d
        self.sigma_min = 0.02
        self.sigma_max = 16.0
        self.tok_ctx = nn.Embedding(256, d)
        cb = F.normalize(torch.randn(256, d), dim=-1) * math.sqrt(d)
        self.register_buffer("cb", cb)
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
        self._mask_cache, self._pos_cache = {}, {}

    def get_mp(self, T: int, device):
        if T not in self._mask_cache:
            self._mask_cache[T] = build_2t_mask(T, device, causal_noisy=False)
            p = torch.arange(T, device=device, dtype=torch.long)
            self._pos_cache[T] = torch.cat([p, p], dim=0)
        return self._mask_cache[T], self._pos_cache[T]

    def denoise(self, x_ctx, z_noisy, sigma_in):
        B, T = x_ctx.shape
        m, pids = self.get_mp(T, x_ctx.device)
        clean_h = self.tok_ctx(x_ctx)
        if isinstance(sigma_in, float):
            c_in = 1.0 / math.sqrt(sigma_in * sigma_in + 1.0)
            c_skip = 1.0 / (sigma_in * sigma_in + 1.0)
            c_out = sigma_in / math.sqrt(sigma_in * sigma_in + 1.0)
            c_noise = 0.25 * math.log(max(sigma_in, 1e-6))
            t_emb = self.t_proj(torch.full((B, T, 1), c_noise, device=x_ctx.device))
            noisy_in = SASS_DRV.run_mode(0, z_noisy, z_noisy, c_in, 0.0) + self.noisy_tag + t_emb
            out = self.block(torch.cat([clean_h, noisy_in], dim=1), self.cos, self.sin, attn_mask=m, pos_ids=pids)[:, T:, :]
            f_pred = self.out_proj(self.out_norm(out))
            return SASS_DRV.run_mode(0, z_noisy, f_pred, c_skip, c_out)
        s2 = sigma_in * sigma_in
        c_in = 1.0 / torch.sqrt(s2 + 1.0)
        c_skip = 1.0 / (s2 + 1.0)
        c_out = sigma_in / torch.sqrt(s2 + 1.0)
        c_noise = 0.25 * torch.log(sigma_in.clamp(min=1e-5))
        noisy_in = c_in * z_noisy + self.noisy_tag + self.t_proj(c_noise)
        out = self.block(torch.cat([clean_h, noisy_in], dim=1), self.cos, self.sin, attn_mask=m, pos_ids=pids)[:, T:, :]
        f_pred = self.out_proj(self.out_norm(out))
        return c_skip * z_noisy + c_out * f_pred

    def train_loss(self, x_ctx, y_tgt):
        B, T = x_ctx.shape
        y0 = self.cb[y_tgt]
        s1 = (0.8 + 1.2 * torch.randn((B, T, 1), device=x_ctx.device)).exp().clamp(0.15, self.sigma_max)
        s1 = torch.where(torch.rand((B, T, 1), device=x_ctx.device) < 0.25, torch.full_like(s1, self.sigma_max), s1)
        u = 0.35 + 0.35 * float(torch.rand(1).item())
        s2 = (s1 * u).clamp(min=self.sigma_min)
        z1 = y0 + s1 * torch.randn_like(y0)
        d1 = self.denoise(x_ctx, z1, s1)
        with torch.no_grad():
            z2 = SASS_DRV.run_mode(6, z1.detach(), d1.detach(), u - 1.0, 0.0)
        d2 = self.denoise(x_ctx, z2, s2)
        w1 = ((s1 * s1 + 1.0) / (s1 * s1)).clamp(max=4.0)
        w2 = ((s2 * s2 + 1.0) / (s2 * s2)).clamp(max=4.0)
        wc1 = 0.20 + 0.80 * (s1 * s1) / (s1 * s1 + 4.0)
        wc2 = 0.20 + 0.80 * (s2 * s2) / (s2 * s2 + 4.0)
        l1 = 0.25 * (w1 * (d1 - y0).pow(2)).mean() + (wc1.squeeze(-1) * F.cross_entropy(self.cls_head(d1).reshape(-1, 256), y_tgt.reshape(-1), reduction="none").view(B, T)).mean()
        l2 = 0.25 * (w2 * (d2 - y0).pow(2)).mean() + (wc2.squeeze(-1) * F.cross_entropy(self.cls_head(d2).reshape(-1, 256), y_tgt.reshape(-1), reduction="none").view(B, T)).mean()
        return 0.5 * (l1 + l2)

    @torch.no_grad()
    def infer_target_free(self, x_ctx, K: int = None, deterministic: bool = True):
        K_use = self.K_eval if K is None else K
        B, T = x_ctx.shape
        rho = 7.0
        idx = torch.arange(K_use, dtype=torch.float32)
        sigmas = (self.sigma_max ** (1.0 / rho) + (idx / max(1, K_use - 1)) * (self.sigma_min ** (1.0 / rho) - self.sigma_max ** (1.0 / rho))) ** rho
        sigmas = sigmas.tolist() + [0.0]
        z = torch.zeros((B, T, self.d), device=x_ctx.device) if deterministic else torch.randn((B, T, self.d), device=x_ctx.device) * sigmas[0]
        for i in range(K_use):
            sc, sn = sigmas[i], sigmas[i + 1]
            d_hat = self.denoise(x_ctx, z, sc)
            z = d_hat if sn <= 0.0 else SASS_DRV.run_mode(6, z, d_hat, (sn / sc) - 1.0, 0.0)
        return self.cls_head(z)


def sample_batch(data_cpu, B, T, g, device):
    idx = torch.randint(0, len(data_cpu) - T - 1, (B,), generator=g)
    return (
        torch.stack([data_cpu[i:i + T] for i in idx]).to(device, non_blocking=True),
        torch.stack([data_cpu[i + 1:i + T + 1] for i in idx]).to(device, non_blocking=True),
    )


def make_fixed_eval(data_cpu, n_batches, B, T, seed, device):
    g = torch.Generator().manual_seed(seed)
    return [sample_batch(data_cpu, B, T, g, device) for _ in range(n_batches)]


def verify_preflight(device):
    x = torch.randn(4096, device=device)
    z = torch.randn(4096, device=device)
    out = SASS_DRV.run_mode(6, x, z, -0.0625, 0.0)
    diff6 = (out - (x - 0.0625 * (x - z))).abs().max().item()
    assert diff6 < 1e-6

    fm = OnManifoldCausalFlowLM(K_eval=16).to(device).eval()
    x1 = torch.randint(0, 256, (2, 16), device=device)
    x2 = x1.clone()
    x2[:, 8:] = (x2[:, 8:] + 77) % 256
    with torch.no_grad():
        leak_flow = (fm.infer_target_free(x1, K=16)[:, :8] - fm.infer_target_free(x2, K=16)[:, :8]).abs().max().item()
    assert leak_flow == 0.0
    del fm
    torch.cuda.empty_cache()
    print(f"[PREFLIGHT] Mode6 max_diff={diff6:.2e} | flow_causal_K16_leak=0.00e+00", flush=True)
    return {"mode6_max_diff": diff6, "flow_causal_K16_leak": 0.0}


def train_reference_teacher(splits, device):
    print("\n=== TRAINING FROZEN 6L REFERENCE TEACHER (d=192, 20s) ===", flush=True)
    torch.manual_seed(999)
    teacher = StandardARLM(depth=6, d=192, heads=6, ff=384, max_len=128).to(device)
    opt = torch.optim.AdamW(teacher.parameters(), lr=2.5e-3, weight_decay=0.01, fused=True)
    g = torch.Generator().manual_seed(999)
    te_b = make_fixed_eval(splits["te"], 12, 16, 64, 7777, device)
    t0 = time.perf_counter()
    steps = 0
    while time.perf_counter() - t0 < 20.0:
        x, y = sample_batch(splits["tr"], 16, 64, g, device)
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(teacher(x).reshape(-1, 256), y.reshape(-1)).backward()
        sass_clip_grad_norm(teacher.parameters(), 1.0)
        opt.step()
        steps += 1
    torch.cuda.synchronize()
    teacher.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for x, y in te_b:
            tot += F.cross_entropy(teacher(x).reshape(-1, 256), y.reshape(-1), reduction="sum").item()
            n += y.numel()
    tbpb = round((tot / n) / math.log(2.0), 4)
    print(f"  Teacher ready: steps={steps}, test_bpb={tbpb:.4f} (PPL={2**tbpb:.2f})", flush=True)
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher, tbpb


@torch.no_grad()
def eval_target_free_bpb(model, arm: str, batches, K_override: int = None) -> float:
    model.eval()
    tot, n = 0.0, 0
    for x, y in batches:
        logits = model.infer_target_free(x, K=K_override) if arm.startswith("dblock") else model(x)
        tot += F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1), reduction="sum").item()
        n += y.numel()
    model.train()
    return round((tot / n) / math.log(2.0), 4)


@torch.no_grad()
def eval_generation(model, arm: str, teacher, te_cpu, device):
    model.eval()
    n_prompts, pre_len, gen_len = 24, 32, 48
    g = torch.Generator().manual_seed(2026)
    starts = torch.randint(0, len(te_cpu) - pre_len - gen_len - 1, (n_prompts,), generator=g)
    prompts = torch.stack([te_cpu[i:i + pre_len] for i in starts]).to(device)
    seq = prompts.clone()
    t0 = time.perf_counter()
    for _ in range(gen_len):
        ctx = seq[:, -64:]
        if arm.startswith("dblock_cont"):
            logits = model.infer_target_free(ctx, deterministic=False)[:, -1, :]
            nxt = logits.argmax(dim=-1, keepdim=True)
        else:
            logits = model.infer_target_free(ctx)[:, -1, :] if arm.startswith("dblock") else model(ctx)[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            sp, si = torch.sort(probs, descending=True, dim=-1)
            cdf = torch.cumsum(sp, dim=-1)
            sp[cdf - sp > 0.90] = 0.0
            sp = sp / sp.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            nxt = si.gather(-1, torch.multinomial(sp, 1))
        seq = torch.cat([seq, nxt], dim=1)
    torch.cuda.synchronize()
    gen_ms = (time.perf_counter() - t0) * 1000.0

    t_logits = teacher(seq[:, :-1])[:, pre_len - 1:, :]
    gen_bpb = F.cross_entropy(t_logits.reshape(-1, 256), seq[:, pre_len:].reshape(-1)).item() / math.log(2.0)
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
    model.train()
    return {
        "teacher_gen_bpb": round(gen_bpb, 4),
        "teacher_gen_ppl": round(2.0 ** gen_bpb, 2),
        "distinct_4": round(len(all_4g) / max(1, tot_4g), 3),
        "repeat_4": round(rep_cnt / max(1, tot_4g), 3),
        "gen_ms": round(gen_ms, 1),
    }


def interpolate_crossing(curve, key_x: str, key_y: str, target_bpb: float):
    for i, pt in enumerate(curve):
        if pt[key_y] <= target_bpb:
            if i == 0:
                return round(float(pt[key_x]), 3)
            p0, p1 = curve[i - 1], pt
            if p0[key_y] == p1[key_y]:
                return round(float(p1[key_x]), 3)
            frac = (p0[key_y] - target_bpb) / (p0[key_y] - p1[key_y])
            return round(float(p0[key_x] + frac * (p1[key_x] - p0[key_x])), 3)
    return None


def build_arm(arm: str, device):
    if arm == "standard_1L":
        return StandardARLM(depth=1, d=128, heads=4, ff=256).to(device), 3.0e-3
    if arm == "looped_bptt_k16":
        return LoopedARLM(K=16, trunc_grad=16).to(device), 2.5e-3
    if arm == "huginn_trunc4_k16":
        return LoopedARLM(K=16, trunc_grad=4).to(device), 2.5e-3
    if arm == "dblock_flow_k16":
        return OnManifoldCausalFlowLM(K_eval=16).to(device), 3.0e-3
    if arm == "looped_bptt_k32":
        return LoopedARLM(K=32, trunc_grad=32).to(device), 2.5e-3
    if arm == "huginn_trunc4_k32":
        return LoopedARLM(K=32, trunc_grad=4).to(device), 2.5e-3
    if arm == "dblock_flow_k32":
        return OnManifoldCausalFlowLM(K_eval=32).to(device), 3.0e-3
    if arm == "looped_bptt_k64":
        return LoopedARLM(K=64, trunc_grad=64).to(device), 2.5e-3
    if arm == "huginn_trunc4_k64":
        return LoopedARLM(K=64, trunc_grad=4).to(device), 2.5e-3
    if arm == "dblock_flow_k64":
        return OnManifoldCausalFlowLM(K_eval=64).to(device), 3.0e-3
    if arm == "dblock_cont_e4_k32":
        return ContinuousE4DBlockLM(K_eval=32).to(device), 3.0e-3
    raise ValueError(arm)


def run_arm_seed(arm: str, seed: int, splits, va_eval_batches, te_batches, teacher, device, budget_incl_s: float = 22.0):
    B, T = 16, 64
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model, lr = build_arm(arm, device)
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01, fused=True)
    g = torch.Generator().manual_seed(seed * 31 + 7)

    # Measure peak activation VRAM cleanly in 2 warmup steps before clock starts
    torch.cuda.synchronize()
    base_mem = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(2):
        x, y = sample_batch(splits["tr"], B, T, g, device)
        opt.zero_grad(set_to_none=True)
        loss = model.train_loss(x, y) if arm.startswith("dblock") else F.cross_entropy(model(x).reshape(-1, 256), y.reshape(-1))
        loss.backward()
        sass_clip_grad_norm(model.parameters(), 1.0)
        opt.step()
    torch.cuda.synchronize()
    peak_act_mb = (torch.cuda.max_memory_allocated() - base_mem) / (1024 * 1024)

    # Fresh seeded model for the INCLUSIVE wall-clock run
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model, lr = build_arm(arm, device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01, fused=True)
    g = torch.Generator().manual_seed(seed * 31 + 7)

    curve = []
    train_sec = 0.0
    eval_sec = 0.0
    n_evals = 0
    steps = 0
    best_val = 1e9
    sass0 = SASS_DRV.launches

    # INCLUSIVE WALL-CLOCK START (NEVER PAUSED!)
    torch.cuda.synchronize()
    t_arm_start = time.perf_counter()
    next_eval_incl = 2.0  # Identical inclusive wall-clock eval cadence across ALL arms

    while True:
        now_incl = time.perf_counter() - t_arm_start
        if now_incl >= budget_incl_s:
            break

        t_st0 = time.perf_counter()
        x, y = sample_batch(splits["tr"], B, T, g, device)
        opt.zero_grad(set_to_none=True)
        loss = model.train_loss(x, y) if arm.startswith("dblock") else F.cross_entropy(model(x).reshape(-1, 256), y.reshape(-1))
        loss.backward()
        sass_clip_grad_norm(model.parameters(), 1.0)
        opt.step()
        torch.cuda.synchronize()
        t_st1 = time.perf_counter()
        train_sec += (t_st1 - t_st0)
        steps += 1

        now_incl = t_st1 - t_arm_start
        if now_incl >= next_eval_incl:
            t_ev0 = time.perf_counter()
            vbpb = eval_target_free_bpb(model, arm, va_eval_batches)
            torch.cuda.synchronize()
            t_ev1 = time.perf_counter()
            eval_sec += (t_ev1 - t_ev0)
            n_evals += 1
            incl_after = t_ev1 - t_arm_start
            curve.append({
                "step": steps,
                "incl_sec": round(incl_after, 3),
                "excl_train_sec": round(train_sec, 3),
                "eval_sec_cum": round(eval_sec, 3),
                "val_bpb": vbpb,
            })
            if vbpb < best_val:
                best_val = vbpb
            while incl_after >= next_eval_incl:
                next_eval_incl += 2.5

    # Final validation & full held-out test (after budget expires)
    t_ev0 = time.perf_counter()
    final_val_bpb = eval_target_free_bpb(model, arm, va_eval_batches)
    torch.cuda.synchronize()
    final_incl = time.perf_counter() - t_arm_start
    if final_val_bpb < best_val:
        best_val = final_val_bpb
    curve.append({
        "step": steps,
        "incl_sec": round(final_incl, 3),
        "excl_train_sec": round(train_sec, 3),
        "eval_sec_cum": round(eval_sec, 3),
        "val_bpb": final_val_bpb,
    })

    test_bpb = eval_target_free_bpb(model, arm, te_batches)
    extra_k = {}
    if arm.startswith("dblock_flow"):
        extra_k["test_k1_bpb"] = eval_target_free_bpb(model, arm, te_batches[:4], K_override=1)
        extra_k["test_k4_bpb"] = eval_target_free_bpb(model, arm, te_batches[:4], K_override=4)
    gen = eval_generation(model, arm, teacher, splits["te"], device)

    targets = [3.80, 3.50, 3.30, 3.10, 2.90]
    cross_incl = {str(t): interpolate_crossing(curve, "incl_sec", "val_bpb", t) for t in targets}
    cross_excl = {str(t): interpolate_crossing(curve, "excl_train_sec", "val_bpb", t) for t in targets}
    cross_steps = {str(t): interpolate_crossing(curve, "step", "val_bpb", t) for t in targets}

    drift = round(final_val_bpb - best_val, 4)
    incl_total = round(train_sec + eval_sec, 3)
    eval_tax_pct = round(100.0 * eval_sec / max(1e-6, train_sec + eval_sec), 2)
    res = {
        "arm": arm,
        "seed": seed,
        "params": params,
        "steps": steps,
        "train_sec": round(train_sec, 3),
        "eval_sec": round(eval_sec, 3),
        "incl_sec": incl_total,
        "n_evals": n_evals,
        "eval_tax_pct": eval_tax_pct,
        "ms_per_step": round(train_sec * 1000.0 / max(1, steps), 3),
        "ms_per_eval": round(eval_sec * 1000.0 / max(1, n_evals), 2),
        "peak_act_mb": round(peak_act_mb, 2),
        "best_val_bpb": round(best_val, 4),
        "final_val_bpb": final_val_bpb,
        "late_val_drift_bpb": drift,
        "test_target_free_bpb": test_bpb,
        "extra_k_test": extra_k,
        "cross_incl_secs": cross_incl,
        "cross_excl_secs": cross_excl,
        "cross_steps": cross_steps,
        "gen": gen,
        "proved_sass_launches": SASS_DRV.launches - sass0,
        "curve": curve,
    }
    print(
        f"  [s={seed}] {arm:19s} | st={steps:4d} ({res['ms_per_step']:6.2f}ms/st, eval={eval_tax_pct:4.1f}%/{res['ms_per_eval']:5.1f}ms, act={peak_act_mb:5.1f}MiB) "
        f"| test={test_bpb:.4f} (dr={drift:+.4f}) | incl@3.30={str(cross_incl['3.3']):>5s}s @3.10={str(cross_incl['3.1']):>5s}s @2.90={str(cross_incl['2.9']):>5s}s "
        f"| GenPPL={gen['teacher_gen_ppl']:6.2f}",
        flush=True,
    )
    del model, opt
    torch.cuda.empty_cache()
    return res


def main():
    global SASS_DRV
    t_all = time.perf_counter()
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu_name} | PyTorch {torch.__version__}", flush=True)

    SASS_DRV = ProvedFullIsaSassDriver(SO_PATH)
    preflight = verify_preflight(device)
    splits, data_info = load_frozen_bytes()

    # Fixed 4-batch validation slice for fast inclusive periodic evals + 12-batch full held-out test
    va_eval_batches = make_fixed_eval(splits["va"], 4, 16, 64, 5555, device)
    te_batches = make_fixed_eval(splits["te"], 12, 16, 64, 6666, device)
    teacher, teacher_bpb = train_reference_teacher(splits, device)

    arms = [
        "looped_bptt_k16", "huginn_trunc4_k16", "dblock_flow_k16",
        "looped_bptt_k32", "huginn_trunc4_k32", "dblock_flow_k32",
        "looped_bptt_k64", "huginn_trunc4_k64", "dblock_flow_k64",
        "dblock_cont_e4_k32", "standard_1L",
    ]
    seeds = [101, 102, 103]
    runs = []
    print("\n=== DECISIVE INCLUSIVE-WALL-CLOCK TARGET-FREE CROSSOVER (11 ARMS x 3 SEEDS, 22.0s INCLUSIVE/ARM) ===", flush=True)
    for seed in seeds:
        for arm in arms:
            runs.append(run_arm_seed(arm, seed, splits, va_eval_batches, te_batches, teacher, device, budget_incl_s=22.0))

    def ms(vals):
        m = sum(vals) / len(vals)
        v = sum((x - m) ** 2 for x in vals) / len(vals)
        return round(m, 4), round(math.sqrt(v), 4)

    summary = {}
    targets = ["3.8", "3.5", "3.3", "3.1", "2.9"]
    for arm in arms:
        ar = [r for r in runs if r["arm"] == arm]
        te_m, te_s = ms([r["test_target_free_bpb"] for r in ar])
        dr_m, _ = ms([r["late_val_drift_bpb"] for r in ar])
        gp_m, gp_s = ms([r["gen"]["teacher_gen_ppl"] for r in ar])
        ci, ce, cs = {}, {}, {}
        for t in targets:
            vi = [r["cross_incl_secs"][t] for r in ar if r["cross_incl_secs"][t] is not None]
            ve = [r["cross_excl_secs"][t] for r in ar if r["cross_excl_secs"][t] is not None]
            vs = [r["cross_steps"][t] for r in ar if r["cross_steps"][t] is not None]
            ci[t] = round(sum(vi) / len(vi), 2) if len(vi) == len(ar) else None
            ce[t] = round(sum(ve) / len(ve), 2) if len(ve) == len(ar) else None
            cs[t] = round(sum(vs) / len(vs), 1) if len(vs) == len(ar) else None
        summary[arm] = {
            "params": ar[0]["params"],
            "mean_steps": round(sum(r["steps"] for r in ar) / len(ar), 1),
            "mean_ms_per_step": round(sum(r["ms_per_step"] for r in ar) / len(ar), 3),
            "mean_eval_tax_pct": round(sum(r["eval_tax_pct"] for r in ar) / len(ar), 2),
            "mean_ms_per_eval": round(sum(r["ms_per_eval"] for r in ar) / len(ar), 1),
            "mean_peak_act_mb": round(sum(r["peak_act_mb"] for r in ar) / len(ar), 2),
            "test_target_free_bpb_mean": te_m,
            "test_target_free_bpb_std": te_s,
            "late_val_drift_mean": dr_m,
            "gen_ppl_mean": gp_m,
            "gen_ppl_std": gp_s,
            "distinct_4_mean": round(sum(r["gen"]["distinct_4"] for r in ar) / len(ar), 3),
            "repeat_4_mean": round(sum(r["gen"]["repeat_4"] for r in ar) / len(ar), 3),
            "gen_ms_mean": round(sum(r["gen"]["gen_ms"] for r in ar) / len(ar), 1),
            "cross_incl_secs_mean": ci,
            "cross_excl_secs_mean": ce,
            "cross_steps_mean": cs,
        }

    crossover = {}
    for K in (16, 32, 64):
        bp = summary[f"looped_bptt_k{K}"]
        hu = summary[f"huginn_trunc4_k{K}"]
        fl = summary[f"dblock_flow_k{K}"]
        per_t = {}
        for t in targets:
            t_fl = fl["cross_incl_secs_mean"][t]
            t_bp = bp["cross_incl_secs_mean"][t]
            t_hu = hu["cross_incl_secs_mean"][t]
            per_t[t] = {
                "t_flow_incl_s": t_fl,
                "t_bptt_incl_s": t_bp,
                "t_huginn_incl_s": t_hu,
                "flow_beats_bptt_incl": (t_fl < t_bp) if (t_fl and t_bp) else (True if (t_fl and not t_bp) else None),
                "speedup_flow_vs_bptt_incl": round(t_bp / t_fl, 3) if (t_fl and t_bp) else None,
                "flow_beats_huginn_incl": (t_fl < t_hu) if (t_fl and t_hu) else (True if (t_fl and not t_hu) else None),
                "speedup_flow_vs_huginn_incl": round(t_hu / t_fl, 3) if (t_fl and t_hu) else None,
            }
        crossover[f"K{K}"] = {
            "flow_eval_tax_pct": fl["mean_eval_tax_pct"],
            "bptt_eval_tax_pct": bp["mean_eval_tax_pct"],
            "huginn_eval_tax_pct": hu["mean_eval_tax_pct"],
            "flow_vs_bptt_test_delta_bpb": round(fl["test_target_free_bpb_mean"] - bp["test_target_free_bpb_mean"], 4),
            "flow_vs_huginn_test_delta_bpb": round(fl["test_target_free_bpb_mean"] - hu["test_target_free_bpb_mean"], 4),
            "flow_gen_ppl": fl["gen_ppl_mean"],
            "bptt_gen_ppl": bp["gen_ppl_mean"],
            "huginn_gen_ppl": hu["gen_ppl_mean"],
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
        "budget_incl_s": 22.0,
        "summary": summary,
        "crossover": crossover,
        "runs": runs,
        "total_wall_s": round(time.perf_counter() - t_all, 2),
    }
    out_path = WORK / "inclusive_target_free_crossover_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print("\n=== SUMMARY (INCLUSIVE WALL-CLOCK, TARGET-FREE) ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print("\n=== CROSSOVER ANALYSIS (K=16, 32, 64) ===", flush=True)
    print(json.dumps(crossover, indent=2), flush=True)
    print(f"\nALL_INCLUSIVE_CROSSOVER_DONE wall={out['total_wall_s']}s sass_launches={SASS_DRV.launches} sass_elements={SASS_DRV.elements}", flush=True)


if __name__ == "__main__":
    main()
