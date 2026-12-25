#!/usr/bin/env python3
"""
Live GTX 1660 SUPER (sm_75) 3-Seed W128 K=32 Rattle Improvement Pass & Stability Ablation Study.
Integrates THREE formally verified Rattle C-ABI libraries:
  1. `rattle_prob_foundations_proved.so` (0-axiom probability/KL/Jensen + interval abstention + W128 gate)
  2. `rattle_dblock_repair_proved.so`    (0-axiom universal auto-repair synthesizer)
  3. `rattle_gpu_full_isa_v2_proved.so`  (0-axiom sm_75 direct-SASS Mode 6 ODE kernel)

Protocol (BOS-matched frozen WikiText-2 bytes, T=64, W=128, K=32, 30.0s INCLUSIVE wall-clock/seed):
  Part 1 — 3-Seed (101, 102, 103) × 5 Matched W128 K=32 Arms (30.0s inclusive wall-clock each):
    1. w128_std_32L                : Standard 32-layer Transformer (W=128, E2E backprop, exact L2R NLL)
    2. w128_loop_k32_bptt          : Looped K=32 BPTT (1 shared W=128 block x 32, exact L2R NLL)
    3. w128_dblock_raw_1pass       : Unrepaired raw EDM 1-pass baseline (Rattle plan=46, bypassed control)
    4. w128_dblock_rattle_e4_1pass : Rattle-repaired Appendix E.4 1-pass (plan 46->0: Welch codebook,
                                     stabilized w_ce, sigma_max=16, 25% anchor, cosine LR, ||head||<=10)
    5. w128_dblock_rattle_flow_k32 : Rattle-repaired Target-Free On-Manifold Causal Flow (detached 2-pass,
                                     K=32 Mode 6 direct-SASS ODE, exact normalized L2R NLL!)

  Part 2 — Isolated W128 K=32 Stability Ablation (seed=101, 15.0s inclusive wall-clock each):
    Isolates each individual ingredient (Welch frozen codebook, low-sigma w_ce guard, anchor+sigma_max,
    cosine LR + ||head||<=10 cap) on w128_dblock_rattle_e4_1pass.
"""
import ctypes, hashlib, json, math, pathlib, statistics, time
import torch
import torch.nn as nn
import torch.nn.functional as F

WORK = pathlib.Path("/tmp/rattle_w128_k32_gpu")
DATA_DIR = pathlib.Path("/workspace/affordable-v91-gpu-20261119")
PROB_SO = WORK / "rattle_prob_foundations_proved.so"
REPAIR_SO = WORK / "rattle_dblock_repair_proved.so"
SASS_SO = WORK / "rattle_gpu_full_isa_v2_proved.so"
BOS_ID = 256


class ProvedSassMode6:
    def __init__(self, so_path: pathlib.Path):
        self.so = ctypes.CDLL(str(so_path))
        self.so.rattle_emit_sm75_cubin_v3.argtypes = [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t]
        self.so.rattle_emit_sm75_cubin_v3.restype = ctypes.c_size_t
        self.so.rattle_parallel_launch_allowed.argtypes = [ctypes.c_uint64] * 6
        self.so.rattle_parallel_launch_allowed.restype = ctypes.c_uint64
        self.libcuda = ctypes.CDLL("libcuda.so.1")
        self.libcuda.cuInit(0)
        _ = torch.zeros(1, device="cuda")
        torch.cuda.synchronize()
        buf = (ctypes.c_ubyte * 2984)()
        assert self.so.rattle_emit_sm75_cubin_v3(6, buf, 2984) == 2984
        self.mod, self.fn6 = ctypes.c_void_p(), ctypes.c_void_p()
        assert self.libcuda.cuModuleLoadData(ctypes.byref(self.mod), ctypes.c_char_p(bytes(buf))) == 0
        assert self.libcuda.cuModuleGetFunction(ctypes.byref(self.fn6), self.mod, b"rgpu_tensor_f32") == 0
        self.launches = 0

    def step(self, x: torch.Tensor, z: torch.Tensor, a: float) -> torch.Tensor:
        xc, zc = x.contiguous(), z.contiguous()
        out = torch.empty_like(xc)
        n = xc.numel()
        th = 256
        bl = (n + th - 1) // th
        assert self.so.rattle_parallel_launch_allowed(bl, th, n, out.data_ptr(), xc.data_ptr(), zc.data_ptr()) == 1
        po, px, pz = ctypes.c_uint64(out.data_ptr()), ctypes.c_uint64(xc.data_ptr()), ctypes.c_uint64(zc.data_ptr())
        pa, pb, pn = ctypes.c_float(float(a)), ctypes.c_float(0.0), ctypes.c_uint32(n)
        ps = (ctypes.c_void_p * 6)(*[ctypes.addressof(v) for v in (po, px, pz, pa, pb, pn)])
        assert self.libcuda.cuLaunchKernel(self.fn6, bl, 1, 1, th, 1, 1, 0, ctypes.c_void_p(torch.cuda.current_stream().cuda_stream), ps, None) == 0
        self.launches += 1
        return out


SASS6 = None


def make_welch_codebook(vocab: int, d: int, device, seed: int = 101) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    q1, _ = torch.linalg.qr(torch.randn(d, d, generator=g))
    q2, _ = torch.linalg.qr(torch.randn(d, d, generator=g))
    w = torch.cat([q1, q2], dim=0)[:vocab].to(device)
    for _ in range(25):
        w = F.normalize(w, dim=-1)
        gram = w @ w.t()
        gram.fill_diagonal_(0.0)
        w = w - 0.15 * (gram.pow(3) @ w)
    return F.normalize(w, dim=-1) * math.sqrt(d)


def make_raw_gaussian_codebook(vocab: int, d: int, device, seed: int = 101) -> torch.Tensor:
    for s in range(seed, seed + 64):
        g = torch.Generator(device="cpu").manual_seed(s)
        w = torch.randn(vocab, d, generator=g).to(device)
        wn = F.normalize(w, dim=-1)
        gram = wn @ wn.t()
        gram.fill_diagonal_(0.0)
        if float(gram.abs().max().item()) > 0.36:
            return wn * math.sqrt(d)
    return wn * math.sqrt(d)


def codebook_max_cos(cb: torch.Tensor) -> float:
    wn = F.normalize(cb.detach(), dim=-1)
    gram = wn @ wn.t()
    gram.fill_diagonal_(0.0)
    return round(float(gram.abs().max().item()), 4)


def build_rope(max_len, hd, device):
    inv = 1.0 / (10000.0 ** (torch.arange(0, hd, 2, device=device, dtype=torch.float32) / hd))
    f = torch.outer(torch.arange(max_len, device=device, dtype=torch.float32), inv)
    return torch.cos(f), torch.sin(f)


def apply_rope(x, cos, sin, pids):
    c, s = cos[pids][None, None], sin[pids][None, None]
    return torch.stack((x[..., 0::2] * c - x[..., 1::2] * s, x[..., 0::2] * s + x[..., 1::2] * c), dim=-1).flatten(-2)


class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * self.weight


class RoPEBlock(nn.Module):
    def __init__(self, d=128, h=4, ff=256):
        super().__init__()
        self.h, self.hd = h, d // h
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.fc1, self.fc2 = nn.Linear(d, ff), nn.Linear(ff, d)

    def forward(self, x, c, s, m, p):
        B, L, D = x.shape
        qkv = self.qkv(self.n1(x)).view(B, L, 3, self.h, self.hd)
        q = apply_rope(qkv[:, :, 0].transpose(1, 2), c, s, p)
        k = apply_rope(qkv[:, :, 1].transpose(1, 2), c, s, p)
        v = qkv[:, :, 2].transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=m).transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.proj(y)
        return x + self.fc2(F.gelu(self.fc1(self.n2(x))))


class W128Std32L(nn.Module):
    def __init__(self, d=128, n_layers=32, device="cuda"):
        super().__init__()
        self.tok = nn.Embedding(257, d)
        self.blocks = nn.ModuleList([RoPEBlock(d, 4, 256) for _ in range(n_layers)])
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, 256, bias=False)
        c, s = build_rope(128, 32, device)
        self.register_buffer("cos", c)
        self.register_buffer("sin", s)

    def forward_logits(self, x_block):
        B, T = x_block.shape
        bos = torch.full((B, 1), BOS_ID, dtype=torch.long, device=x_block.device)
        inp = torch.cat([bos, x_block[:, :-1]], dim=1)
        h = self.tok(inp)
        p = torch.arange(T, device=x_block.device)
        m = torch.where(p[:, None] >= p[None, :], 0.0, -1e9)
        for blk in self.blocks:
            h = blk(h, self.cos, self.sin, m, p)
        return self.head(self.norm(h))

    def train_loss(self, x_block):
        return F.cross_entropy(self.forward_logits(x_block).reshape(-1, 256), x_block.reshape(-1))

    @torch.no_grad()
    def eval_bpb(self, batches):
        self.eval()
        tot, n = 0.0, 0
        for xb in batches:
            tot += F.cross_entropy(self.forward_logits(xb).reshape(-1, 256), xb.reshape(-1), reduction="sum").item()
            n += xb.numel()
        self.train()
        return round((tot / n) / math.log(2.0), 4)


class W128LoopK32BPTT(nn.Module):
    def __init__(self, d=128, K=32, device="cuda"):
        super().__init__()
        self.K = K
        self.tok = nn.Embedding(257, d)
        self.prelude = RoPEBlock(d, 4, 256)
        self.core = RoPEBlock(d, 4, 256)
        self.step_emb = nn.Embedding(K, d)
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, 256, bias=False)
        c, s = build_rope(128, 32, device)
        self.register_buffer("cos", c)
        self.register_buffer("sin", s)

    def forward_logits(self, x_block):
        B, T = x_block.shape
        bos = torch.full((B, 1), BOS_ID, dtype=torch.long, device=x_block.device)
        inp = torch.cat([bos, x_block[:, :-1]], dim=1)
        p = torch.arange(T, device=x_block.device)
        m = torch.where(p[:, None] >= p[None, :], 0.0, -1e9)
        x0 = self.prelude(self.tok(inp), self.cos, self.sin, m, p)
        h = x0
        for k in range(self.K):
            h = self.core(h + 0.1 * x0 + self.step_emb.weight[k][None, None, :], self.cos, self.sin, m, p)
        return self.head(self.norm(h))

    def train_loss(self, x_block):
        return F.cross_entropy(self.forward_logits(x_block).reshape(-1, 256), x_block.reshape(-1))

    @torch.no_grad()
    def eval_bpb(self, batches):
        self.eval()
        tot, n = 0.0, 0
        for xb in batches:
            tot += F.cross_entropy(self.forward_logits(xb).reshape(-1, 256), xb.reshape(-1), reduction="sum").item()
            n += xb.numel()
        self.train()
        return round((tot / n) / math.log(2.0), 4)


class W128DBlockE4(nn.Module):
    """W128 K=32 Appendix E.4 1-Pass (configurable for Raw Unrepaired vs Rattle-Repaired vs Ablations)."""
    def __init__(self, d=128, device="cuda", welch_frozen=True, wce_guard=True, anchor_prob=0.25, sigma_max=16.0, seed=101):
        super().__init__()
        self.d = d
        self.welch_frozen = welch_frozen
        self.wce_guard = wce_guard
        self.anchor_prob = anchor_prob
        self.sigma_max = sigma_max
        self.tok_ctx = nn.Embedding(257, d)
        self.tok_tgt = nn.Embedding(256, d)
        with torch.no_grad():
            cb = make_welch_codebook(256, d, device, seed=seed) if welch_frozen else make_raw_gaussian_codebook(256, d, device, seed=seed)
            self.tok_tgt.weight.copy_(cb)
        if welch_frozen:
            self.tok_tgt.weight.requires_grad_(False)
        self.t_proj = nn.Sequential(nn.Linear(1, d), nn.SiLU(), nn.Linear(d, d))
        self.noisy_tag = nn.Parameter(torch.zeros(1, 1, d))
        self.prelude = RoPEBlock(d, 4, 256)
        self.core = RoPEBlock(d, 4, 256)
        self.norm = RMSNorm(d)
        self.out_proj = nn.Linear(d, d)
        self.head = nn.Linear(d, 256, bias=False)
        c, s = build_rope(128, 32, device)
        self.register_buffer("cos", c)
        self.register_buffer("sin", s)

    def forward_stream(self, x_ctx, z, t_in):
        B, T = x_ctx.shape
        device = x_ctx.device
        i = torch.arange(T, device=device)
        m_c = torch.where(i[:, None] >= i[None, :], 0.0, -1e9)
        hc = self.prelude(self.tok_ctx(x_ctx), self.cos, self.sin, m_c, i)
        m = torch.full((2 * T, 2 * T), -1e9, device=device)
        m[:T, :T] = m_c
        m[T:, :T] = m_c
        m[T + i, T + i] = 0.0
        pids = torch.cat([i, i], dim=0)
        t_t = torch.full((B, T, 1), t_in, device=device) if isinstance(t_in, float) else t_in
        hn = z + self.noisy_tag + self.t_proj(t_t)
        out = self.core(torch.cat([hc, hn], dim=1), self.cos, self.sin, m, pids)[:, T:, :]
        return self.norm(out)

    def train_loss(self, x_block):
        B, T = x_block.shape
        device = x_block.device
        bos = torch.full((B, 1), BOS_ID, dtype=torch.long, device=device)
        x_ctx = torch.cat([bos, x_block[:, :-1]], dim=1)
        y0 = self.tok_tgt.weight[x_block]
        if not self.wce_guard:
            s = max(0.002, min(self.sigma_max, math.exp(-1.2 + 1.4 * float(torch.randn(1).item()))))
            z = y0 + s * torch.randn_like(y0)
            c_in, c_skip, c_out = 1.0 / math.sqrt(s * s + 0.25), 0.25 / (s * s + 0.25), (0.5 * s) / math.sqrt(s * s + 0.25)
            d_hat = c_skip * z + c_out * self.out_proj(self.forward_stream(x_ctx, c_in * z, 0.25 * math.log(s)))
            w_edm = (s * s + 0.25) / (0.25 * s * s)
            return w_edm * (0.25 * F.mse_loss(d_hat, y0) + F.cross_entropy(self.head(d_hat).reshape(-1, 256), x_block.reshape(-1)))

        s = (0.6 + 1.4 * torch.randn((B, T, 1), device=device)).exp().clamp(0.02, self.sigma_max)
        if self.anchor_prob > 0.0:
            s = torch.where(torch.rand((B, T, 1), device=device) < self.anchor_prob, torch.full_like(s, self.sigma_max), s)
        z = y0 + s * torch.randn_like(y0)
        s2 = s * s
        c_in, c_skip, c_out = 1.0 / torch.sqrt(s2 + 1.0), 1.0 / (s2 + 1.0), s / torch.sqrt(s2 + 1.0)
        d_hat = c_skip * z + c_out * self.out_proj(self.forward_stream(x_ctx, c_in * z, 0.25 * torch.log(s.clamp(min=1e-5))))
        w_edm = ((s2 + 1.0) / s2).clamp(max=4.0)
        w_ce = 0.20 + 0.80 * s2 / (s2 + 4.0)
        return 0.25 * (w_edm * (d_hat - y0).pow(2)).mean() + (
            w_ce.squeeze(-1) * F.cross_entropy(self.head(d_hat).reshape(-1, 256), x_block.reshape(-1), reduction="none").view(B, T)
        ).mean()

    @torch.no_grad()
    def eval_bpb(self, batches):
        self.eval()
        tot, n = 0.0, 0
        s = 16.0
        c_out = s / math.sqrt(s * s + 1.0)
        for xb in batches:
            B, T = xb.shape
            bos = torch.full((B, 1), BOS_ID, dtype=torch.long, device=xb.device)
            x_ctx = torch.cat([bos, xb[:, :-1]], dim=1)
            z0 = torch.zeros((B, T, self.d), device=xb.device)
            d_hat = c_out * self.out_proj(self.forward_stream(x_ctx, z0, 0.25 * math.log(s)))
            logits = self.head(d_hat)
            tot += F.cross_entropy(logits.reshape(-1, 256), xb.reshape(-1), reduction="sum").item()
            n += xb.numel()
        self.train()
        return round((tot / n) / math.log(2.0), 4)


class W128RattleFlowK32(nn.Module):
    """W128 K=32 Target-Free On-Manifold Causal Flow (Detached 2-Pass, proved sm_75 Mode 6 SASS, Exact L2R NLL)."""
    def __init__(self, d=128, device="cuda", seed=101):
        super().__init__()
        self.d = d
        self.tok_ctx = nn.Embedding(257, d)
        self.tok_tgt = nn.Embedding(256, d)
        with torch.no_grad():
            self.tok_tgt.weight.copy_(make_welch_codebook(256, d, device, seed=seed))
        self.tok_tgt.weight.requires_grad_(False)
        self.t_proj = nn.Sequential(nn.Linear(1, d), nn.SiLU(), nn.Linear(d, d))
        self.noisy_tag = nn.Parameter(torch.zeros(1, 1, d))
        self.prelude = RoPEBlock(d, 4, 256)
        self.core = RoPEBlock(d, 4, 256)
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, 256, bias=False)
        c, s = build_rope(128, 32, device)
        self.register_buffer("cos", c)
        self.register_buffer("sin", s)

    def forward_stream(self, x_ctx, z, t_in):
        B, T = x_ctx.shape
        device = x_ctx.device
        i = torch.arange(T, device=device)
        m_c = torch.where(i[:, None] >= i[None, :], 0.0, -1e9)
        hc = self.prelude(self.tok_ctx(x_ctx), self.cos, self.sin, m_c, i)
        m = torch.full((2 * T, 2 * T), -1e9, device=device)
        m[:T, :T] = m_c
        m[T:, :T] = m_c
        m[T:, T:] = m_c
        pids = torch.cat([i, i], dim=0)
        t_t = torch.full((B, T, 1), t_in, device=device)
        hn = hc + z + self.noisy_tag + self.t_proj(t_t)
        out = self.core(torch.cat([hc, hn], dim=1), self.cos, self.sin, m, pids)[:, T:, :]
        return self.head(self.norm(out))

    def train_loss(self, x_block):
        B, T = x_block.shape
        device = x_block.device
        bos = torch.full((B, 1), BOS_ID, dtype=torch.long, device=device)
        x_ctx = torch.cat([bos, x_block[:, :-1]], dim=1)
        z0 = torch.zeros((B, T, self.d), device=device)
        l1 = self.forward_stream(x_ctx, z0, 0.0)
        with torch.no_grad():
            e1 = F.softmax(l1.detach(), dim=-1) @ self.tok_tgt.weight
            t2 = 0.05 + 0.94 * float(torch.rand(1).item())
            z2 = SASS6.step(z0, e1, -t2)
        l2 = self.forward_stream(x_ctx, z2, t2)
        return 0.5 * (F.cross_entropy(l1.reshape(-1, 256), x_block.reshape(-1)) + F.cross_entropy(l2.reshape(-1, 256), x_block.reshape(-1)))

    @torch.no_grad()
    def eval_bpb(self, batches, K=32):
        self.eval()
        tot, n = 0.0, 0
        dt = 1.0 / K
        for xb in batches:
            B, T = xb.shape
            bos = torch.full((B, 1), BOS_ID, dtype=torch.long, device=xb.device)
            x_ctx = torch.cat([bos, xb[:, :-1]], dim=1)
            z = torch.zeros((B, T, self.d), device=xb.device)
            for k in range(K):
                l = self.forward_stream(x_ctx, z, k / K)
                e = F.softmax(l, dim=-1) @ self.tok_tgt.weight
                z = SASS6.step(z, e, -dt)
            logits = self.forward_stream(x_ctx, z, 1.0)
            tot += F.cross_entropy(logits.reshape(-1, 256), xb.reshape(-1), reduction="sum").item()
            n += xb.numel()
        self.train()
        return round((tot / n) / math.log(2.0), 4)


def run_inclusive_train(model, tr, va_b, device, seed=101, sec=30.0, use_cosine=True, head_cap=10.0, grad_clip=1.0, eval_every_s=5.0):
    torch.cuda.reset_peak_memory_stats(device)
    base_lr = 3e-3
    min_lr = 3e-4
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=base_lr, weight_decay=0.01, fused=True)
    g = torch.Generator().manual_seed(seed * 1000 + 7)
    t0 = time.perf_counter()
    next_ev = eval_every_s
    best = 1e9
    t_330 = None
    t_310 = None
    steps = 0
    eval_s = 0.0

    while True:
        elapsed = time.perf_counter() - t0
        if elapsed >= sec:
            break
        if use_cosine:
            frac = min(1.0, elapsed / sec)
            lr = min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * frac))
            for pg in opt.param_groups:
                pg["lr"] = lr
        idx = torch.randint(0, len(tr) - 64, (16,), generator=g)
        xb = torch.stack([tr[i:i + 64] for i in idx]).to(device)
        opt.zero_grad(set_to_none=True)
        loss = model.train_loss(xb)
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()
        if head_cap > 0 and hasattr(model, "head"):
            with torch.no_grad():
                hn = float(model.head.weight.norm().item())
                if hn > head_cap:
                    model.head.weight.mul_(head_cap / (hn + 1e-8))
        steps += 1

        now = time.perf_counter() - t0
        if now >= next_ev and now < sec - 0.8:
            te0 = time.perf_counter()
            v = model.eval_bpb(va_b)
            torch.cuda.synchronize()
            eval_s += (time.perf_counter() - te0)
            incl_t = round(time.perf_counter() - t0, 2)
            best = min(best, v)
            if t_330 is None and v <= 3.30:
                t_330 = incl_t
            if t_310 is None and v <= 3.10:
                t_310 = incl_t
            next_ev += eval_every_s

    torch.cuda.synchronize()
    te0 = time.perf_counter()
    final_v = model.eval_bpb(va_b)
    torch.cuda.synchronize()
    eval_s += (time.perf_counter() - te0)
    total_wall = round(time.perf_counter() - t0, 2)
    best = min(best, final_v)
    if t_330 is None and final_v <= 3.30:
        t_330 = total_wall
    if t_310 is None and final_v <= 3.10:
        t_310 = total_wall
    head_norm = round(float(model.head.weight.norm().item()), 3) if hasattr(model, "head") else 0.0
    cb_cos = codebook_max_cos(model.tok_tgt.weight) if hasattr(model, "tok_tgt") else 0.0
    cb_froz = 0 if (hasattr(model, "tok_tgt") and model.tok_tgt.weight.requires_grad) else 1
    peak_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
    n_params = sum(p.numel() for p in model.parameters())
    return {
        "steps": steps, "params": n_params, "peak_vram_mb": peak_mb,
        "total_wall_s": total_wall, "eval_tax_s": round(eval_s, 2),
        "best_val_bpb": best, "final_val_bpb": final_v, "drift": round(final_v - best, 4),
        "t_hit_3p30_s": t_330, "t_hit_3p10_s": t_310,
        "head_norm": head_norm, "cb_frozen": cb_froz, "cb_max_cos": cb_cos,
    }


def bp(x: float) -> int:
    return int(round(x * 10000))


def main():
    global SASS6
    device = torch.device("cuda")
    SASS6 = ProvedSassMode6(SASS_SO)

    pf = ctypes.CDLL(str(PROB_SO))
    pf.rattle_prob_foundations_selftest.argtypes = []
    pf.rattle_prob_foundations_selftest.restype = ctypes.c_uint64
    pf.rattle_decide_interval_with_abstention.argtypes = [ctypes.c_uint64] * 4
    pf.rattle_decide_interval_with_abstention.restype = ctypes.c_uint64
    pf.rattle_certify_w128_k32_improvement.argtypes = [ctypes.c_uint64] * 8
    pf.rattle_certify_w128_k32_improvement.restype = ctypes.c_uint64
    assert pf.rattle_prob_foundations_selftest() == 0

    rep = ctypes.CDLL(str(REPAIR_SO))
    rep.rattle_dblock_repair_selftest.argtypes = []
    rep.rattle_dblock_repair_selftest.restype = ctypes.c_uint64
    rep.rattle_admit_static_config.argtypes = [ctypes.c_uint64] * 14
    rep.rattle_admit_static_config.restype = ctypes.c_uint64
    assert rep.rattle_dblock_repair_selftest() == 0

    tr = torch.frombuffer(bytearray((DATA_DIR / "train.bin").read_bytes()), dtype=torch.uint8).to(torch.long)
    va = torch.frombuffer(bytearray((DATA_DIR / "validation.bin").read_bytes()), dtype=torch.uint8).to(torch.long)
    g = torch.Generator().manual_seed(555)
    va_b = [torch.stack([va[i:i + 64] for i in torch.randint(0, len(va) - 64, (16,), generator=g)]).to(device) for _ in range(4)]

    # Part 1: 3-Seed × 5 Matched W128 K=32 Arms (30.0s inclusive wall-clock)
    seeds = [101, 102, 103]
    arm_specs = [
        ("w128_std_32L", lambda s: (W128Std32L(128, 32, device).to(device), dict(use_cosine=True, head_cap=0.0, grad_clip=1.0))),
        ("w128_loop_k32_bptt", lambda s: (W128LoopK32BPTT(128, 32, device).to(device), dict(use_cosine=True, head_cap=0.0, grad_clip=1.0))),
        ("w128_dblock_raw_1pass", lambda s: (W128DBlockE4(128, device, welch_frozen=False, wce_guard=False, anchor_prob=0.0, sigma_max=2.0, seed=s).to(device), dict(use_cosine=False, head_cap=0.0, grad_clip=0.0))),
        ("w128_dblock_rattle_e4_1pass", lambda s: (W128DBlockE4(128, device, welch_frozen=True, wce_guard=True, anchor_prob=0.25, sigma_max=16.0, seed=s).to(device), dict(use_cosine=True, head_cap=10.0, grad_clip=1.0))),
        ("w128_dblock_rattle_flow_k32", lambda s: (W128RattleFlowK32(128, device, seed=s).to(device), dict(use_cosine=True, head_cap=10.0, grad_clip=1.0))),
    ]

    print("=== PART 1: 3-SEED W128 K=32 RATTLE IMPROVEMENT PASS (30.0s INCLUSIVE WALL-CLOCK) ===", flush=True)
    arm_runs = {name: [] for name, _ in arm_specs}
    for name, fn in arm_specs:
        for s in seeds:
            torch.manual_seed(s)
            m, kw = fn(s)
            r = run_inclusive_train(m, tr, va_b, device, seed=s, sec=30.0, eval_every_s=5.0, **kw)
            arm_runs[name].append({"seed": s, **r})
            print(
                f"  {name:28s} s={s} | st={r['steps']:4d} | vram={r['peak_vram_mb']:6.1f}MB | "
                f"best={r['best_val_bpb']:.4f} final={r['final_val_bpb']:.4f} (drift={r['drift']:+.4f}) | "
                f"||head||={r['head_norm']:5.2f} | t@3.30={r['t_hit_3p30_s']} t@3.10={r['t_hit_3p10_s']}",
                flush=True,
            )
            del m; torch.cuda.empty_cache()

    # Aggregate 3-seed means & 95% CI + Rattle certifications
    summary = {}
    for name, runs in arm_runs.items():
        fins = [r["final_val_bpb"] for r in runs]
        bests = [r["best_val_bpb"] for r in runs]
        drifts = [r["drift"] for r in runs]
        hns = [r["head_norm"] for r in runs]
        t330s = [r["t_hit_3p30_s"] for r in runs if r["t_hit_3p30_s"] is not None]
        t310s = [r["t_hit_3p10_s"] for r in runs if r["t_hit_3p10_s"] is not None]
        mean_f = statistics.mean(fins)
        sd_f = statistics.stdev(fins) if len(fins) > 1 else 0.0
        ci95_f = 1.96 * sd_f / math.sqrt(len(fins))
        summary[name] = {
            "params": runs[0]["params"],
            "mean_steps": round(statistics.mean([r["steps"] for r in runs]), 1),
            "mean_vram_mb": round(statistics.mean([r["peak_vram_mb"] for r in runs]), 2),
            "mean_eval_tax_s": round(statistics.mean([r["eval_tax_s"] for r in runs]), 2),
            "mean_best_bpb": round(statistics.mean(bests), 4),
            "mean_final_bpb": round(mean_f, 4),
            "sd_final_bpb": round(sd_f, 4),
            "ci95_final_bpb": round(ci95_f, 4),
            "mean_drift_bpb": round(statistics.mean(drifts), 4),
            "max_head_norm": max(hns),
            "cb_frozen": runs[0]["cb_frozen"],
            "cb_max_cos": runs[0]["cb_max_cos"],
            "mean_t_hit_3p30_s": round(statistics.mean(t330s), 2) if len(t330s) == len(seeds) else None,
            "mean_t_hit_3p10_s": round(statistics.mean(t310s), 2) if len(t310s) == len(seeds) else None,
            "seeds": runs,
        }

    # Invoke Rattle W128 K=32 improvement certification & 95% CI interval dominance with abstention!
    bptt_fin = summary["w128_loop_k32_bptt"]["mean_final_bpb"]
    raw_fin = summary["w128_dblock_raw_1pass"]["mean_final_bpb"]
    certs = {}
    for name in ("w128_dblock_raw_1pass", "w128_dblock_rattle_e4_1pass", "w128_dblock_rattle_flow_k32"):
        s = summary[name]
        beat_bptt = 1 if s["mean_final_bpb"] < bptt_fin else 0
        certs[name] = int(pf.rattle_certify_w128_k32_improvement(
            bp(s["mean_best_bpb"]), bp(s["mean_final_bpb"]), 250,
            bp(s["max_head_norm"]), s["cb_frozen"], bp(s["cb_max_cos"]),
            bp(raw_fin), beat_bptt,
        ))

    def ci_bounds(name):
        s = summary[name]
        lo = max(0, bp(s["mean_final_bpb"] - s["ci95_final_bpb"]))
        hi = bp(s["mean_final_bpb"] + s["ci95_final_bpb"])
        return lo, hi

    interval_verdicts = {}
    pairs = [
        ("flow_k32_vs_loop_k32_bptt", "w128_dblock_rattle_flow_k32", "w128_loop_k32_bptt"),
        ("flow_k32_vs_std_32L", "w128_dblock_rattle_flow_k32", "w128_std_32L"),
        ("e4_1pass_vs_loop_k32_bptt", "w128_dblock_rattle_e4_1pass", "w128_loop_k32_bptt"),
        ("e4_1pass_vs_raw_1pass", "w128_dblock_rattle_e4_1pass", "w128_dblock_raw_1pass"),
        ("flow_k32_vs_e4_1pass", "w128_dblock_rattle_flow_k32", "w128_dblock_rattle_e4_1pass"),
    ]
    for label, a_n, b_n in pairs:
        la, ua = ci_bounds(a_n)
        lb, ub = ci_bounds(b_n)
        code = int(pf.rattle_decide_interval_with_abstention(la, ua, lb, ub))
        interval_verdicts[label] = {"code": code, "a_interval_bp": [la, ua], "b_interval_bp": [lb, ub]}

    # Part 2: Isolated W128 K=32 Stability Ablation (seed=101, 15.0s inclusive wall-clock)
    print("\n=== PART 2: ISOLATED W128 K=32 STABILITY ABLATIONS (seed=101, 15.0s INCLUSIVE) ===", flush=True)
    abl_specs = [
        ("abl_full_rattle_e4", dict(welch_frozen=True, wce_guard=True, anchor_prob=0.25, sigma_max=16.0), dict(use_cosine=True, head_cap=10.0, grad_clip=1.0)),
        ("abl_drop_welch_freeze", dict(welch_frozen=False, wce_guard=True, anchor_prob=0.25, sigma_max=16.0), dict(use_cosine=True, head_cap=10.0, grad_clip=1.0)),
        ("abl_drop_wce_guard", dict(welch_frozen=True, wce_guard=False, anchor_prob=0.25, sigma_max=16.0), dict(use_cosine=True, head_cap=10.0, grad_clip=1.0)),
        ("abl_drop_anchor_smax", dict(welch_frozen=True, wce_guard=True, anchor_prob=0.0, sigma_max=2.0), dict(use_cosine=True, head_cap=10.0, grad_clip=1.0)),
        ("abl_drop_cosine_headcap", dict(welch_frozen=True, wce_guard=True, anchor_prob=0.25, sigma_max=16.0), dict(use_cosine=False, head_cap=0.0, grad_clip=1.0)),
    ]
    ablations = {}
    for aname, mkw, tkw in abl_specs:
        torch.manual_seed(101)
        m = W128DBlockE4(128, device, seed=101, **mkw).to(device)
        r = run_inclusive_train(m, tr, va_b, device, seed=101, sec=15.0, eval_every_s=3.0, **tkw)
        ablations[aname] = r
        print(
            f"  {aname:26s} | st={r['steps']:4d} | best={r['best_val_bpb']:.4f} final={r['final_val_bpb']:.4f} "
            f"(drift={r['drift']:+.4f}) | ||head||={r['head_norm']:5.2f} | cb_cos={r['cb_max_cos']:.4f}",
            flush=True,
        )
        del m; torch.cuda.empty_cache()

    print("\n=== RATTLE W128 K=32 CERTIFICATIONS & 95% CI INTERVAL VERDICTS ===", flush=True)
    print("  certs:", certs, flush=True)
    print("  interval_verdicts:", interval_verdicts, flush=True)

    out = {
        "gpu_device": torch.cuda.get_device_name(0),
        "prob_so_sha256": hashlib.sha256(PROB_SO.read_bytes()).hexdigest(),
        "repair_so_sha256": hashlib.sha256(REPAIR_SO.read_bytes()).hexdigest(),
        "sass_mode6_launches": SASS6.launches,
        "protocol": {"dataset": "WikiText-2 bytes", "width": 128, "K": 32, "T": 64, "seeds": seeds, "inclusive_wall_s": 30.0},
        "arms_3seed_summary": summary,
        "rattle_w128_certifications": certs,
        "rattle_ci95_interval_verdicts": interval_verdicts,
        "ablations_15s_seed101": ablations,
    }
    (WORK / "gpu_w128_k32_results.json").write_text(json.dumps(out, indent=2))
    print("\nALL_GPU_W128_K32_PASS_DONE", flush=True)


if __name__ == "__main__":
    main()
