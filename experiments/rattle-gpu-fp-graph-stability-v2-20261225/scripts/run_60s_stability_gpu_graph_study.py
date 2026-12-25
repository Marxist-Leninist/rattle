#!/usr/bin/env python3
"""
Step 5: Long-Horizon (45s/arm, checkpoints at 10s, 20s, 30s, 45s) Stability &
2nd-Improvement-Pass GPU Study LIVE on GTX 1660 SUPER (sm_75) using:
  - `rattle_gpu_fp_graph_proved.so` (zero --unproved, zero ptxas, zero libm)
  - Proved 12-node FP GPU computation graph verifier (`rattle_verify_gpu_fp_graph`)
  - Proved EDM denoising schedule validator (`rattle_validate_edm_schedule`)
  - Proved monotonic validation stop/rollback state machine (`rattle_val_rollback_step`)
  - Live direct-SASS GPU stability & AdamW kernels:
      mode 0  (rgpu_axpby_f32)      : EDM blend + AdamW m1 EMA
      mode 4/5/7 (EX2/LG2/RCP)      : exact GPU softmax & NLL bpb
      mode 8  (rgpu_add_clamp_f32)  : hardware FMNMX param/activation bound
      mode 9  (rgpu_rsqrt_norm_f32) : hardware MUFU.RSQ cosine head & AdamW step
      mode 10 (rgpu_grad_clip_f32)  : fused MUFU.RSQ+FMNMX L2 gradient clip
      mode 11 (rgpu_adamw_m2_f32)   : fused AdamW m2 second-moment EMA
"""
import copy, ctypes, hashlib, json, math, pathlib, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WORK = pathlib.Path("/tmp/rattle_fp_graph_v2")
SO_PATH = WORK / "rattle_gpu_fp_graph_proved.so"
DATA_DIR = pathlib.Path("/workspace/successor_p026_20261119/dataset/prepared")
OUT_JSON = WORK / "stability_45s_gpu_graph_results.json"

sys.path.insert(0, str(WORK))
from verify_gpu_12cubins_and_fp_graph import ProvedGpuFpGraphDriver

DRV: ProvedGpuFpGraphDriver = None


class ProvedAxpbyFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, z, a, b):
        ctx.a, ctx.b = float(a), float(b)
        return DRV.run_op("rgpu_axpby_f32", x, z, ctx.a, ctx.b, check_guard=False)

    @staticmethod
    def backward(ctx, grad_out):
        g = grad_out.contiguous()
        return (
            DRV.run_op("rgpu_axpby_f32", g, g, ctx.a, 0.0, check_guard=False),
            DRV.run_op("rgpu_axpby_f32", g, g, ctx.b, 0.0, check_guard=False),
            None, None,
        )


def sass_axpby(x, z, a: float, b: float):
    return ProvedAxpbyFn.apply(x, z, a, b)


def sass_softmax_nll_bpb(logits: torch.Tensor, targets: torch.Tensor) -> float:
    lg = logits.reshape(-1, logits.shape[-1]).contiguous().float()
    tg = targets.reshape(-1).long()
    row_max = lg.max(dim=-1, keepdim=True).values.expand_as(lg).contiguous()
    exp_v = DRV.run_op("rgpu_exp2_shift_f32", lg, row_max, 1.44269504, 0.0, check_guard=False)
    denom = exp_v.sum(dim=-1, keepdim=True).expand_as(exp_v).contiguous()
    probs = DRV.run_op("rgpu_rcp_scale_f32", exp_v, denom, 1.0, 0.0, check_guard=False)
    py = probs.gather(-1, tg.unsqueeze(-1)).squeeze(-1).contiguous()
    nll = DRV.run_op("rgpu_log2_nll_f32", py, torch.zeros_like(py), -1.0, 1e-35, check_guard=False)
    return float(nll.mean().item())


class ProvedSassAdamW:
    """
    Executes L2 gradient clipping (mode 10), AdamW m1 (mode 0), AdamW m2 (mode 11),
    MUFU.RSQ step scaling (mode 9), and FMNMX bounded parameter update (mode 8)
    LIVE on physical Turing sm_75 direct-SASS .cubins!
    """
    def __init__(self, params, lr=1.5e-3, betas=(0.9, 0.99), eps=1e-6, wd=0.01, grad_clip=1.0, param_bound=8.0):
        self.params = [p for p in params if p.requires_grad]
        self.lr = float(lr)
        self.b1, self.b2 = float(betas[0]), float(betas[1])
        self.eps = float(eps)
        self.wd = float(wd)
        self.grad_clip = float(grad_clip)
        self.param_bound = float(param_bound)
        self.step_num = 0
        self.m1 = [torch.zeros_like(p.data) for p in self.params]
        self.m2 = [torch.zeros_like(p.data) for p in self.params]
        self.max_grad_norm_seen = 0.0
        self.clipped_steps = 0

    @torch.no_grad()
    def zero_grad(self):
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self):
        self.step_num += 1
        # Global L2 norm squared across all params (check finite!)
        sq_sum = 0.0
        for p in self.params:
            if p.grad is not None:
                g = p.grad
                if not torch.isfinite(g).all():
                    return False  # non-finite guard -> reject step!
                sq_sum += float(g.pow(2).sum().item())
        gnorm = math.sqrt(sq_sum)
        self.max_grad_norm_seen = max(self.max_grad_norm_seen, gnorm)
        if gnorm > self.grad_clip:
            self.clipped_steps += 1
        bc1 = 1.0 - (self.b1 ** self.step_num)
        bc2 = 1.0 - (self.b2 ** self.step_num)
        step_size = -self.lr * math.sqrt(bc2) / bc1
        wd_scale = 1.0 - self.lr * self.wd
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad.contiguous()
            # Mode 10: Fused MUFU.RSQ + FMNMX L2 gradient clip on GPU!
            sq_buf = torch.full_like(g, sq_sum)
            g_clip = DRV.run_op("rgpu_grad_clip_f32", g, sq_buf, self.grad_clip, 1e-12, check_guard=False)
            # Mode 0: AdamW 1st-moment EMA
            self.m1[i] = DRV.run_op("rgpu_axpby_f32", self.m1[i], g_clip, self.b1, 1.0 - self.b1, check_guard=False)
            # Mode 11: Fused AdamW 2nd-moment EMA
            self.m2[i] = DRV.run_op("rgpu_adamw_m2_f32", self.m2[i], g_clip, self.b2, 1.0 - self.b2, check_guard=False)
            # Mode 9: Hardware MUFU.RSQ step = step_size * m1 * rsqrt(m2 + eps^2)
            upd = DRV.run_op("rgpu_rsqrt_norm_f32", self.m1[i], self.m2[i], step_size, self.eps * self.eps, check_guard=False)
            # Mode 0 + Mode 8: Weight decay + hardware FMNMX bounded parameter clamp!
            p_dec = DRV.run_op("rgpu_axpby_f32", p.data, p.data, wd_scale, 0.0, check_guard=False)
            p_new = DRV.run_op("rgpu_add_clamp_f32", p_dec, upd, -self.param_bound, self.param_bound, check_guard=False)
            p.data.copy_(p_new)
        return True


def load_wikitext2_bins():
    splits, shas = {}, {}
    for k, fn in [("tr", "wikitext2.train.bin"), ("va", "wikitext2.dev.bin"), ("te", "wikitext2.test.bin")]:
        raw = (DATA_DIR / fn).read_bytes()
        shas[f"{k}_sha256"] = hashlib.sha256(raw).hexdigest()
        shas[f"{k}_bytes"] = len(raw)
        splits[k] = torch.tensor(list(raw), dtype=torch.long)
    return splits, shas


def make_fixed_eval(data, n_batches, B, T, seed, dev):
    g = torch.Generator().manual_seed(seed)
    max_s = len(data) - T - 1
    out = []
    for _ in range(n_batches):
        idx = torch.randint(0, max_s, (B,), generator=g)
        out.append((torch.stack([data[i:i + T] for i in idx]).to(dev),
                    torch.stack([data[i + 1:i + T + 1] for i in idx]).to(dev)))
    return out


def sample_train_batch(data, B, T, g, dev):
    idx = torch.randint(0, len(data) - T - 1, (B,), generator=g)
    return (torch.stack([data[i:i + T] for i in idx]).to(dev),
            torch.stack([data[i + 1:i + T + 1] for i in idx]).to(dev))


def build_proved_2t_mask(T: int, dev: torch.device) -> torch.Tensor:
    mat = torch.zeros((2 * T, 2 * T), dtype=torch.bool)
    for q in range(2 * T):
        for k in range(2 * T):
            v = DRV.c_mask(q, k, T)
            assert v in (0, 1)
            mat[q, k] = (v == 1)
    return torch.where(mat, 0.0, -1e9).to(dev)


def build_rope(max_len, head_dim, dev):
    inv = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, device=dev, dtype=torch.float32) / head_dim))
    pos = torch.arange(max_len, device=dev, dtype=torch.float32)
    frq = torch.outer(pos, inv)
    return torch.cos(frq), torch.sin(frq)


def apply_rope(x, cos, sin, pos_ids=None):
    c = (cos[:x.shape[2]] if pos_ids is None else cos[pos_ids])[None, None, :, :]
    s = (sin[:x.shape[2]] if pos_ids is None else sin[pos_ids])[None, None, :, :]
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w


class CosineBoundedHead(nn.Module):
    """Prevents logit/weight-norm runaway (||W|| explosion) via unit-norm cosine projection & capped temperature."""
    def __init__(self, d, vocab=256, init_scale=8.0, max_scale=14.0):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(vocab, d) * 0.05)
        self.bias = nn.Parameter(torch.zeros(vocab))
        self.log_scale = nn.Parameter(torch.tensor(math.log(init_scale)))
        self.max_scale = max_scale

    def forward(self, x):
        xn = F.normalize(x, dim=-1, eps=1e-6)
        wn = F.normalize(self.weight, dim=-1, eps=1e-6)
        scale = torch.clamp(self.log_scale.exp(), min=1.0, max=self.max_scale)
        return F.linear(xn, wn) * scale + self.bias


class RoPEBlock(nn.Module):
    def __init__(self, d=128, heads=4, ff=256, use_adaln=False):
        super().__init__()
        self.d, self.heads, self.hd = d, heads, d // heads
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.f1 = nn.Linear(d, ff, bias=False)
        self.f2 = nn.Linear(ff, d, bias=False)
        self.use_adaln = use_adaln
        if use_adaln:
            self.ada = nn.Linear(d, 4 * d)
            nn.init.zeros_(self.ada.weight); nn.init.zeros_(self.ada.bias)

    def forward(self, x, cos, sin, attn_mask=None, pos_ids=None, t_emb=None):
        B, L, D = x.shape
        h = self.n1(x)
        if self.use_adaln and t_emb is not None:
            g1, b1, g2, b2 = self.ada(t_emb).unsqueeze(1).chunk(4, dim=-1)
            h = h * (1.0 + g1) + b1
        else:
            g2 = b2 = None
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = apply_rope(q.view(B, L, self.heads, self.hd).transpose(1, 2), cos, sin, pos_ids)
        k = apply_rope(k.view(B, L, self.heads, self.hd).transpose(1, 2), cos, sin, pos_ids)
        v = v.view(B, L, self.heads, self.hd).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=(attn_mask is None), attn_mask=attn_mask)
        x = x + self.o(a.transpose(1, 2).contiguous().view(B, L, D))
        h2 = self.n2(x)
        if g2 is not None:
            h2 = h2 * (1.0 + g2) + b2
        return x + self.f2(F.silu(self.f1(h2)))


class LoopedRecurrentLM(nn.Module):
    def __init__(self, K=16, trunc_k=None, d=128, heads=4, ff=256, max_len=128, cosine_head=False):
        super().__init__()
        self.K = K
        self.trunc_k = K if trunc_k is None else trunc_k
        self.emb = nn.Embedding(256, d)
        self.prelude = RoPEBlock(d, heads, ff)
        self.block = RoPEBlock(d, heads, ff)
        self.norm = RMSNorm(d)
        self.head = CosineBoundedHead(d) if cosine_head else nn.Linear(d, 256)
        cos, sin = build_rope(max_len, d // heads, torch.device("cuda"))
        self.register_buffer("cos", cos); self.register_buffer("sin", sin)

    def forward(self, x):
        h0 = self.prelude(self.emb(x), self.cos, self.sin)
        h = h0
        n_det = max(0, self.K - self.trunc_k)
        if n_det > 0:
            with torch.no_grad():
                for _ in range(n_det):
                    h = self.block(h + h0, self.cos, self.sin)
            h = h.detach()
        for _ in range(self.K - n_det):
            h = self.block(h + h0, self.cos, self.sin)
        return self.head(self.norm(h))


class DiffusionBlocksStableLM(nn.Module):
    """
    Supports:
      - raw_unbounded (1-pass EDM + unbounded head, no stability guards)
      - 1pass_stable  (1-pass + cosine-bounded head + proved EDM schedule precond)
      - 2pass_stable  (Scott's detached 2-pass refinement + cosine-bounded head, n_prelude=1 or 2)
    """
    def __init__(self, mode="2pass_stable", n_prelude=1, d=128, heads=4, ff=256, max_len=128):
        super().__init__()
        self.mode = mode
        self.d = d
        self.sigma_data = 1.0
        self.tok_ctx = nn.Embedding(256, d)
        g_cb = torch.Generator().manual_seed(12345)
        cb = F.normalize(torch.randn(256, d, generator=g_cb), dim=-1) * math.sqrt(d)
        self.register_buffer("cb", cb)
        self.preludes = nn.ModuleList([RoPEBlock(d, heads, ff, use_adaln=False) for _ in range(n_prelude)])
        self.t_proj = nn.Sequential(nn.Linear(1, d), nn.SiLU(), nn.Linear(d, d))
        self.noisy_tag = nn.Parameter(torch.zeros(1, 1, d))
        self.block = RoPEBlock(d, heads, ff, use_adaln=True)
        self.out_norm = RMSNorm(d)
        self.out_proj = nn.Linear(d, d)
        self.head = nn.Linear(d, 256) if mode == "raw_unbounded" else CosineBoundedHead(d)
        cos, sin = build_rope(max_len, d // heads, torch.device("cuda"))
        self.register_buffer("cos", cos); self.register_buffer("sin", sin)
        self._mc, self._pc = {}, {}
        # Pre-validate 8-step EDM schedule via proved Rattle `rattle_validate_edm_schedule`!
        sig = np.zeros(64, dtype=np.float32)
        sig[:8] = np.geomspace(5.0, 0.05, 8).astype(np.float32)
        pre = np.zeros(256, dtype=np.float32)
        FP = ctypes.POINTER(ctypes.c_float)
        assert DRV.c_sched(sig.ctypes.data_as(FP), 8, self.sigma_data, pre.ctypes.data_as(FP)) == 0
        self.sigmas = sig[:8].tolist()
        self.precond = [(float(pre[i*4]), float(pre[i*4+1]), float(pre[i*4+2]), float(pre[i*4+3])) for i in range(8)]

    def _mp(self, T, dev):
        if T not in self._mc:
            self._mc[T] = build_proved_2t_mask(T, dev)
            p = torch.arange(T, device=dev)
            self._pc[T] = torch.cat([p, p], dim=0)
        return self._mc[T], self._pc[T]

    def encode_ctx(self, x):
        h = self.tok_ctx(x)
        for blk in self.preludes:
            h = blk(h, self.cos, self.sin)
        return h

    def denoise(self, clean_h, z_noisy, sched_idx: int):
        B, T, D = clean_h.shape
        c_in, c_skip, c_out, _w = self.precond[sched_idx]
        sigma = self.sigmas[sched_idx]
        c_noise = 0.25 * math.log(max(sigma, 1e-6))
        noisy_in = sass_axpby(z_noisy, z_noisy, c_in, 0.0) + self.noisy_tag
        seq = torch.cat([clean_h, noisy_in], dim=1)
        mask, pos = self._mp(T, clean_h.device)
        t_emb = self.t_proj(torch.full((B, 1), c_noise, device=clean_h.device))
        out_seq = self.block(seq, self.cos, self.sin, attn_mask=mask, pos_ids=pos, t_emb=t_emb)
        f_pred = self.out_proj(self.out_norm(out_seq[:, T:, :]))
        return sass_axpby(z_noisy, f_pred, c_skip, c_out)

    def train_loss(self, x, y, step_idx: int):
        clean_h = self.encode_ctx(x)
        if self.mode == "raw_unbounded":
            # Reproduces unstabilized EDM-CE (high weight at low sigma + unbounded linear head -> drift!)
            y0 = self.cb[y]
            s_idx = step_idx % 8
            sigma = self.sigmas[s_idx]
            z = sass_axpby(y0, torch.randn_like(y0), 1.0, sigma)
            d = self.denoise(clean_h, z, s_idx)
            w_edm = (sigma * sigma + 1.0) / max(sigma * sigma, 1e-4)  # unbounded EDM weighting!
            loss = min(w_edm, 20.0) * F.mse_loss(d, y0) + F.cross_entropy(self.head(d).reshape(-1, 256), y.reshape(-1))
            return loss
        elif self.mode == "1pass_stable":
            y0 = self.cb[y]
            if step_idx % 2 == 0:
                d = self.denoise(clean_h, torch.zeros_like(y0), 0)
                return F.mse_loss(d, y0) + F.cross_entropy(self.head(d).reshape(-1, 256), y.reshape(-1))
            s_idx = step_idx % 8
            sigma = self.sigmas[s_idx]
            _ci, _cs, _co, w_snr = self.precond[s_idx]
            z = sass_axpby(y0, torch.randn_like(y0), 1.0, sigma)
            d = self.denoise(clean_h, z, s_idx)
            return F.mse_loss(d, y0) + w_snr * F.cross_entropy(self.head(d).reshape(-1, 256), y.reshape(-1))
        else:  # 2pass_stable (strictly detached 2-pass local refinement, O(1) VRAM, 0 BPTT!)
            d1 = self.denoise(clean_h, torch.zeros_like(clean_h), 0)
            loss1 = F.cross_entropy(self.head(d1).reshape(-1, 256), y.reshape(-1))
            # STRICT STOP-GRAD DETACH between Pass 1 and Pass 2!
            z2 = sass_axpby(d1.detach(), torch.randn_like(d1), 1.0, 0.05)
            d2 = self.denoise(clean_h.detach(), z2, 3)
            loss2 = F.cross_entropy(self.head(d2).reshape(-1, 256), y.reshape(-1))
            return 0.5 * loss1 + 0.5 * loss2

    @torch.no_grad()
    def eval_logits(self, x):
        clean_h = self.encode_ctx(x)
        d1 = self.denoise(clean_h, torch.zeros_like(clean_h), 0)
        if self.mode == "2pass_stable":
            d2 = self.denoise(clean_h, d1, 3)
            return self.head(d2)
        return self.head(d1)


@torch.no_grad()
def eval_bpb(model, batches, is_dblock: bool) -> float:
    model.eval()
    vals = []
    for x, y in batches:
        lg = model.eval_logits(x) if is_dblock else model(x)
        vals.append(sass_softmax_nll_bpb(lg, y))
    model.train()
    return float(np.mean(vals))


def run_long_horizon_arm(name, model, is_dblock, use_proved_stability, splits, va_batches, te_batches, budget_s, dev, seed=2026):
    torch.manual_seed(seed)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    model = model.to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    g = torch.Generator().manual_seed(seed + 50)
    B, T = 16, 64

    if use_proved_stability:
        opt = ProvedSassAdamW(model.parameters(), lr=2.0e-3, grad_clip=1.0, param_bound=8.0)
    else:
        # Unstabilized AdamW with aggressive LR and NO grad clip / NO rollback (tests instability!)
        opt = torch.optim.AdamW(model.parameters(), lr=4.5e-3, weight_decay=0.0)

    # Warmup 2 steps
    model.train()
    for w in range(2):
        x, y = sample_train_batch(splits["tr"], B, T, g, dev)
        opt.zero_grad()
        loss = model.train_loss(x, y, w) if is_dblock else F.cross_entropy(model(x).reshape(-1, 256), y.reshape(-1))
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(dev)

    FP = ctypes.POINTER(ctypes.c_float)
    st_out = np.zeros(4, dtype=np.float32)

    best_val = 999.0
    best_state = None
    best_t = 0.0
    bad_streak = 0
    rollbacks = 0
    nonfinite_skips = 0
    early_stopped = False
    checkpoints = {}
    check_times = [10.0, 20.0, 30.0, budget_s]
    next_chk_idx = 0
    next_val_t = 5.0

    t0 = time.perf_counter()
    steps = 0
    while True:
        elapsed = time.perf_counter() - t0
        if elapsed >= budget_s or early_stopped:
            break
        x, y = sample_train_batch(splits["tr"], B, T, g, dev)
        opt.zero_grad()
        loss = model.train_loss(x, y, steps) if is_dblock else F.cross_entropy(model(x).reshape(-1, 256), y.reshape(-1))
        loss.backward()
        if use_proved_stability:
            ok = opt.step()
            if not ok:
                nonfinite_skips += 1
                if best_state is not None:
                    model.load_state_dict(best_state)
                    opt.lr = max(opt.lr * 0.5, 1e-4)
                    rollbacks += 1
        else:
            opt.step()
        steps += 1

        elapsed = time.perf_counter() - t0
        # Independent validation check + proved `rattle_val_rollback_step` every 5s!
        if elapsed >= next_val_t or (next_chk_idx < len(check_times) and elapsed >= check_times[next_chk_idx]):
            val_bpb = eval_bpb(model, va_batches, is_dblock)
            if use_proved_stability:
                rc = DRV.c_rollback(float(val_bpb), float(best_val), bad_streak, 6, 0.12, st_out.ctypes.data_as(FP))
                if rc == 0:
                    best_val = val_bpb
                    best_t = elapsed
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    bad_streak = 0
                elif rc in (-1, 2):
                    rollbacks += 1
                    bad_streak += 1
                    if best_state is not None:
                        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
                    opt.lr = max(opt.lr * float(st_out[2]), 1e-4)
                elif rc == 3:
                    early_stopped = True
                    if best_state is not None:
                        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
                else:
                    bad_streak += 1
            else:
                if val_bpb < best_val:
                    best_val = val_bpb
                    best_t = elapsed
            next_val_t = elapsed + 5.0

            while next_chk_idx < len(check_times) and elapsed >= check_times[next_chk_idx]:
                tk = f"t{int(check_times[next_chk_idx])}s"
                te_cur = eval_bpb(model, te_batches, is_dblock)
                checkpoints[tk] = {"steps": steps, "val_bpb": round(val_bpb, 5), "test_bpb": round(te_cur, 5)}
                next_chk_idx += 1

    torch.cuda.synchronize()
    total_elapsed = time.perf_counter() - t0
    peak_mib = torch.cuda.max_memory_allocated(dev) / (1024 * 1024)
    raw_final_test = eval_bpb(model, te_batches, is_dblock)

    # Restore proved best checkpoint if rollback enabled
    if use_proved_stability and best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    restored_final_test = eval_bpb(model, te_batches, is_dblock)
    best_test_seen = min([c["test_bpb"] for c in checkpoints.values()] + [raw_final_test, restored_final_test])
    drift = round(raw_final_test - best_test_seen, 5)
    # Scott's learning efficiency per unit time index: (8 - restored_final_test) / total_elapsed
    learn_eff_raw = (8.0 - restored_final_test) / max(total_elapsed, 1e-3)

    # Measure head weight norm to confirm cosine-head vs raw unbounded runaway
    head_w_norm = float(model.head.weight.data.norm().item()) if hasattr(model, "head") else 0.0

    rec = {
        "arm": name,
        "params": n_params,
        "proved_stability": use_proved_stability,
        "elapsed_s": round(total_elapsed, 2),
        "steps": steps,
        "ms_per_step": round((total_elapsed * 1000.0) / max(steps, 1), 3),
        "peak_vram_mib": round(peak_mib, 2),
        "best_val_bpb": round(best_val, 5),
        "best_t_s": round(best_t, 2),
        "raw_final_test_bpb": round(raw_final_test, 5),
        "restored_final_test_bpb": round(restored_final_test, 5),
        "late_drift_bpb": drift,
        "rollbacks": rollbacks,
        "nonfinite_skips": nonfinite_skips,
        "early_stopped": early_stopped,
        "head_weight_norm": round(head_w_norm, 3),
        "learning_gain_per_sec": round(learn_eff_raw, 5),
        "checkpoints": checkpoints,
    }
    print(f"[{name:30s}] steps={steps:4d} ({rec['ms_per_step']:5.2f}ms) peak={peak_mib:5.1f}MiB | "
          f"t10={checkpoints.get('t10s',{}).get('test_bpb','?')} t30={checkpoints.get('t30s',{}).get('test_bpb','?')} "
          f"final={restored_final_test:.4f} (raw={raw_final_test:.4f}, drift={drift:+.4f}, rb={rollbacks}, ||W||={head_w_norm:.1f})", flush=True)
    del model, opt
    torch.cuda.empty_cache()
    return rec


def main():
    global DRV
    DRV = ProvedGpuFpGraphDriver(SO_PATH)
    dev = torch.device("cuda")
    splits, data_shas = load_wikitext2_bins()
    va_batches = make_fixed_eval(splits["va"], 8, 16, 64, 5555, dev)
    te_batches = make_fixed_eval(splits["te"], 16, 16, 64, 6666, dev)

    # First formally verify the 12-node FP GPU training graph before running a single training step!
    train_graph = [
        {"op": 0,  "src0": 0,  "src1": 1,  "dst": 6,  "a": 1.0,    "b": 0.5,   "pass_id": 1, "stop_grad": 0},
        {"op": 8,  "src0": 6,  "src1": 0,  "dst": 7,  "a": -8.0,   "b": 8.0,   "pass_id": 1, "stop_grad": 0},
        {"op": 9,  "src0": 7,  "src1": 2,  "dst": 8,  "a": 1.0,    "b": 1e-6,  "pass_id": 1, "stop_grad": 0},
        {"op": 4,  "src0": 8,  "src1": 2,  "dst": 9,  "a": 1.4427, "b": 0.0,   "pass_id": 1, "stop_grad": 0},
        {"op": 7,  "src0": 9,  "src1": 2,  "dst": 10, "a": 1.0,    "b": 1.0,   "pass_id": 1, "stop_grad": 0},
        {"op": 5,  "src0": 10, "src1": 0,  "dst": 11, "a": -1.0,   "b": 1e-35, "pass_id": 1, "stop_grad": 0},
        {"op": 6,  "src0": 8,  "src1": 0,  "dst": 12, "a": -0.5,   "b": 0.0,   "pass_id": 2, "stop_grad": 1},
        {"op": 3,  "src0": 12, "src1": 0,  "dst": 13, "a": 0.5,    "b": 0.0,   "pass_id": 2, "stop_grad": 0},
        {"op": 10, "src0": 13, "src1": 2,  "dst": 14, "a": 1.0,    "b": 1e-12, "pass_id": 2, "stop_grad": 0},
        {"op": 11, "src0": 5,  "src1": 14, "dst": 15, "a": 0.99,   "b": 0.01,  "pass_id": 2, "stop_grad": 0},
        {"op": 9,  "src0": 14, "src1": 15, "dst": 16, "a": -2e-3,  "b": 1e-12, "pass_id": 2, "stop_grad": 0},
        {"op": 8,  "src0": 3,  "src1": 16, "dst": 17, "a": -8.0,   "b": 8.0,   "pass_id": 2, "stop_grad": 0},
    ]
    assert DRV.verify_graph_nodes(train_graph, 18) == 0
    print("[PREFLIGHT OK] 12-node FP GPU training+stability graph verified by rattle_verify_gpu_fp_graph (rc=0)!", flush=True)

    arms = [
        ("dblock_1pass_raw_unbounded",  DiffusionBlocksStableLM("raw_unbounded", n_prelude=1), True,  False),
        ("dblock_1pass_proved_stable",  DiffusionBlocksStableLM("1pass_stable",  n_prelude=1), True,  True),
        ("dblock_2pass_proved_stable",  DiffusionBlocksStableLM("2pass_stable",  n_prelude=1), True,  True),
        ("dblock_2pass_deep2_stable",   DiffusionBlocksStableLM("2pass_stable",  n_prelude=2), True,  True),
        ("loop_bptt_k16",               LoopedRecurrentLM(K=16, trunc_k=16),                   False, False),
        ("huginn_k32_trunc4_stable",    LoopedRecurrentLM(K=32, trunc_k=4, cosine_head=True),  False, True),
        ("loop_bptt_k32",               LoopedRecurrentLM(K=32, trunc_k=32),                   False, False),
    ]

    results = {
        "gpu": torch.cuda.get_device_name(0),
        "so_sha256": hashlib.sha256(SO_PATH.read_bytes()).hexdigest(),
        "data_shas": data_shas,
        "budget_s_per_arm": 45.0,
        "arms": {},
    }
    print("\n================ 45s LONG-HORIZON STABILITY & 2ND-IMPROVEMENT-PASS GPU STUDY ================", flush=True)
    for name, mdl, is_db, use_stab in arms:
        results["arms"][name] = run_long_horizon_arm(name, mdl, is_db, use_stab, splits, va_batches, te_batches, 45.0, dev)

    # Normalize Scott's learning-efficiency index to top=100
    best_eff = max(v["learning_gain_per_sec"] for v in results["arms"].values())
    for v in results["arms"].values():
        v["efficiency_index_100"] = round(100.0 * v["learning_gain_per_sec"] / max(best_eff, 1e-9), 2)

    results["total_proved_sass_launches"] = DRV.launches
    results["total_proved_sass_elements"] = DRV.elements
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\nSAVED {OUT_JSON} (proved SASS launches={DRV.launches}, elements={DRV.elements})")
    print("LONG_HORIZON_45S_STABILITY_STUDY_COMPLETE!")


if __name__ == "__main__":
    main()
