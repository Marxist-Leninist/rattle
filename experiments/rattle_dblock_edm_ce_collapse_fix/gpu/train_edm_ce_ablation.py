"""Controlled Multi-Seed Ablation of DiffusionBlocks K=16 & K=32 Discrete-CE EDM Collapse,
Head-Norm Runaway, and Cosine-Normalized / Hybrid EDM-MSE Fixes on Rattle sm_75 PTX v2+v3.

Matched strictly to the frozen WikiText-2 byte-document protocol (T=32, B=2, W=32, H=64,
seeds 6201/6202/6203, 30s training wall budget) from the K=16 collapse diagnostic:
  - Baseline K=16 MSE-EDM (4 + 1/sigma^2) collapses test bpb to ~6.48, M=1 to ~9.55,
    and drives ||head.weight||_2 to ~26.5 vs BPTT's ~5.83.

Arms:
  1. raw_mse_edm_ce         : Unconstrained head + MSE-EDM w = 4 + 1/sigma^2 (exact collapse control)
  2. uniform_ce_uncapped    : Unconstrained head + w = 1 (isolates 250,004x blowup alone)
  3. inv_edm_ce_uncapped    : Unconstrained head + Rattle PTX db_gpu_inv_edm_weight (no norm cap)
  4. leakage_gated_snr_ce   : Unconstrained head + Rattle PTX db_gpu_leakage_gated_snr_weight (c_skip<=0.25)
  5. cosine_head_inv_edm_ce : Cosine-Normalized Spherical Head (g <= g_max) + db_gpu_inv_edm_weight
  6. hybrid_mse_cosine_ce   : EDM target MSE (exact c_out^2 cancellation) + Leakage-Gated Cosine-Head CE
  7. hybrid_2pass_cosine_ce : O(1)-VRAM detached 2-pass EDM target MSE + Leakage-Gated Cosine-Head CE
  8. loop_bptt              : Matched K-looped Transformer trained with full BPTT (reference)
"""
import argparse
import copy
import hashlib
import json
import math
import os
import pathlib
import random
import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = str(pathlib.Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import native_v2 as nv2
import native_v3 as nv3

DATA = pathlib.Path(os.environ.get("DB_DATA", str(pathlib.Path(_HERE) / "data")))
T = 32
B = 2
W_DIM = 32
H_DIM = 64
EVAL_WINDOWS = 32
SEEDS = (6201, 6202, 6203)


def need(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def read_data():
    m = json.loads((DATA / "manifest.json").read_bytes())
    need(m["schema"] == "wikitext-byte-document.v1", "dataset provenance mismatch")
    out = {}
    seen = set()
    for split, fn in [("train", "train.bin"), ("validation", "validation.bin"), ("test", "test.bin")]:
        meta = m["splits"][split]
        raw = (DATA / fn).read_bytes()
        need(hashlib.sha256(raw).hexdigest() == meta["sha256"], f"sha mismatch on {split}")
        docs = []
        for d in meta["documents"]:
            s, n = d["offset"], d["length"]
            b = raw[s : s + n]
            need(len(b) == n and hashlib.sha256(b).hexdigest() == d["sha256"], "doc digest mismatch")
            need(d["sha256"] not in seen, "duplicate doc across splits")
            seen.add(d["sha256"])
            if n >= T + 1:
                docs.append((s, n, d["sha256"]))
        need(bool(docs), f"no eligible docs in {split}")
        out[split] = (raw, docs, meta["sha256"])
    return out


def sample_batch(split, rng, count=B):
    raw, docs, _ = split
    xx, yy = [], []
    for _ in range(count):
        s, n, _ = docs[rng.randrange(len(docs))]
        p = s + rng.randrange(n - T)
        row = raw[p : p + T + 1]
        xx.append(list(row[:-1]))
        yy.append(list(row[1:]))
    return torch.tensor(xx, dtype=torch.long), torch.tensor(yy, dtype=torch.long)


def sigma_draw(g, b, sigma_min=0.002, sigma_max=80.0):
    out = []
    while len(out) < b:
        s = math.exp(-1.2 + 1.2 * float(torch.randn((), generator=g)))
        if sigma_min <= s <= sigma_max:
            out.append(s)
    return torch.tensor(out, dtype=torch.float32)


class Block(nn.Module):
    def __init__(self, w, h):
        super().__init__()
        self.an = nn.LayerNorm(w)
        self.fn = nn.LayerNorm(w)
        self.q = nv2.Linear(w, w)
        self.k = nv2.Linear(w, w)
        self.v = nv2.Linear(w, w)
        self.out = nv2.Linear(w, w)
        self.up = nv2.Linear(w, h)
        self.down = nv2.Linear(h, w)
        self.heads = 4

    def forward(self, x, mask):
        bsz, seq, w = x.shape
        d = w // self.heads
        u = self.an(x)
        q = self.q(u).view(bsz, seq, self.heads, d).transpose(1, 2)
        k = self.k(u).view(bsz, seq, self.heads, d).transpose(1, 2)
        v = self.v(u).view(bsz, seq, self.heads, d).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(d)
        scores = scores.masked_fill(~mask, -float("inf"))
        a = torch.softmax(scores, dim=-1) @ v
        x = x + self.out(a.transpose(1, 2).contiguous().reshape(bsz, seq, w))
        return x + self.down(F.relu(self.up(self.fn(x))))


class CosineSphericalHead(nn.Module):
    """Cosine-Normalized Spherical Output Head matching proved Rattle PTX db_gpu_cosine_head_logits.
    Logits: g * clamp(<x, W_c> / (||x||_eps * ||W_c||_eps), -1, 1) with bounded g in [g_min, g_max].
    Algebraically invariant to W -> lambda * W (thm_cosine_head_scale_invariance),
    so effective head norm CANNOT run away and |logit_c| <= g_max unconditionally!
    """

    def __init__(self, w, vocab=256, g_init=4.0, g_min=1.0, g_max=8.0, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(vocab, w))
        nn.init.normal_(self.weight, std=1.0 / math.sqrt(w))
        self.g_min = float(g_min)
        self.g_max = float(g_max)
        self.eps = float(eps)
        # Parameterize g smoothly inside (g_min, g_max) via sigmoid so g NEVER violates bounds!
        p0 = (g_init - self.g_min) / (self.g_max - self.g_min)
        p0 = min(max(p0, 1e-4), 1.0 - 1e-4)
        self.raw_g = nn.Parameter(torch.tensor(math.log(p0 / (1.0 - p0)), dtype=torch.float32))

    def current_scale(self):
        return self.g_min + (self.g_max - self.g_min) * torch.sigmoid(self.raw_g)

    def forward(self, x, use_ptx_eval=False):
        g = self.current_scale()
        if use_ptx_eval and (not self.training):
            return nv3.cosine_head_logits(x, self.weight, scale=float(g.item()), eps=self.eps)
        x_norm = torch.sqrt((x * x).sum(dim=-1, keepdim=True) + self.eps)
        w_norm = torch.sqrt((self.weight * self.weight).sum(dim=-1, keepdim=True) + self.eps)
        cos = ((x / x_norm) @ (self.weight / w_norm).T).clamp(-1.0, 1.0)
        return g * cos


class AblationModel(nn.Module):
    def __init__(self, arm, w, h, t, k, seed, g_max=8.0):
        super().__init__()
        self.arm = arm
        self.w = w
        self.t = t
        self.k = k
        self.use_cosine = arm in (
            "cosine_head_inv_edm_ce",
            "cosine_head_leakage_gated_ce",
            "cosine_head_2pass_inv_edm",
            "hybrid_mse_cosine_ce",
            "hybrid_2pass_cosine_ce",
        )
        torch.manual_seed(seed)
        self.emb = nn.Embedding(256, w)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.pos = nn.Parameter(torch.empty(t, w))
        nn.init.normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList([Block(w, h)])
        self.final = nn.LayerNorm(w)
        if self.use_cosine:
            self.head = CosineSphericalHead(w, 256, g_init=3.5, g_min=1.0, g_max=g_max, eps=1e-6)
        else:
            self.head = nv2.Linear(w, 256)
        g = torch.Generator().manual_seed(332211 + w)
        cb = torch.randn((256, w), generator=g)
        cb = 0.5 * math.sqrt(w) * F.normalize(cb, dim=-1)
        self.register_buffer("codebook", cb)
        if arm in ("hybrid_mse_cosine_ce", "hybrid_2pass_cosine_ce"):
            with torch.no_grad():
                self.head.weight.copy_(F.normalize(cb, dim=-1))
        self.register_buffer("time_direction", torch.linspace(-1, 1, w))
        self.register_buffer("ar_mask", torch.ones(t, t, dtype=torch.bool).tril())
        self.register_buffer("db_mask", nv2.mask(t))

    def head_weight_norm(self):
        return float(self.head.weight.data.norm().item())

    def effective_head_scale(self):
        if self.use_cosine:
            return float(self.head.current_scale().item())
        return float(self.head.weight.data.norm().item())

    def clean(self, x):
        return self.emb(x) + self.pos[: x.shape[1]]

    def forward_loop_bptt(self, x):
        h = self.clean(x)
        mask = self.ar_mask[: x.shape[1], : x.shape[1]]
        for _ in range(self.k):
            h = self.blocks[0](h, mask)
        return self.head(self.final(h))

    def mixed(self, x, z, tcond):
        seq = x.shape[1]
        clean = self.clean(x)
        noisy = z + self.pos[:seq] + tcond[:, None, None] * self.time_direction
        return torch.cat([clean, noisy], dim=1)

    def denoise_with_f(self, x, z, sigma):
        seq = x.shape[1]
        s2 = sigma * sigma
        den = s2 + 0.25
        cskip = 0.25 / den
        cout = sigma * 0.5 / den.sqrt()
        cin = den.rsqrt()
        cnoise = sigma.log() / 4.0
        zero = torch.zeros_like(z)
        scaled = nv2.blend(z, zero, cin, torch.zeros_like(cin))
        h = self.mixed(x, scaled, cnoise)
        mask = self.db_mask if seq == self.t else nv2.mask(seq)
        f = self.final(self.blocks[0](h, mask)[:, seq:])
        d = nv2.blend(z, f, cskip, cout)
        return d, f

    def denoise(self, x, z, sigma):
        d, _ = self.denoise_with_f(x, z, sigma)
        return d

    def sample_logits(self, x, eps, steps):
        bsz = x.shape[0]
        rho = 7.0
        lo = 0.002
        hi = 80.0
        sig = [(hi ** (1.0 / rho) + (lo ** (1.0 / rho) - hi ** (1.0 / rho)) * i / max(1, steps - 1)) ** rho for i in range(steps)]
        sig[0] = 80.0
        sig.append(0.0)
        z = 80.0 * eps
        for a, b in zip(sig, sig[1:]):
            d = self.denoise(x, z, torch.full((bsz,), a, device=x.device))
            z = nv2.euler(z, d, a, b)
        if self.use_cosine:
            return self.head(z, use_ptx_eval=True)
        return self.head(z)

    def eval_logits_and_metrics(self, x, y, ng, draws=1, tau=1.0):
        if self.arm == "loop_bptt":
            logits = self.forward_loop_bptt(x)
            lp = nv2.scaled_log_softmax(logits, tau=tau)
            return lp, logits
        lp_list = []
        last_logits = None
        for _ in range(draws):
            eps = torch.randn((x.shape[0], x.shape[1], self.w), generator=ng).cuda()
            logits = self.sample_logits(x, eps, self.k)
            last_logits = logits
            lp_list.append(nv2.scaled_log_softmax(logits, tau=tau))
        if draws == 1:
            return lp_list[0], last_logits
        return nv2.mix_logprobs(torch.stack(lp_list, dim=0).contiguous()), last_logits


def evaluate_full(m, split, seed, windows=EVAL_WINDOWS, draws_list=(1, 4, 16), tau=1.0):
    """Evaluates M=1, M=4, M=16 with exact NLL, bpb, top-1, max-confidence, ECE gap,
    max per-token NLL spike, and max |logit|."""
    m.eval()
    out = {}
    with torch.no_grad():
        for draws in draws_list:
            if m.arm == "loop_bptt" and draws != 1:
                out[str(draws)] = out["1"]
                continue
            d_rng = random.Random(seed)
            ng = torch.Generator().manual_seed(seed + 900)
            n = 0
            loss_sum = 0.0
            correct = 0
            conf_sum = 0.0
            max_tok_nll = 0.0
            max_abs_logit = 0.0
            t0 = time.perf_counter()
            for _ in range(windows // B):
                x, y = sample_batch(split, d_rng)
                x, y = x.cuda(), y.cuda()
                lp, logits = m.eval_logits_and_metrics(x, y, ng, draws=draws, tau=tau)
                tok_nll = -lp.gather(-1, y[..., None]).squeeze(-1)
                probs = lp.exp()
                max_p = probs.max(dim=-1).values
                n += y.numel()
                loss_sum += float(tok_nll.sum().item())
                correct += int((lp.argmax(dim=-1) == y).sum().item())
                conf_sum += float(max_p.sum().item())
                max_tok_nll = max(max_tok_nll, float(tok_nll.max().item()))
                max_abs_logit = max(max_abs_logit, float(logits.abs().max().item()))
            torch.cuda.synchronize()
            secs = time.perf_counter() - t0
            mean_nll = loss_sum / n
            top1 = correct / n
            mean_conf = conf_sum / n
            out[str(draws)] = {
                "bpb": mean_nll / math.log(2.0),
                "nll_nats": mean_nll,
                "top1": top1,
                "mean_max_conf": mean_conf,
                "overconf_gap": mean_conf - top1,
                "max_token_nll_nats": max_tok_nll,
                "max_abs_logit": max_abs_logit,
                "seconds": secs,
            }
    return out


def compute_loss_1pass(m, x, y, sig, eps, arm, max_cskip=0.25, ce_beta=0.35):
    clean = m.codebook[y]
    z = nv2.blend(clean, eps, torch.ones_like(sig), sig)
    d, f = m.denoise_with_f(x, z, sig)
    if arm == "raw_mse_edm_ce":
        logits = m.head(d)
        ce = F.cross_entropy(logits.transpose(1, 2), y, reduction="none").mean(1)
        w = (sig * sig + 0.25) / (0.25 * sig * sig)
        return (w * ce).mean()
    elif arm == "uniform_ce_uncapped":
        logits = m.head(d)
        ce = F.cross_entropy(logits.transpose(1, 2), y, reduction="none").mean(1)
        return ce.mean()
    elif arm == "inv_edm_ce_uncapped":
        logits = m.head(d)
        ce = F.cross_entropy(logits.transpose(1, 2), y, reduction="none").mean(1)
        w = nv3.inv_edm_weight(sig, sigma_data_sq=0.25)
        return (w * ce).mean()
    elif arm == "leakage_gated_snr_ce":
        logits = m.head(d)
        ce = F.cross_entropy(logits.transpose(1, 2), y, reduction="none").mean(1)
        w = nv3.leakage_gated_snr_weight(sig, sigma_data_sq=0.25, max_cskip=max_cskip)
        return (w * ce).mean()
    elif arm == "cosine_head_inv_edm_ce":
        logits = m.head(d)
        ce = F.cross_entropy(logits.transpose(1, 2), y, reduction="none").mean(1)
        w = nv3.inv_edm_weight(sig, sigma_data_sq=0.25)
        return (w * ce).mean()
    elif arm == "cosine_head_leakage_gated_ce":
        logits = m.head(d)
        ce = F.cross_entropy(logits.transpose(1, 2), y, reduction="none").mean(1)
        w = nv3.leakage_gated_snr_weight(sig, sigma_data_sq=0.25, max_cskip=max_cskip)
        return (w * ce).mean()
    elif arm == "hybrid_mse_cosine_ce":
        # Exact algebraic cancellation of w_edm * ||d - clean||^2 = ||f - f*||^2
        # where f* = (2*sig*clean - 0.5*eps) / sqrt(sig^2 + 0.25) -> ZERO 1/sigma^2 cancellation!
        inv_r = (sig * sig + 0.25).rsqrt()[:, None, None]
        f_star = (2.0 * sig[:, None, None] * clean - 0.5 * eps) * inv_r
        loss_mse = F.mse_loss(f, f_star)
        with torch.no_grad():
            _ = nv3.edm_mse_row_loss(d.detach(), clean, sig, sigma_data_sq=0.25)
        # Leakage-gated bounded-SNR Cosine-Head CE (zeroes CE when c_skip > max_cskip!)
        logits = m.head(d)
        ce = F.cross_entropy(logits.transpose(1, 2), y, reduction="none").mean(1)
        w_ce = nv3.leakage_gated_snr_weight(sig, sigma_data_sq=0.25, max_cskip=max_cskip)
        loss_ce = (w_ce * ce).mean()
        return loss_mse + ce_beta * loss_ce
    else:
        raise ValueError(f"unknown 1-pass arm {arm}")


def run_detached_2pass_cosine(m, x, y, sig1, eps, max_cskip=0.50, step_ratio=0.5, use_gate=True):
    """O(1)-VRAM detached 2-pass Cosine-Normalized Spherical Head + Bounded-SNR / Leakage-Gated CE.
    Pass 1 frees its autograd graph before Pass 2 trains on the model's own descending Euler state z2.
    """
    clean = m.codebook[y]
    z1 = nv2.blend(clean, eps, torch.ones_like(sig1), sig1)
    d1 = m.denoise(x, z1, sig1)
    logits1 = m.head(d1)
    ce1 = F.cross_entropy(logits1.transpose(1, 2), y, reduction="none").mean(1)
    w1 = nv3.leakage_gated_snr_weight(sig1, sigma_data_sq=0.25, max_cskip=max_cskip) if use_gate else nv3.inv_edm_weight(sig1, sigma_data_sq=0.25)
    loss1 = 0.5 * (w1 * ce1).mean()
    z1_det = z1.detach()
    d1_det = d1.detach()
    l1_val = float(loss1.detach())
    loss1.backward()
    del z1, d1, logits1, ce1, w1, loss1

    with torch.no_grad():
        sig2 = (sig1 * step_ratio).clamp(min=0.002)
        rows = []
        for bi in range(x.shape[0]):
            s_cur = float(sig1[bi].item())
            s_nxt = min(float(sig2[bi].item()), s_cur)
            rows.append(nv2.euler(z1_det[bi : bi + 1], d1_det[bi : bi + 1], s_cur, s_nxt))
        z2 = torch.cat(rows, dim=0).detach()

    d2 = m.denoise(x, z2, sig2)
    logits2 = m.head(d2)
    ce2 = F.cross_entropy(logits2.transpose(1, 2), y, reduction="none").mean(1)
    w2 = nv3.leakage_gated_snr_weight(sig2, sigma_data_sq=0.25, max_cskip=max_cskip) if use_gate else nv3.inv_edm_weight(sig2, sigma_data_sq=0.25)
    loss2 = 0.5 * (w2 * ce2).mean()
    l2_val = float(loss2.detach())
    loss2.backward()
    return l1_val + l2_val


def run_detached_2pass_hybrid(m, x, y, sig1, eps, max_cskip=0.50, ce_beta=1.5, step_ratio=0.5):
    """O(1)-VRAM detached 2-pass Hybrid (exact cancellation-free EDM target MSE + Leakage-Gated Cosine-Head CE).
    Pass 1 frees its autograd graph before Pass 2 runs on the model's self-generated Euler state z2.
    """
    clean = m.codebook[y]
    # Pass 1
    z1 = nv2.blend(clean, eps, torch.ones_like(sig1), sig1)
    d1, f1 = m.denoise_with_f(x, z1, sig1)
    inv_r1 = (sig1 * sig1 + 0.25).rsqrt()[:, None, None]
    f1_star = (2.0 * sig1[:, None, None] * clean - 0.5 * eps) * inv_r1
    loss_mse1 = F.mse_loss(f1, f1_star)
    with torch.no_grad():
        _ = nv3.edm_mse_row_loss(d1.detach(), clean, sig1, sigma_data_sq=0.25)
    logits1 = m.head(d1)
    ce1 = F.cross_entropy(logits1.transpose(1, 2), y, reduction="none").mean(1)
    w_ce1 = nv3.leakage_gated_snr_weight(sig1, sigma_data_sq=0.25, max_cskip=max_cskip)
    loss1 = 0.5 * (loss_mse1 + ce_beta * (w_ce1 * ce1).mean())
    z1_det = z1.detach()
    d1_det = d1.detach()
    l1_val = float(loss1.detach())
    loss1.backward()
    del z1, d1, f1, logits1, ce1, w_ce1, loss_mse1, loss1

    # Self-generated Euler state z2 along descending trajectory (strictly zero grad!)
    with torch.no_grad():
        sig2 = (sig1 * step_ratio).clamp(min=0.05)
        rows = []
        for bi in range(x.shape[0]):
            s_cur = float(sig1[bi].item())
            s_nxt = min(float(sig2[bi].item()), s_cur)
            rows.append(nv2.euler(z1_det[bi : bi + 1], d1_det[bi : bi + 1], s_cur, s_nxt))
        z2 = torch.cat(rows, dim=0).detach()

    # Pass 2: local forward + backward on self-generated z2 (O(1) activation VRAM!)
    d2, f2 = m.denoise_with_f(x, z2, sig2)
    s2_sq = sig2 * sig2
    cskip2 = (0.25 / (s2_sq + 0.25))[:, None, None]
    cout2 = (sig2 * 0.5 / (s2_sq + 0.25).sqrt())[:, None, None]
    f2_star = ((clean - cskip2 * z2) / cout2).clamp(-20.0, 20.0)
    loss_mse2 = F.mse_loss(f2, f2_star)
    logits2 = m.head(d2)
    ce2 = F.cross_entropy(logits2.transpose(1, 2), y, reduction="none").mean(1)
    w_ce2 = nv3.leakage_gated_snr_weight(sig2, sigma_data_sq=0.25, max_cskip=max_cskip)
    loss2 = 0.5 * (loss_mse2 + ce_beta * (w_ce2 * ce2).mean())
    l2_val = float(loss2.detach())
    loss2.backward()
    return l1_val + l2_val


def run_arm_seed(data, arm, depth, seed, wall_target, g_max, max_cskip, ce_beta):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.cuda.empty_cache()

    m = AblationModel(arm, W_DIM, H_DIM, T, depth, seed, g_max=g_max).cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=0.01)
    params = list(m.parameters())

    rng = random.Random(seed)
    sg = torch.Generator().manual_seed(seed + 111)
    ng = torch.Generator().manual_seed(seed + 222)

    nv2.reset()
    nv3.reset_v3()
    torch.cuda.reset_peak_memory_stats()

    init_head_norm = m.head_weight_norm()
    init_eff_scale = m.effective_head_scale()
    head_norm_trace = [{"step": 0, "wall_s": 0.0, "head_norm": init_head_norm, "eff_scale": init_eff_scale}]

    best_dev_m1 = float("inf")
    best_dev_m4 = float("inf")
    best_step = 0
    best_state = None
    probe_trace = []
    skipped_nonfinite = 0
    clipped_steps = 0
    train_peak_mb = 0.0
    train_act_delta_mb = 0.0

    train_wall = 0.0
    step = 0
    last_probe_wall = 0.0
    probe_interval = max(5.0, wall_target / 4.0)

    while train_wall < wall_target:
        t0 = time.perf_counter()
        if step == 4:
            torch.cuda.synchronize()
            base_alloc_mb = torch.cuda.memory_allocated() / 1e6
            torch.cuda.reset_peak_memory_stats()
        m.train()
        opt.zero_grad(set_to_none=True)
        x, y = sample_batch(data["train"], rng)
        x, y = x.cuda(), y.cuda()

        if arm == "loop_bptt":
            logits = m.forward_loop_bptt(x)
            loss = F.cross_entropy(logits.transpose(1, 2), y)
            loss_val = float(loss.detach())
            loss.backward()
        elif arm == "cosine_head_2pass_inv_edm":
            sig = sigma_draw(sg, B).cuda()
            eps = torch.randn((B, T, W_DIM), generator=ng).cuda()
            loss_val = run_detached_2pass_cosine(m, x, y, sig, eps, max_cskip=max_cskip, use_gate=True)
        elif arm == "hybrid_2pass_cosine_ce":
            sig = sigma_draw(sg, B).cuda()
            eps = torch.randn((B, T, W_DIM), generator=ng).cuda()
            loss_val = run_detached_2pass_hybrid(m, x, y, sig, eps, max_cskip=max_cskip, ce_beta=ce_beta)
        else:
            sig = sigma_draw(sg, B).cuda()
            eps = torch.randn((B, T, W_DIM), generator=ng).cuda()
            loss = compute_loss_1pass(m, x, y, sig, eps, arm, max_cskip=max_cskip, ce_beta=ce_beta)
            loss_val = float(loss.detach())
            if math.isfinite(loss_val):
                loss.backward()

        # Clip/gate (raw baseline uses standard clip_grad_norm_(1.0) just like raw v2; others use Rattle PTX gate)
        if arm == "raw_mse_edm_ce":
            if math.isfinite(loss_val):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
            else:
                skipped_nonfinite += 1
        else:
            grads = [p.grad for p in params if p.grad is not None]
            nsq, bad = nv2.finite_norm_sq(grads)
            if bad > 0 or not math.isfinite(nsq) or not math.isfinite(loss_val):
                skipped_nonfinite += 1
            else:
                if nsq > 1.0:
                    sc = 1.0 / math.sqrt(nsq)
                    for gr in grads:
                        nv2.scale_clamp_(gr, scale=sc, max_abs=1.0)
                    clipped_steps += 1
                opt.step()

        torch.cuda.synchronize()
        train_wall += time.perf_counter() - t0
        step += 1
        if step == 5:
            train_peak_mb = torch.cuda.max_memory_allocated() / 1e6
            train_act_delta_mb = max(0.0, train_peak_mb - base_alloc_mb)

        if train_wall - last_probe_wall >= probe_interval or train_wall >= wall_target:
            last_probe_wall = train_wall
            ev = evaluate_full(m, data["validation"], seed + 500, windows=16, draws_list=(1, 4), tau=1.0)
            m1_bpb = ev["1"]["bpb"]
            m4_bpb = ev["4"]["bpb"]
            hn = m.head_weight_norm()
            es = m.effective_head_scale()
            head_norm_trace.append({"step": step, "wall_s": round(train_wall, 3), "head_norm": hn, "eff_scale": es})
            probe_trace.append({
                "step": step,
                "wall_s": round(train_wall, 3),
                "dev_m1_bpb": m1_bpb,
                "dev_m4_bpb": m4_bpb,
                "dev_m1_overconf": ev["1"]["overconf_gap"],
                "head_norm": hn,
                "eff_scale": es,
            })
            if m4_bpb < best_dev_m4 and math.isfinite(m4_bpb):
                best_dev_m4 = m4_bpb
                best_dev_m1 = m1_bpb
                best_step = step
                best_state = copy.deepcopy(m.state_dict())

    peak_alloc_mb = train_peak_mb if train_peak_mb > 0 else (torch.cuda.max_memory_allocated() / 1e6)
    final_head_norm = m.head_weight_norm()
    final_eff_scale = m.effective_head_scale()

    final_test = evaluate_full(m, data["test"], seed + 700, windows=EVAL_WINDOWS, draws_list=(1, 4, 16), tau=1.0)

    rollback_test = None
    if best_state is not None:
        m.load_state_dict(best_state)
        rollback_test = evaluate_full(m, data["test"], seed + 700, windows=EVAL_WINDOWS, draws_list=(1, 4, 16), tau=1.0)

    late_drift_m1 = final_test["1"]["bpb"] - (rollback_test["1"]["bpb"] if rollback_test else final_test["1"]["bpb"])
    late_drift_m4 = final_test["4"]["bpb"] - (rollback_test["4"]["bpb"] if rollback_test else final_test["4"]["bpb"])
    late_drift_m16 = final_test["16"]["bpb"] - (rollback_test["16"]["bpb"] if rollback_test else final_test["16"]["bpb"])

    return {
        "arm": arm,
        "depth_K": depth,
        "seed": seed,
        "steps": step,
        "train_wall_s": train_wall,
        "ms_per_step": 1000.0 * train_wall / max(1, step),
        "peak_alloc_mb": peak_alloc_mb,
        "train_act_delta_mb": train_act_delta_mb,
        "params": sum(p.numel() for p in params),
        "use_cosine_head": m.use_cosine,
        "g_max": g_max if m.use_cosine else None,
        "init_head_norm": init_head_norm,
        "final_head_norm": final_head_norm,
        "final_eff_scale": final_eff_scale,
        "best_dev_step": best_step,
        "best_dev_m1_bpb": best_dev_m1,
        "best_dev_m4_bpb": best_dev_m4,
        "final_test": final_test,
        "rollback_test": rollback_test,
        "late_drift_m1_bpb": late_drift_m1,
        "late_drift_m4_bpb": late_drift_m4,
        "late_drift_m16_bpb": late_drift_m16,
        "clipped_steps": clipped_steps,
        "skipped_nonfinite": skipped_nonfinite,
        "probe_trace": probe_trace,
        "head_norm_trace": head_norm_trace,
        "nv2_counts": dict(nv2.COUNT),
        "nv3_counts": dict(nv3.COUNT_V3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ptx-v2", required=True)
    ap.add_argument("--ptx-v3", required=True)
    ap.add_argument("--depth", type=int, default=16)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--wall-target", type=float, default=30.0)
    ap.add_argument("--g-max", type=float, default=8.0)
    ap.add_argument("--max-cskip", type=float, default=0.25)
    ap.add_argument("--ce-beta", type=float, default=0.35)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    nv2.load(args.ptx_v2)
    qual = nv3.qualify_v3(args.ptx_v3)
    (out_dir / "qualify_v3_report.json").write_text(json.dumps(qual, indent=2))
    print("QUALIFY_V3:", json.dumps(qual), flush=True)
    need(qual["all_pass"], "PTX v3 hardware qualification failed!")

    data = read_data()
    all_runs = []
    for arm in args.arms:
        for seed in args.seeds:
            out_file = out_dir / f"k{args.depth}-{arm}-{seed}.json"
            print(f"RUN K={args.depth} arm={arm} seed={seed} ...", flush=True)
            res = run_arm_seed(data, arm, args.depth, seed, args.wall_target, args.g_max, args.max_cskip, args.ce_beta)
            out_file.write_text(json.dumps(res, indent=2))
            all_runs.append(res)
            ft = res["final_test"]
            print(
                f"  DONE steps={res['steps']} peak={res['peak_alloc_mb']:.1f}MB "
                f"||W||={res['final_head_norm']:.2f} eff_g={res['final_eff_scale']:.2f} "
                f"M1={ft['1']['bpb']:.4f} M4={ft['4']['bpb']:.4f} M16={ft['16']['bpb']:.4f} "
                f"overconf={ft['1']['overconf_gap']:+.3f} driftM1={res['late_drift_m1_bpb']:+.4f}",
                flush=True,
            )

    # Aggregate summary by arm
    summary = {"depth_K": args.depth, "wall_target_s": args.wall_target, "g_max": args.g_max, "arms": {}}
    for arm in args.arms:
        rows = [r for r in all_runs if r["arm"] == arm]
        def avg(fn):
            vals = [fn(r) for r in rows]
            m = sum(vals) / len(vals)
            sd = math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals))
            return m, sd
        m1_m, m1_s = avg(lambda r: r["final_test"]["1"]["bpb"])
        m4_m, m4_s = avg(lambda r: r["final_test"]["4"]["bpb"])
        m16_m, m16_s = avg(lambda r: r["final_test"]["16"]["bpb"])
        rb1_m, rb1_s = avg(lambda r: r["rollback_test"]["1"]["bpb"])
        rb16_m, rb16_s = avg(lambda r: r["rollback_test"]["16"]["bpb"])
        hn_m, hn_s = avg(lambda r: r["final_head_norm"])
        eg_m, eg_s = avg(lambda r: r["final_eff_scale"])
        oc_m, oc_s = avg(lambda r: r["final_test"]["1"]["overconf_gap"])
        mxn_m, _ = avg(lambda r: r["final_test"]["1"]["max_token_nll_nats"])
        mxl_m, _ = avg(lambda r: r["final_test"]["1"]["max_abs_logit"])
        dr1_m, _ = avg(lambda r: r["late_drift_m1_bpb"])
        vram_m, _ = avg(lambda r: r["peak_alloc_mb"])
        act_m, _ = avg(lambda r: r["train_act_delta_mb"])
        st_m, _ = avg(lambda r: r["steps"])
        summary["arms"][arm] = {
            "n_seeds": len(rows),
            "final_M1_bpb_mean": m1_m, "final_M1_bpb_std": m1_s,
            "final_M4_bpb_mean": m4_m, "final_M4_bpb_std": m4_s,
            "final_M16_bpb_mean": m16_m, "final_M16_bpb_std": m16_s,
            "rollback_M1_bpb_mean": rb1_m, "rollback_M1_bpb_std": rb1_s,
            "rollback_M16_bpb_mean": rb16_m, "rollback_M16_bpb_std": rb16_s,
            "final_head_norm_mean": hn_m, "final_head_norm_std": hn_s,
            "final_eff_scale_mean": eg_m, "final_eff_scale_std": eg_s,
            "M1_overconf_gap_mean": oc_m, "M1_overconf_gap_std": oc_s,
            "M1_max_token_nll_nats_mean": mxn_m,
            "M1_max_abs_logit_mean": mxl_m,
            "late_drift_M1_bpb_mean": dr1_m,
            "peak_alloc_mb_mean": vram_m,
            "train_act_delta_mb_mean": act_m,
            "steps_mean": st_m,
            "total_nv3_cosine_logits": sum(r["nv3_counts"]["cosine_head_logits"] for r in rows),
            "total_nv3_weight_elems": sum(
                r["nv3_counts"]["inv_edm_weight_elems"] + r["nv3_counts"]["leakage_gated_elems"] for r in rows
            ),
            "total_nv3_mse_rows": sum(r["nv3_counts"]["edm_mse_loss_rows"] for r in rows),
        }
    (out_dir / f"summary_k{args.depth}.json").write_text(json.dumps(summary, indent=2))
    print(f"SUMMARY_K{args.depth}:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
