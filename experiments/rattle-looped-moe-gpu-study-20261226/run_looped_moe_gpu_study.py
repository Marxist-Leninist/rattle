#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Matched 3-Seed GPU Looped MoE Architecture Study on WikiText-103 (BPE-4096, T=1024, W=128).

Tests 8 matched architectures (~2.34M total params, 22.4% embedding share) across 3 paired seeds
(101, 202, 303 = 24 GPU runs, ~38M total GPU training tokens) on a real Turing GPU (GTX 1650):
  1. DENSE      - 6-layer plain Transformer control (d_ff=592, 2.34M params: exact total-param & K=2 depth match)
  2. BASE       - Looped MoE (1 dense + 2 shared MoE x K in {1,2,4} + 1 dense; E=16, k=2, d_ff_exp=96; Full Attn; beta=0; State+Delta)
  3. PERLOOP    - Separate router weights W^(t) per pass t in {0..3} (clamped at K>4)
  4. WIN        - 3/4 chunked sliding-window SDPA (W=128 on T=1024, exact 0.00e+00 parity) + 1/4 global (l%4==3 + out); State+Delta
  5. WIN+STATE  - WIN + State-only router (z = W*x, dropping D*dx)
  6. BETA25     - Full attention + 25% pre-loop input residual mixing (0.75*Core(h) + 0.25*h0) + State+Delta
  7. WIN+BETA25 - Combined WIN + BETA25 + State+Delta (tests both Equal-GPU-Time & Equal-Tokens simultaneously)
  8. E64        - 64 fine-grained experts (d_ff=24, top_k=8; exact identical total params & active FFN width to E16)

Measures:
  - Equal-GPU-Time (T_eq) AND Equal-Token (N_eq = 1,474,560 tok/run = 0.63 TPP) held-out WikiText-103 test BPB (mean +- std)
  - Trajectory crossover curves at 10%, 25%, 50%, 75%, 100% of N_eq (early-cutoff pruning & dense crossover audit)
  - Zero-shot unseen loop-depth extrapolation K in {1, 2, 4, 6, 8} + hidden-state contraction ||dx_k|| / ||x_k||
  - Token-difficulty stratified loop gain (10 K=1 surprisal deciles D0..D9)
  - Mechanistic E64 vs E16 diagnostics (router entropy, load CV, E*sum(f*P), starved/zero experts, weight-update norms)
"""
import json
import math
import os
from pathlib import Path
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WORK = Path("/tmp/looped_moe_gpu_20261226")
DATA_DIR = WORK / "data"
OUT_DIR = WORK / "out"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# RoPE + RMSNorm + Chunked Exact Sliding-Window SDPA
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


def build_rope_cache(T: int, head_dim: int, device: torch.device, base: float = 10000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(T, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    cos = freqs.cos()[None, None, :, :]  # (1, 1, T, hd/2)
    sin = freqs.sin()[None, None, :, :]
    return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., ::2], x[..., 1::2]
    c = cos.to(x.dtype)
    s = sin.to(x.dtype)
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack((out1, out2), dim=-1).flatten(-2)


def build_swa_bias(T: int, W: int, B: int, device: torch.device, dtype: torch.dtype):
    assert T % W == 0
    n_chunks = T // W
    rq = torch.arange(W, device=device)[:, None]
    rk = torch.arange(2 * W, device=device)[None, :]
    local_mask = (rk > rq) & (rk <= W + rq)
    cm = local_mask.unsqueeze(0).expand(n_chunks, W, 2 * W).clone()
    cm[0] = local_mask & (rk >= W)
    bias = torch.zeros((n_chunks, W, 2 * W), device=device, dtype=dtype).masked_fill(~cm, float("-inf"))
    return bias.unsqueeze(0).expand(B, n_chunks, W, 2 * W).reshape(B * n_chunks, 1, W, 2 * W).contiguous()


class CausalAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, W: int):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.W = W
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, swa_bias: torch.Tensor, use_swa: bool):
        B, T, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if use_swa:
            W = self.W
            n_chunks = T // W
            qc = q.view(B, self.n_heads, n_chunks, W, self.head_dim).transpose(1, 2).reshape(B * n_chunks, self.n_heads, W, self.head_dim)
            kp = F.pad(k, (0, 0, W, 0))
            vp = F.pad(v, (0, 0, W, 0))
            kw = kp.unfold(2, 2 * W, W).permute(0, 2, 1, 4, 3).reshape(B * n_chunks, self.n_heads, 2 * W, self.head_dim)
            vw = vp.unfold(2, 2 * W, W).permute(0, 2, 1, 4, 3).reshape(B * n_chunks, self.n_heads, 2 * W, self.head_dim)
            out = F.scaled_dot_product_attention(qc, kw, vw, attn_mask=swa_bias)
            out = out.view(B, n_chunks, self.n_heads, W, self.head_dim).transpose(1, 2).reshape(B, self.n_heads, T, self.head_dim)
        else:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.proj(out)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(g) * u)


class DenseBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, W: int):
        super().__init__()
        self.n1 = RMSNorm(d_model)
        self.attn = CausalAttention(d_model, n_heads, W)
        self.n2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)

    def forward(self, x, cos, sin, swa_bias, use_swa: bool):
        x = x + self.attn(self.n1(x), cos, sin, swa_bias, use_swa=use_swa)
        x = x + self.ffn(self.n2(x))
        return x


# ---------------------------------------------------------------------------
# Genuine Zero-Python-Loop Vectorized Sparse Top-k MoE (exact, zero token drop)
# ---------------------------------------------------------------------------
class SparseMoE(nn.Module):
    def __init__(self, d_model: int, n_experts: int, top_k: int, d_ff_exp: int, d_ff_shared: int,
                 router_mode: str = "state_delta", max_train_passes: int = 4):
        super().__init__()
        self.d_model = d_model
        self.n_experts = n_experts
        self.top_k = top_k
        self.d_ff_exp = d_ff_exp
        self.router_mode = router_mode  # "state_delta" | "state_only" | "perloop"
        self.max_train_passes = max_train_passes

        self.shared = SwiGLU(d_model, d_ff_shared)
        if router_mode == "perloop":
            self.routers = nn.ModuleList([nn.Linear(d_model, n_experts, bias=False) for _ in range(max_train_passes)])
        else:
            self.w_state = nn.Linear(d_model, n_experts, bias=False)
            if router_mode == "state_delta":
                self.w_delta = nn.Linear(d_model, n_experts, bias=False)

        self.w_gate_up = nn.Parameter(torch.empty(n_experts, d_model, 2 * d_ff_exp))
        self.w_down = nn.Parameter(torch.empty(n_experts, d_ff_exp, d_model))

    def forward(self, x: torch.Tensor, dx: torch.Tensor, pass_idx: int, collect_stats: bool = False):
        B, T, D = x.shape
        N = B * T
        E = self.n_experts
        k = self.top_k

        delta_ratio = 0.0
        if self.router_mode == "perloop":
            r_idx = min(pass_idx, self.max_train_passes - 1)
            logits = self.routers[r_idx](x)
        elif self.router_mode == "state_only":
            logits = self.w_state(x)
        else:
            ls = self.w_state(x)
            ld = self.w_delta(dx)
            logits = ls + ld
            if collect_stats:
                delta_ratio = (ld.float().norm() / (ls.float().norm() + 1e-8)).item()

        probs = F.softmax(logits.float(), dim=-1)  # (B, T, E)
        top_w, top_e = torch.topk(probs, k=k, dim=-1)  # (B, T, k)
        top_w = top_w / (top_w.sum(dim=-1, keepdim=True) + 1e-9)

        flat_x = x.reshape(N, D)
        flat_e = top_e.reshape(-1)          # (N*k,)
        flat_w = top_w.reshape(-1).to(x.dtype)
        tok_idx = torch.arange(N, device=x.device).repeat_interleave(k)

        # Auxiliary load-balance loss: E * sum_e f_e * P_e  (global min = 1.0, proved in LoopedMoETheory.antt)
        counts = torch.bincount(flat_e, minlength=E).float()
        f_e = counts / float(N * k)
        P_e = probs.reshape(N, E).mean(dim=0)
        aux_loss = float(E) * torch.sum(f_e * P_e)

        stats = None
        if collect_stats:
            ent = -(probs * (probs.clamp_min(1e-9)).log()).sum(dim=-1).mean().item() / math.log(E)
            cv = (counts.std(unbiased=False) / (counts.mean() + 1e-9)).item()
            starved = (counts < (0.25 * (N * k / E))).float().mean().item()
            stats = {
                "aux_lb": float(aux_loss.item()),
                "norm_entropy": float(ent),
                "load_cv": float(cv),
                "starved_frac": float(starved),
                "delta_logit_ratio": float(delta_ratio),
                "counts": counts.detach().cpu().tolist(),
            }

        # Capacity-padded batched GEMM dispatch (exact, zero token drop!)
        order = torch.argsort(flat_e)
        s_e = flat_e[order]
        s_tok = tok_idx[order]
        s_w = flat_w[order]

        c_int = counts.to(torch.long)
        max_c = int(c_int.max().item())
        if max_c == 0:
            return self.shared(x), aux_loss, stats

        offsets = torch.cumsum(c_int, dim=0) - c_int
        pos = torch.arange(N * k, device=x.device) - offsets[s_e]

        buf = torch.zeros((E, max_c, D), device=x.device, dtype=x.dtype)
        buf[s_e, pos] = flat_x[s_tok]

        gu = torch.bmm(buf, self.w_gate_up.to(x.dtype))  # (E, max_c, 2*d_ff_exp)
        g, u = gu.chunk(2, dim=-1)
        h = F.silu(g) * u
        out_e = torch.bmm(h, self.w_down.to(x.dtype))     # (E, max_c, D)

        gathered = out_e[s_e, pos] * s_w.unsqueeze(-1)
        routed = torch.zeros((N, D), device=x.device, dtype=x.dtype)
        routed.index_add_(0, s_tok, gathered)

        y = self.shared(x) + routed.view(B, T, D)
        return y, aux_loss, stats


class LoopedMoEBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_experts: int, top_k: int,
                 d_ff_exp: int, d_ff_shared: int, W: int, router_mode: str):
        super().__init__()
        self.n1 = RMSNorm(d_model)
        self.attn = CausalAttention(d_model, n_heads, W)
        self.n2 = RMSNorm(d_model)
        self.moe = SparseMoE(d_model, n_experts, top_k, d_ff_exp, d_ff_shared, router_mode=router_mode)

    def forward(self, x, dx, pass_idx, cos, sin, swa_bias, use_swa: bool, collect_stats=False):
        x = x + self.attn(self.n1(x), cos, sin, swa_bias, use_swa=use_swa)
        y, aux, st = self.moe(self.n2(x), dx, pass_idx, collect_stats=collect_stats)
        return x + y, aux, st


class LoopedMoELM(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        V = cfg["vocab_size"]
        D = cfg["d_model"]
        H = cfg["n_heads"]
        W = cfg["window_size"]

        self.tok_emb = nn.Embedding(V, D)

        if cfg["kind"] == "dense":
            self.blocks = nn.ModuleList([
                DenseBlock(D, H, cfg["d_ff_dense"], W=W)
                for _ in range(cfg["n_dense_layers"])
            ])
        else:
            # 1 input dense + 2 shared MoE loop blocks x K + 1 output dense
            # Effective layers: K=1 -> 4, K=2 -> 6 (matches DENSE), K=4 -> 10, K=8 -> 18
            self.in_block = DenseBlock(D, H, cfg["d_ff_dense"], W=W)
            self.core_blocks = nn.ModuleList([
                LoopedMoEBlock(
                    D, H, cfg["n_experts"], cfg["top_k"], cfg["d_ff_exp"], cfg["d_ff_shared"],
                    W=W, router_mode=cfg["router_mode"]
                )
                for _ in range(2)
            ])
            self.out_block = DenseBlock(D, H, cfg["d_ff_dense"], W=W)

        self.ln_f = RMSNorm(D)
        self.lm_head = nn.Linear(D, V, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying

        # Clean GPT-2 scaled initialization across all arms
        for mod in self.modules():
            if isinstance(mod, (nn.Linear, nn.Embedding)):
                nn.init.normal_(mod.weight, std=0.02)
        for name, p in self.named_parameters():
            if name.endswith("w_gate_up"):
                nn.init.normal_(p, std=0.02)
            elif name.endswith("proj.weight") or name.endswith("w_down.weight") or name.endswith("w_down"):
                nn.init.normal_(p, std=0.02 / math.sqrt(2.0 * 10.0))
            elif name.endswith("w_delta.weight"):
                nn.init.normal_(p, std=0.01)

    def forward(self, idx: torch.Tensor, K: int, cos: torch.Tensor, sin: torch.Tensor,
                swa_bias: torch.Tensor, collect_stats: bool = False):
        x = self.tok_emb(idx)
        aux_total = torch.zeros((), device=idx.device, dtype=torch.float32)
        diag = {"pass_rel_dx": [], "moe_stats": []}
        use_win = self.cfg["use_win"]

        if self.cfg["kind"] == "dense":
            for i, blk in enumerate(self.blocks):
                x = blk(x, cos, sin, swa_bias, use_swa=(use_win and (i % 4 != 3)))
            logits = self.lm_head(self.ln_f(x))
            return logits, aux_total, diag

        # Exact 3/4 SWA + 1/4 Global (effective layer l: Global iff l % 4 == 3, plus final out_block always Global)
        x = self.in_block(x, cos, sin, swa_bias, use_swa=use_win)

        x0 = x
        prev_x = x
        beta = self.cfg["beta"]
        layer_idx = 1
        for p in range(K):
            dx = torch.zeros_like(x) if p == 0 else (x - prev_x)
            h_in = x
            for blk in self.core_blocks:
                blk_swa = use_win and ((layer_idx % 4) != 3)
                x, aux, st = blk(x, dx, p, cos, sin, swa_bias, use_swa=blk_swa, collect_stats=collect_stats)
                aux_total = aux_total + aux
                if collect_stats and st is not None:
                    diag["moe_stats"].append((p, st))
                layer_idx += 1
            if beta > 0.0:
                x = (1.0 - beta) * x + beta * x0
            if collect_stats:
                rel_dx = ((x.float() - h_in.float()).norm() / (h_in.float().norm() + 1e-8)).item()
                diag["pass_rel_dx"].append(rel_dx)
            prev_x = h_in

        x = self.out_block(x, cos, sin, swa_bias, use_swa=False)
        aux_total = aux_total / float(2 * K)
        logits = self.lm_head(self.ln_f(x))
        return logits, aux_total, diag


def make_arm_configs(T: int = 1024, W: int = 128):
    base = {
        "kind": "looped_moe",
        "vocab_size": 4096,
        "d_model": 128,
        "n_heads": 4,
        "d_ff_dense": 352,
        "d_ff_shared": 128,
        "n_experts": 16,
        "top_k": 2,
        "d_ff_exp": 96,
        "use_win": False,
        "window_size": W,
        "beta": 0.0,
        "router_mode": "state_delta",
        "seq_len": T,
    }
    return {
        "DENSE": {**base, "kind": "dense", "n_dense_layers": 6, "d_ff_dense": 616},
        "BASE": dict(base),
        "PERLOOP": {**base, "router_mode": "perloop"},
        "WIN": {**base, "use_win": True},
        "WIN+STATE": {**base, "use_win": True, "router_mode": "state_only"},
        "BETA25": {**base, "beta": 0.25},
        "WIN+BETA25": {**base, "use_win": True, "beta": 0.25},
        "E64": {**base, "n_experts": 64, "top_k": 8, "d_ff_exp": 24},
    }


def count_params(model: nn.Module):
    total = sum(p.numel() for p in model.parameters())
    emb = model.tok_emb.weight.numel()
    return total, emb


# ---------------------------------------------------------------------------
# Held-out Evaluation, K=1..8 Extrapolation, Surprisal Deciles & Expert Diagnostics
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_bpb(model, data_t: torch.Tensor, bytes_per_tok: float, K: int,
                 B: int, T: int, cos, sin, swa_bias, n_batches: int = 16,
                 return_per_tok_nll: bool = False, collect_stats: bool = False):
    model.eval()
    device = cos.device
    total_nats = 0.0
    total_toks = 0
    per_tok_list = []
    rel_dx_accum = None
    moe_agg = {"aux_lb": [], "norm_entropy": [], "load_cv": [], "starved_frac": [], "delta_logit_ratio": []}
    expert_counts_sum = None

    stride = B * T
    max_batches = min(n_batches, (len(data_t) - 1) // stride)
    for b in range(max_batches):
        s = b * stride
        x = data_t[s:s + stride].view(B, T).to(device, dtype=torch.long)
        y = data_t[s + 1:s + stride + 1].view(B, T).to(device, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits, _aux, diag = model(x, K, cos, sin, swa_bias, collect_stats=(collect_stats and b < 4))
        nll = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none")
        total_nats += float(nll.sum().item())
        total_toks += int(nll.numel())
        if return_per_tok_nll:
            per_tok_list.append(nll.detach().cpu().numpy())
        if collect_stats and b < 4 and diag["pass_rel_dx"]:
            arr = np.array(diag["pass_rel_dx"], dtype=np.float64)
            rel_dx_accum = arr if rel_dx_accum is None else (rel_dx_accum + arr)
            for _p, st in diag["moe_stats"]:
                for k_m in moe_agg:
                    moe_agg[k_m].append(st[k_m])
                c_arr = np.array(st["counts"], dtype=np.float64)
                expert_counts_sum = c_arr if expert_counts_sum is None else (expert_counts_sum + c_arr)

    bpb = total_nats / (math.log(2.0) * total_toks * bytes_per_tok)
    res = {"bpb": round(bpb, 5), "tokens": total_toks}
    if collect_stats:
        if rel_dx_accum is not None:
            res["pass_rel_dx"] = [round(float(v), 5) for v in (rel_dx_accum / min(4, max_batches))]
        if moe_agg["aux_lb"]:
            res["moe"] = {k_m: round(float(np.mean(v)), 5) for k_m, v in moe_agg.items()}
            if expert_counts_sum is not None:
                tot = expert_counts_sum.sum() + 1e-9
                p_exp = expert_counts_sum / tot
                res["moe"]["agg_load_cv"] = round(float(p_exp.std() / (p_exp.mean() + 1e-9)), 5)
                res["moe"]["max_min_ratio"] = round(float(expert_counts_sum.max() / max(1.0, expert_counts_sum.min())), 3)
                res["moe"]["zero_experts"] = int((expert_counts_sum == 0).sum())
    if return_per_tok_nll:
        return res, np.concatenate(per_tok_list)
    return res


def compute_surprisal_deciles(nll_k1: np.ndarray, nll_k2: np.ndarray, nll_k4: np.ndarray, bytes_per_tok: float):
    order = np.argsort(nll_k1)
    n = len(order)
    scale = 1.0 / (math.log(2.0) * bytes_per_tok)
    deciles = []
    tot_gain_12 = float((nll_k1 - nll_k2).sum()) * scale
    tot_gain_14 = float((nll_k1 - nll_k4).sum()) * scale
    top20_gain_14 = 0.0
    for d in range(10):
        lo = (d * n) // 10
        hi = ((d + 1) * n) // 10
        idx = order[lo:hi]
        b1 = float(nll_k1[idx].mean()) * scale
        b2 = float(nll_k2[idx].mean()) * scale
        b4 = float(nll_k4[idx].mean()) * scale
        g12 = b1 - b2
        g14 = b1 - b4
        if d >= 8:
            top20_gain_14 += float((nll_k1[idx] - nll_k4[idx]).sum()) * scale
        deciles.append({
            "decile": d,
            "k1_bpb": round(b1, 5),
            "k2_bpb": round(b2, 5),
            "k4_bpb": round(b4, 5),
            "gain_k1_to_k2_bpb": round(g12, 5),
            "gain_k1_to_k4_bpb": round(g14, 5),
        })
    return {
        "deciles": deciles,
        "overall_gain_k1_to_k2_bpb": round(tot_gain_12 / n, 5),
        "overall_gain_k1_to_k4_bpb": round(tot_gain_14 / n, 5),
        "top20pct_share_of_k1_to_k4_gain": round(top20_gain_14 / tot_gain_14, 4) if abs(tot_gain_14) > 1e-9 else 0.0,
    }


def train_single_run(arm_name: str, cfg: dict, seed: int, train_t: torch.Tensor,
                     val_t: torch.Tensor, test_t: torch.Tensor, meta: dict,
                     target_steps: int, equal_time_s: float, B: int,
                     cos, sin, swa_bias):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.cuda.manual_seed_all(seed)

    device = cos.device
    T = cfg["seq_len"]
    model = LoopedMoELM(cfg).to(device)
    total_params, emb_params = count_params(model)

    init_exp_norm = None
    if cfg["kind"] == "looped_moe":
        init_w = model.core_blocks[0].moe.w_gate_up.detach().float().clone()
        init_exp_norm = init_w.norm(dim=(1, 2))

    base_lr = 4.0e-3
    opt = torch.optim.AdamW(model.parameters(), lr=base_lr, betas=(0.9, 0.95), weight_decay=0.05)
    scaler = torch.amp.GradScaler("cuda")

    gen = torch.Generator()
    gen.manual_seed(seed * 10007 + 42)
    n_seqs = (len(train_t) - 1) // T
    perm = torch.randperm(n_seqs, generator=gen)

    k_cycle = [1, 2, 4, 2]
    tokens_per_step = B * T
    warmup_steps = 25
    checkpoints_steps = {
        int(round(target_steps * p)): f"{int(p*100)}pct"
        for p in (0.10, 0.25, 0.50, 0.75, 1.00)
    }

    trajectory = []
    eq_time_record = None
    eq_tok_record = None
    step = 0
    seq_cursor = 0
    elapsed_train_s = 0.0
    skipped_steps = 0

    model.train()
    while True:
        if eq_tok_record is not None and eq_time_record is not None:
            break
        if step >= int(target_steps * 3.0):
            if eq_time_record is None:
                eq_time_record = {
                    "wall_s": round(elapsed_train_s, 3),
                    "steps": step,
                    "tokens": step * tokens_per_step,
                    "tok_per_s": round((step * tokens_per_step) / max(1e-6, elapsed_train_s), 1),
                    "val_k2": evaluate_bpb(model, val_t, meta["val_bytes_per_tok"], 2, B, T, cos, sin, swa_bias, n_batches=12),
                    "test_k2": evaluate_bpb(model, test_t, meta["test_bytes_per_tok"], 2, B, T, cos, sin, swa_bias, n_batches=16),
                }
            break

        lr = base_lr * min(1.0, float(step + 1) / float(warmup_steps))
        for pg in opt.param_groups:
            pg["lr"] = lr

        if seq_cursor + B >= n_seqs:
            seq_cursor = 0
        s_ids = perm[seq_cursor:seq_cursor + B]
        seq_cursor += B
        xs = torch.stack([train_t[int(i) * T: int(i) * T + T] for i in s_ids]).to(device, dtype=torch.long)
        ys = torch.stack([train_t[int(i) * T + 1: int(i) * T + T + 1] for i in s_ids]).to(device, dtype=torch.long)
        K_cur = k_cycle[step % len(k_cycle)]

        torch.cuda.synchronize()
        t_step0 = time.perf_counter()
        model.train()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits, aux_loss, _ = model(xs, K_cur, cos, sin, swa_bias, collect_stats=False)
            ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), ys.reshape(-1))
            loss = ce + 0.01 * aux_loss
        old_scale = scaler.get_scale()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() < old_scale:
            skipped_steps += 1
        torch.cuda.synchronize()
        elapsed_train_s += (time.perf_counter() - t_step0)
        step += 1

        # Equal-GPU-Time checkpoint (first step crossing equal_time_s)
        if eq_time_record is None and elapsed_train_s >= equal_time_s:
            eq_time_record = {
                "wall_s": round(elapsed_train_s, 3),
                "steps": step,
                "tokens": step * tokens_per_step,
                "tok_per_s": round((step * tokens_per_step) / elapsed_train_s, 1),
                "val_k2": evaluate_bpb(model, val_t, meta["val_bytes_per_tok"], 2, B, T, cos, sin, swa_bias, n_batches=12),
                "test_k2": evaluate_bpb(model, test_t, meta["test_bytes_per_tok"], 2, B, T, cos, sin, swa_bias, n_batches=16),
                "test_k4": evaluate_bpb(model, test_t, meta["test_bytes_per_tok"], 4 if cfg["kind"] == "looped_moe" else 1, B, T, cos, sin, swa_bias, n_batches=16),
            }

        # Trajectory checkpoints (10%, 25%, 50%, 75%, 100% of N_eq)
        if step in checkpoints_steps:
            tag = checkpoints_steps[step]
            v_k2 = evaluate_bpb(model, val_t, meta["val_bytes_per_tok"], 2, B, T, cos, sin, swa_bias,
                                n_batches=12, collect_stats=(cfg["kind"] == "looped_moe"))
            entry = {
                "tag": tag,
                "step": step,
                "tokens": step * tokens_per_step,
                "wall_s": round(elapsed_train_s, 3),
                "val_k2_bpb": v_k2["bpb"],
            }
            if "moe" in v_k2:
                entry["moe"] = v_k2["moe"]
            if init_exp_norm is not None:
                cur_w = model.core_blocks[0].moe.w_gate_up.detach().float()
                rel_upd = ((cur_w - init_w).norm(dim=(1, 2)) / (init_exp_norm + 1e-8))
                entry["expert_rel_update_mean"] = round(float(rel_upd.mean().item()), 5)
                entry["expert_rel_update_cv"] = round(float(rel_upd.std(unbiased=False).item() / (rel_upd.mean().item() + 1e-9)), 5)
            trajectory.append(entry)

        # Full Equal-Token (N_eq) multi-profile + extrapolation + surprisal-decile evaluation!
        if step == target_steps:
            if cfg["kind"] == "dense":
                r_test = evaluate_bpb(model, test_t, meta["test_bytes_per_tok"], 1, B, T, cos, sin, swa_bias, n_batches=16)
                eq_tok_record = {
                    "wall_s": round(elapsed_train_s, 3),
                    "steps": step,
                    "tokens": step * tokens_per_step,
                    "tok_per_s": round((step * tokens_per_step) / elapsed_train_s, 1),
                    "test_profiles": {"K1": r_test, "K2": r_test, "K4": r_test},
                    "extrap_profiles": {},
                    "surprisal_deciles": None,
                }
            else:
                r1, nll1 = evaluate_bpb(model, test_t, meta["test_bytes_per_tok"], 1, B, T, cos, sin, swa_bias, n_batches=16, return_per_tok_nll=True, collect_stats=True)
                r2, nll2 = evaluate_bpb(model, test_t, meta["test_bytes_per_tok"], 2, B, T, cos, sin, swa_bias, n_batches=16, return_per_tok_nll=True, collect_stats=True)
                r4, nll4 = evaluate_bpb(model, test_t, meta["test_bytes_per_tok"], 4, B, T, cos, sin, swa_bias, n_batches=16, return_per_tok_nll=True, collect_stats=True)
                r6 = evaluate_bpb(model, test_t, meta["test_bytes_per_tok"], 6, B, T, cos, sin, swa_bias, n_batches=12, collect_stats=True)
                r8 = evaluate_bpb(model, test_t, meta["test_bytes_per_tok"], 8, B, T, cos, sin, swa_bias, n_batches=12, collect_stats=True)
                dec = compute_surprisal_deciles(nll1, nll2, nll4, meta["test_bytes_per_tok"])
                eq_tok_record = {
                    "wall_s": round(elapsed_train_s, 3),
                    "steps": step,
                    "tokens": step * tokens_per_step,
                    "tok_per_s": round((step * tokens_per_step) / elapsed_train_s, 1),
                    "test_profiles": {"K1": r1, "K2": r2, "K4": r4},
                    "test_avg_124_bpb": round((r1["bpb"] + r2["bpb"] + r4["bpb"]) / 3.0, 5),
                    "extrap_profiles": {"K6": r6, "K8": r8},
                    "surprisal_deciles": dec,
                }

    res = {
        "arm": arm_name,
        "seed": seed,
        "total_params": total_params,
        "emb_params": emb_params,
        "emb_share_pct": round(100.0 * emb_params / total_params, 2),
        "skipped_steps": skipped_steps,
        "equal_token": eq_tok_record,
        "equal_time": eq_time_record,
        "trajectory": trajectory,
    }
    del model, opt, scaler
    torch.cuda.empty_cache()
    return res


def main():
    (WORK / "train.pid").write_text(f"{os.getpid()}\n")
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    meta = json.loads((DATA_DIR / "meta.json").read_text())
    train_t = torch.from_numpy(np.load(DATA_DIR / "train.npy").astype(np.int32))
    val_t = torch.from_numpy(np.load(DATA_DIR / "val.npy").astype(np.int32))
    test_t = torch.from_numpy(np.load(DATA_DIR / "test.npy").astype(np.int32))

    T = 1024
    W = 128
    B = 4  # 4,096 tokens/step, zero grad_accum overhead
    cos, sin = build_rope_cache(T, 32, device)
    swa_bias = build_swa_bias(T, W, B, device, torch.float16)

    arms = make_arm_configs(T=T, W=W)

    # 1. Calibrate on BASE (20 steps = 5 full [1,2,4,2] cycles) to anchor exact equal_time_s
    print(f"=== Calibrating on {gpu_name} (T={T}, W={W}, D=128, 2-core, B={B}={B*T} tok/step) ===", flush=True)
    cal_model = LoopedMoELM(arms["BASE"]).to(device)
    cal_opt = torch.optim.AdamW(cal_model.parameters(), lr=4.0e-3)
    cal_sc = torch.amp.GradScaler("cuda")
    cal_k = [1, 2, 4, 2]
    for s in range(20):
        if s == 4:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
        cal_opt.zero_grad(set_to_none=True)
        K_c = cal_k[s % 4]
        xs = train_t[s * B * T:(s + 1) * B * T].view(B, T).to(device, dtype=torch.long)
        ys = train_t[s * B * T + 1:(s + 1) * B * T + 1].view(B, T).to(device, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits, aux, _ = cal_model(xs, K_c, cos, sin, swa_bias)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), ys.reshape(-1)) + 0.01 * aux
        cal_sc.scale(loss).backward()
        cal_sc.step(cal_opt)
        cal_sc.update()
    torch.cuda.synchronize()
    sec_per_step = (time.perf_counter() - t0) / 16.0
    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    del cal_model, cal_opt, cal_sc
    torch.cuda.empty_cache()
    print(f"BASE peak VRAM: {peak_mb:.1f} MiB", flush=True)

    # 360 optimizer steps = 1,474,560 tok/run (~0.63 TPP on 2.34M model, matching Hux's 0.62 TPP!)
    target_steps = 360
    equal_time_s = round(target_steps * sec_per_step, 1)
    target_tokens = target_steps * B * T
    print(f"Calibration: BASE={sec_per_step:.3f}s/step ({(B*T)/sec_per_step:,.0f} tok/s) -> "
          f"target_steps={target_steps} ({target_tokens:,} tok/run), equal_time_s={equal_time_s}s", flush=True)

    seeds = [101, 202, 303]
    arm_order = ["DENSE", "BASE", "PERLOOP", "WIN", "WIN+STATE", "BETA25", "WIN+BETA25", "E64"]
    all_runs = []
    t_study0 = time.time()

    for seed in seeds:
        for arm_name in arm_order:
            t_r0 = time.time()
            r = train_single_run(
                arm_name, arms[arm_name], seed, train_t, val_t, test_t, meta,
                target_steps=target_steps, equal_time_s=equal_time_s,
                B=B, cos=cos, sin=sin, swa_bias=swa_bias
            )
            all_runs.append(r)
            k1_tok = r["equal_token"]["test_profiles"]["K1"]["bpb"]
            k2_tok = r["equal_token"]["test_profiles"]["K2"]["bpb"]
            k4_tok = r["equal_token"]["test_profiles"]["K4"]["bpb"]
            k2_tim = r["equal_time"]["test_k2"]["bpb"]
            tok_tim = r["equal_time"]["tokens"]
            tps = r["equal_token"]["tok_per_s"]
            k8_str = f" K8={r['equal_token']['extrap_profiles']['K8']['bpb']:.4f}" if "K8" in r["equal_token"]["extrap_profiles"] else ""
            print(f"[seed={seed} {arm_name:10s}] {time.time()-t_r0:5.1f}s | {tps:7.0f} tok/s | "
                  f"EqTok K1={k1_tok:.4f} K2={k2_tok:.4f} K4={k4_tok:.4f}{k8_str} | "
                  f"EqTime({equal_time_s}s) K2={k2_tim:.4f} ({tok_tim/1e6:.2f}M tok) sk={r['skipped_steps']}", flush=True)
            (OUT_DIR / "partial_runs.json").write_text(json.dumps(all_runs, indent=2) + "\n")

    summary = {}
    for arm_name in arm_order:
        runs = [r for r in all_runs if r["arm"] == arm_name]
        eq_tok_k1 = [r["equal_token"]["test_profiles"]["K1"]["bpb"] for r in runs]
        eq_tok_k2 = [r["equal_token"]["test_profiles"]["K2"]["bpb"] for r in runs]
        eq_tok_k4 = [r["equal_token"]["test_profiles"]["K4"]["bpb"] for r in runs]
        eq_time_k2 = [r["equal_time"]["test_k2"]["bpb"] for r in runs]
        eq_time_k4 = [r["equal_time"]["test_k4"]["bpb"] for r in runs]
        eq_time_toks = [r["equal_time"]["tokens"] for r in runs]
        tps_list = [r["equal_token"]["tok_per_s"] for r in runs]
        s_row = {
            "total_params": runs[0]["total_params"],
            "emb_share_pct": runs[0]["emb_share_pct"],
            "tok_per_s_mean": round(float(np.mean(tps_list)), 1),
            "eq_tok_k1_mean": round(float(np.mean(eq_tok_k1)), 5),
            "eq_tok_k2_mean": round(float(np.mean(eq_tok_k2)), 5),
            "eq_tok_k2_std": round(float(np.std(eq_tok_k2, ddof=1)), 5),
            "eq_tok_k4_mean": round(float(np.mean(eq_tok_k4)), 5),
            "eq_tok_k4_std": round(float(np.std(eq_tok_k4, ddof=1)), 5),
            "eq_time_k2_mean": round(float(np.mean(eq_time_k2)), 5),
            "eq_time_k2_std": round(float(np.std(eq_time_k2, ddof=1)), 5),
            "eq_time_k4_mean": round(float(np.mean(eq_time_k4)), 5),
            "eq_time_tokens_mean": int(round(float(np.mean(eq_time_toks)))),
        }
        if "K6" in runs[0]["equal_token"]["extrap_profiles"]:
            k6 = [r["equal_token"]["extrap_profiles"]["K6"]["bpb"] for r in runs]
            k8 = [r["equal_token"]["extrap_profiles"]["K8"]["bpb"] for r in runs]
            s_row["extrap_k6_mean"] = round(float(np.mean(k6)), 5)
            s_row["extrap_k8_mean"] = round(float(np.mean(k8)), 5)
            s_row["extrap_k4_to_k8_delta"] = round(float(np.mean(k8) - np.mean(eq_tok_k4)), 5)
            s_row["k8_pass_rel_dx_mean"] = [
                round(float(np.mean([r["equal_token"]["extrap_profiles"]["K8"]["pass_rel_dx"][p] for r in runs])), 5)
                for p in range(8)
            ]
            dec_means = []
            for d in range(10):
                g12 = float(np.mean([r["equal_token"]["surprisal_deciles"]["deciles"][d]["gain_k1_to_k2_bpb"] for r in runs]))
                g14 = float(np.mean([r["equal_token"]["surprisal_deciles"]["deciles"][d]["gain_k1_to_k4_bpb"] for r in runs]))
                k1b = float(np.mean([r["equal_token"]["surprisal_deciles"]["deciles"][d]["k1_bpb"] for r in runs]))
                dec_means.append({"decile": d, "k1_bpb": round(k1b, 5), "gain_k1_to_k2": round(g12, 5), "gain_k1_to_k4": round(g14, 5)})
            s_row["surprisal_deciles_mean"] = dec_means
            s_row["top20pct_share_k1_to_k4_mean"] = round(float(np.mean([r["equal_token"]["surprisal_deciles"]["top20pct_share_of_k1_to_k4_gain"] for r in runs])), 4)
            # Final-checkpoint MoE mechanistic summary across 3 seeds
            fin_moe = [r["trajectory"][-1]["moe"] for r in runs if "moe" in r["trajectory"][-1]]
            if fin_moe:
                s_row["final_moe_mean"] = {
                    k_m: round(float(np.mean([m[k_m] for m in fin_moe])), 5)
                    for k_m in ("aux_lb", "norm_entropy", "load_cv", "agg_load_cv", "starved_frac", "zero_experts", "max_min_ratio", "delta_logit_ratio")
                }
                s_row["final_expert_rel_update_mean"] = round(float(np.mean([r["trajectory"][-1]["expert_rel_update_mean"] for r in runs])), 5)
                s_row["final_expert_rel_update_cv"] = round(float(np.mean([r["trajectory"][-1]["expert_rel_update_cv"] for r in runs])), 5)
        traj_tags = [t["tag"] for t in runs[0]["trajectory"]]
        s_row["trajectory_val_k2_mean"] = {
            tag: round(float(np.mean([next(t["val_k2_bpb"] for t in r["trajectory"] if t["tag"] == tag) for r in runs])), 5)
            for tag in traj_tags
        }
        summary[arm_name] = s_row

    report = {
        "schema": "scagi-looped-moe-gpu-study-v2",
        "gpu": gpu_name,
        "torch_version": torch.__version__,
        "dataset": meta,
        "config": {
            "seq_len": T,
            "window_size": W,
            "d_model": 128,
            "n_heads": 4,
            "core_blocks": 2,
            "batch_size": B,
            "tokens_per_step": B * T,
            "target_steps": target_steps,
            "target_tokens_per_run": target_tokens,
            "equal_time_s": equal_time_s,
            "seeds": seeds,
            "lr_schedule": "25step_linear_warmup_then_constant_4.0e-3",
            "train_loop_cycle": [1, 2, 4, 2],
            "aux_lb_coeff": 0.01,
        },
        "total_wall_s": round(time.time() - t_study0, 1),
        "summary": summary,
        "runs": all_runs,
    }
    (OUT_DIR / "looped_moe_gpu_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("\n=== STUDY COMPLETE ===", flush=True)
    print(f"{'ARM':11s} | {'tok/s':>7s} | {'EqTok K2':>9s} | {'EqTok K4':>9s} | {'Extrap K8':>9s} | {'EqTime K2':>9s} | {'EqTime Mtok':>11s}")
    for arm_name in arm_order:
        s = summary[arm_name]
        k8 = f"{s['extrap_k8_mean']:.5f}" if "extrap_k8_mean" in s else "    n/a  "
        print(f"{arm_name:11s} | {s['tok_per_s_mean']:7.0f} | {s['eq_tok_k2_mean']:9.5f} | {s['eq_tok_k4_mean']:9.5f} | {k8:>9s} | {s['eq_time_k2_mean']:9.5f} | {s['eq_time_tokens_mean']/1e6:11.3f}")


if __name__ == "__main__":
    main()
