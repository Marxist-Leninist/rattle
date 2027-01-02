#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Matched Multi-Seed GPU Ablation: Sakana DiffusionBlocks (arXiv:2506.14202)
Slow-Network Idle Training on a Dory 2.0 ELR Recurrent Shared-Core Transformer.

Compares 4 arms on identical warm-started weights, identical hub Stream-A batch
order, and equal simulated slow-WAN wall-clock rounds (30 rounds x 8 hub steps
= 240 hub steps per arm; 2 independent seeds):
  A0_idle_wait_baseline    : Current Node 4 behavior (2 hub bridges/round, idle during ~48s WAN wait)
  A1_dot_bridge_replay_R1  : Dot's bounded fresh-noise replay of cached hub bridges (R=1 draw/bridge)
  A2_sakana_local_dblock   : True Sakana local-data DiffusionBlocks denoising (disjoint Stream B +
                             frozen Prelude/target snapshot synced every 10 rounds; 0 hub bridges)
  A3_rattle_hybrid_local   : Fresh hub bridges FIRST (never starved) + bounded local-data DiffusionBlocks
                             on Stream B during WAN idle wait, governed by proved `rattle_dblock_idle_v1`
                             with trust-region norm clamp & cosine drift gate!

Evaluated strictly on official held-out `wikitext2.dev.bin` & `wikitext2.test.bin`
(K1 BPB, K4 BPB, Depth Gain K4-K1, true next-round gradient cosine alignment,
unique vs replay token accounting, trust-region acceptance, and peak VRAM).
"""
from __future__ import annotations

import copy
import ctypes
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SO_PATH = Path(sys.argv[1])
DATA_DIR = Path(sys.argv[2])
OUT_JSON = Path(sys.argv[3])


def load_rattle_gov(so_path: Path):
    lib = ctypes.CDLL(str(so_path))
    u64 = ctypes.c_uint64
    lib.rattle_dblock_idle_decide.argtypes = [u64] * 16
    lib.rattle_dblock_idle_decide.restype = u64
    lib.rattle_dblock_credit_unique.argtypes = [u64, u64, u64]
    lib.rattle_dblock_credit_unique.restype = u64
    lib.rattle_dblock_credit_total.argtypes = [u64, u64, u64]
    lib.rattle_dblock_credit_total.restype = u64
    lib.rattle_dblock_edm_cskip_q16.argtypes = [u64, u64]
    lib.rattle_dblock_edm_cskip_q16.restype = u64
    lib.rattle_dblock_edm_loss_weight_q16.argtypes = [u64, u64, u64]
    lib.rattle_dblock_edm_loss_weight_q16.restype = u64
    lib.rattle_dblock_trust_region_q16.argtypes = [u64, u64, u64, u64, u64]
    lib.rattle_dblock_trust_region_q16.restype = u64
    lib.rattle_dblock_mem_budget_ok.argtypes = [u64, u64, u64, u64, u64]
    lib.rattle_dblock_mem_budget_ok.restype = u64
    return lib


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w


class CausalBlock(nn.Module):
    def __init__(self, d: int, n_head: int, ff: int):
        super().__init__()
        self.n_head = n_head
        self.hd = d // n_head
        self.n1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.n2 = RMSNorm(d)
        self.fc1 = nn.Linear(d, ff, bias=False)
        self.fc2 = nn.Linear(ff, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).chunk(3, dim=-1)
        q = q.view(B, T, self.n_head, self.hd).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.hd).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.hd).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).contiguous().view(B, T, D))
        h = F.relu(self.fc1(self.n2(x)))
        x = x + self.fc2(h * h)  # ReLU^2 matching AGILLM-3 700M
        return x


class DoryELRCore(nn.Module):
    """Shared recurrent core with Dory 2.0 ELR anchor injection."""
    def __init__(self, d: int, n_head: int, ff: int, n_layers: int = 2):
        super().__init__()
        self.layers = nn.ModuleList([CausalBlock(d, n_head, ff) for _ in range(n_layers)])
        self.elr_gate = nn.Parameter(torch.full((d,), -1.5))  # sigmoid ~ 0.18 anchor blend

    def step_once(self, h: torch.Tensor, h_pre: torch.Tensor) -> torch.Tensor:
        g = torch.sigmoid(self.elr_gate)
        x = (1.0 - g) * h + g * h_pre
        for blk in self.layers:
            x = blk(x)
        return x

    def forward_k(self, h_pre: torch.Tensor, k_loops: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
        h = h_pre
        h_step1 = None
        for idx in range(k_loops):
            h = self.step_once(h, h_pre)
            if idx == 0:
                h_step1 = h
        return h, h_step1


class DoryELRModel(nn.Module):
    """Topology-matched proxy of AGILLM-3 700M: Prelude -> Shared Core (K=4) -> Coda."""
    def __init__(self, vocab: int = 256, d: int = 256, n_head: int = 4, ff: int = 768):
        super().__init__()
        self.d = d
        self.embed = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(256, d)
        self.prelude = nn.ModuleList([CausalBlock(d, n_head, ff) for _ in range(2)])
        self.core = DoryELRCore(d, n_head, ff, n_layers=2)
        self.coda = nn.ModuleList([CausalBlock(d, n_head, ff) for _ in range(2)])
        self.ln_f = RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def run_prelude(self, x_ids: torch.Tensor) -> torch.Tensor:
        B, T = x_ids.shape
        pos = torch.arange(T, device=x_ids.device)
        h = self.embed(x_ids) + self.pos(pos)
        for blk in self.prelude:
            h = blk(h)
        return h

    def run_coda(self, h: torch.Tensor) -> torch.Tensor:
        for blk in self.coda:
            h = blk(h)
        return self.head(self.ln_f(h))

    def forward(self, x_ids: torch.Tensor, k_loops: int = 4) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h_pre = self.run_prelude(x_ids)
        h_star, h_step1 = self.core.forward_k(h_pre, k_loops=k_loops)
        logits = self.run_coda(h_star)
        return logits, h_pre, h_step1, h_star


def load_byte_tensor(path: Path) -> torch.Tensor:
    arr = np.fromfile(str(path), dtype=np.uint8)
    return torch.from_numpy(arr.astype(np.int64))


def sample_batch(stream: torch.Tensor, rng: np.random.Generator, B: int, T: int, device: torch.device):
    max_i = len(stream) - T - 1
    starts = rng.integers(0, max_i, size=B)
    x = torch.stack([stream[s:s + T] for s in starts]).to(device)
    y = torch.stack([stream[s + 1:s + T + 1] for s in starts]).to(device)
    return x, y


@torch.no_grad()
def eval_split(model: DoryELRModel, data: torch.Tensor, device: torch.device, T: int = 128, B: int = 16) -> dict:
    model.eval()
    n_seq = (len(data) - 1) // T
    xs = torch.stack([data[i * T:(i + 1) * T] for i in range(n_seq)])
    ys = torch.stack([data[i * T + 1:(i + 1) * T + 1] for i in range(n_seq)])
    out = {}
    for k in (1, 4):
        tot_loss, tot_tok = 0.0, 0
        for i in range(0, n_seq, B):
            xb = xs[i:i + B].to(device)
            yb = ys[i:i + B].to(device)
            logits, _, _, _ = model(xb, k_loops=k)
            loss = F.cross_entropy(logits.reshape(-1, 256), yb.reshape(-1), reduction="sum")
            tot_loss += float(loss.item())
            tot_tok += int(yb.numel())
        nll = tot_loss / max(1, tot_tok)
        out[f"k{k}_nll"] = round(nll, 5)
        out[f"k{k}_bpb"] = round(nll / math.log(2.0), 5)
    out["depth_gain_bpb"] = round(out["k4_bpb"] - out["k1_bpb"], 5)
    model.train()
    return out


def core_vec(core: nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().float().reshape(-1) for p in core.parameters()])


def set_core_from_state(dst: nn.Module, src: nn.Module):
    with torch.no_grad():
        for dp, sp in zip(dst.parameters(), src.parameters()):
            dp.copy_(sp)


def dblock_step(
    worker_core: DoryELRCore,
    worker_opt: torch.optim.Optimizer,
    h_pre: torch.Tensor,
    h_star: torch.Tensor,
    gov,
    rng_torch: torch.Generator,
    use_edm_precond: bool = True,
) -> float:
    """Single-pass Sakana DiffusionBlocks denoising step (arXiv:2506.14202 Sec.3.2/5.5)
    with Rattle-proved EDM c_skip / bounded loss weight."""
    worker_opt.zero_grad(set_to_none=True)
    # Sample diffusion t in [0.60, 0.95] and sigma in [0.04, 0.35] (matching 700M worker band + EDM)
    t_val = 0.60 + 0.35 * float(torch.rand(1, device=h_star.device, generator=rng_torch).item())
    sigma = 0.04 + 0.31 * float(torch.rand(1, device=h_star.device, generator=rng_torch).item())
    sigma_q16 = max(1310, min(524288, int(round(sigma * 65536.0))))
    sd_q16 = 65536  # sigma_data = 1.0
    c_skip = gov.rattle_dblock_edm_cskip_q16(sigma_q16, sd_q16) / 65536.0
    loss_w = gov.rattle_dblock_edm_loss_weight_q16(sigma_q16, sd_q16, 262144) / 65536.0

    # Match activation RMS scale for clean EDM perturbation
    rms = h_star.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-4)
    eps = torch.randn(h_star.shape, generator=rng_torch, device=h_star.device, dtype=h_star.dtype) * rms
    h_noisy = (1.0 - t_val) * h_pre + t_val * h_star + sigma * eps

    # Single-pass shared-core denoising (zero BPTT across K loops!)
    pred_raw = worker_core.step_once(h_noisy, h_pre)
    if use_edm_precond:
        pred = c_skip * h_noisy + (1.0 - c_skip) * pred_raw
    else:
        pred = pred_raw
    # Normalized MSE weighted by bounded Rattle EDM weight (scaled down by 1/4 for stability)
    diff = (pred - h_star) / rms
    loss = (loss_w / 4.0) * diff.pow(2).mean()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(worker_core.parameters(), 1.0)
    worker_opt.step()
    return float(loss.item())


def run_seed(seed: int, gov, device: torch.device, stream_a: torch.Tensor, stream_b: torch.Tensor, dev_data: torch.Tensor, test_data: torch.Tensor) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    B, T = 8, 128
    tok_per_step = B * T  # 1,024 tokens/step
    warmup_steps = 300
    n_rounds = 30
    hub_steps_per_round = 8
    merge_alpha = 0.15

    # 1. Warm-start identical shared model (matching step 30,000+ continued pretrain regime)
    base_model = DoryELRModel().to(device)
    base_opt = torch.optim.AdamW(base_model.parameters(), lr=8e-4, weight_decay=0.01)
    rng_warm = np.random.default_rng(seed * 1000 + 1)
    for _ in range(warmup_steps):
        xb, yb = sample_batch(stream_a, rng_warm, B, T, device)
        base_opt.zero_grad(set_to_none=True)
        logits, _, _, _ = base_model(xb, k_loops=4)
        loss = F.cross_entropy(logits.reshape(-1, 256), yb.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
        base_opt.step()

    warm_dev = eval_split(base_model, dev_data, device)
    warm_test = eval_split(base_model, test_data, device)
    warm_state = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
    warm_opt_state = copy.deepcopy(base_opt.state_dict())

    # Pre-generate IDENTICAL Hub Stream-A batches & Worker Stream-B batches across all 4 arms
    rng_hub = np.random.default_rng(seed * 1000 + 2)
    hub_batches = [
        [sample_batch(stream_a, rng_hub, B, T, torch.device("cpu")) for _ in range(hub_steps_per_round)]
        for _ in range(n_rounds)
    ]
    rng_loc = np.random.default_rng(seed * 1000 + 3)
    local_batches = [
        [sample_batch(stream_b, rng_loc, B, T, torch.device("cpu")) for _ in range(4)]
        for _ in range(n_rounds)
    ]

    arm_names = [
        "A0_idle_wait_baseline",
        "A1_dot_bridge_replay_R1",
        "A2_sakana_local_dblock",
        "A3_rattle_hybrid_local",
    ]
    arm_results = {}

    for arm in arm_names:
        model = DoryELRModel().to(device)
        model.load_state_dict({k: v.to(device) for k, v in warm_state.items()})
        hub_opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
        hub_opt.load_state_dict(copy.deepcopy(warm_opt_state))
        for g in hub_opt.param_groups:
            g["lr"] = 5e-4

        worker_core = DoryELRCore(256, 4, 768, n_layers=2).to(device)
        # Periodic frozen Prelude+Core-target snapshot for true local-data Sakana DiffusionBlocks!
        frozen_snap = DoryELRModel().to(device)
        frozen_snap.load_state_dict({k: v.to(device) for k, v in warm_state.items()})
        frozen_snap.eval()
        prelude_age = 0
        max_prelude_age = 80  # synced only once every 10 rounds (80 hub steps)

        rng_t = torch.Generator(device=device)
        rng_t.manual_seed(seed * 100 + arm_names.index(arm) + 7)

        hub_fresh_tok = 0
        local_dblock_tok = 0
        replay_tok = 0
        align_cos_list = []
        tr_accepted = 0
        tr_rejected = 0
        rattle_calls = 0
        worker_compute_s = 0.0
        t_arm0 = time.monotonic()

        for r in range(n_rounds):
            # Periodic frozen snapshot refresh for Arms 2 & 3 (once every 10 rounds = 80 hub steps)
            if r % 10 == 0:
                frozen_snap.load_state_dict({k: v.detach().clone() for k, v in model.state_dict().items()})
                frozen_snap.eval()
                prelude_age = 0

            # Snapshot hub core at round start (core_sync sent to worker)
            w_core_start = core_vec(model.core)
            set_core_from_state(worker_core, model.core)
            worker_opt = torch.optim.AdamW(worker_core.parameters(), lr=3e-4, weight_decay=0.01)

            # Hub executes 8 AR steps on Stream A and emits 2 bridge packets from first 2 steps
            bridges = []
            for s in range(hub_steps_per_round):
                xb, yb = hub_batches[r][s]
                xb, yb = xb.to(device), yb.to(device)
                hub_opt.zero_grad(set_to_none=True)
                logits, h_pre, h_step1, h_star = model(xb, k_loops=4)
                loss = F.cross_entropy(logits.reshape(-1, 256), yb.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                hub_opt.step()
                if s < 2:
                    bridges.append((h_pre.detach(), h_star.detach()))

            w_core_hub_after = core_vec(model.core)
            delta_hub_true = w_core_hub_after - w_core_start
            prelude_age += hub_steps_per_round

            # Worker executes its arm policy governed by proved `rattle_dblock_idle_v1`
            tc0 = time.monotonic()
            delta_hub_part = torch.zeros_like(w_core_start)
            delta_idle_part = torch.zeros_like(w_core_start)
            fresh_done = 0
            replay_done = 0
            local_done = 0

            # Phase 1: Fresh hub bridges (Arms 0, 1, 3; skipped in pure local Arm 2)
            if arm in ("A0_idle_wait_baseline", "A1_dot_bridge_replay_R1", "A3_rattle_hybrid_local"):
                # Verify Rattle non-starvation invariant: pending_fresh=1 MUST return 0!
                act_busy = gov.rattle_dblock_idle_decide(1, 1, 1, 1, 0, 0, 5000, 48000, 0, fresh_done, replay_done, 1, local_done, 4, prelude_age, max_prelude_age)
                rattle_calls += 1
                assert act_busy == 0, "Rattle fresh-bridge priority violated!"
                for h_pre_b, h_star_b in bridges:
                    dblock_step(worker_core, worker_opt, h_pre_b, h_star_b, gov, rng_t, use_edm_precond=True)
                    fresh_done += 1
                    hub_fresh_tok += tok_per_step
                delta_hub_part = core_vec(worker_core) - w_core_start

            # Phase 2: Slow-WAN idle window (48s simulated wait, pending_fresh=0, pending_sync=0)
            if arm == "A1_dot_bridge_replay_R1":
                for idx_b, (h_pre_b, h_star_b) in enumerate(bridges):
                    act = gov.rattle_dblock_idle_decide(
                        1, 1, 1, 0, 0, 0, 8000, 48000, 0, fresh_done, replay_done,
                        0, 0, 0, prelude_age, max_prelude_age
                    )
                    rattle_calls += 1
                    if act == 2:
                        dblock_step(worker_core, worker_opt, h_pre_b, h_star_b, gov, rng_t, use_edm_precond=True)
                        replay_done += 1
                        replay_tok += tok_per_step
                delta_worker = core_vec(worker_core) - w_core_start

            elif arm == "A2_sakana_local_dblock":
                # Pure local-data Sakana DiffusionBlocks (4 fresh Stream-B steps, 0 hub bridges!)
                for li in range(4):
                    act = gov.rattle_dblock_idle_decide(
                        1, 1, 1, 0, 0, 0, 8000, 48000, 0, 0, 0,
                        1, local_done, 4, prelude_age, max_prelude_age
                    )
                    rattle_calls += 1
                    if act == 1:
                        lx, _ = local_batches[r][li]
                        lx = lx.to(device)
                        with torch.no_grad():
                            h_pre_l = frozen_snap.run_prelude(lx)
                            h_star_l, _ = frozen_snap.core.forward_k(h_pre_l, k_loops=4)
                        dblock_step(worker_core, worker_opt, h_pre_l, h_star_l, gov, rng_t, use_edm_precond=True)
                        local_done += 1
                        local_dblock_tok += tok_per_step
                delta_worker = core_vec(worker_core) - w_core_start

            elif arm == "A3_rattle_hybrid_local":
                # Fresh hub bridges already done; now run 2 fresh local-data DiffusionBlocks steps
                # starting from worker_core post-hub-bridge, then apply Rattle trust-region gate!
                w_pre_idle = core_vec(worker_core)
                for li in range(2):
                    act = gov.rattle_dblock_idle_decide(
                        1, 1, 1, 0, 0, 0, 8000, 44000, 0, fresh_done, replay_done,
                        1, local_done, 2, prelude_age, max_prelude_age
                    )
                    rattle_calls += 1
                    if act == 1:
                        lx, _ = local_batches[r][li]
                        lx = lx.to(device)
                        with torch.no_grad():
                            h_pre_l = frozen_snap.run_prelude(lx)
                            h_star_l, _ = frozen_snap.core.forward_k(h_pre_l, k_loops=4)
                        dblock_step(worker_core, worker_opt, h_pre_l, h_star_l, gov, rng_t, use_edm_precond=True)
                        local_done += 1
                        local_dblock_tok += tok_per_step
                delta_idle_part = core_vec(worker_core) - w_pre_idle
                # Rattle trust-region norm clamp + cosine drift gate against fresh hub-bridge delta!
                hn = float(delta_hub_part.norm().item())
                inorm = float(delta_idle_part.norm().item())
                cos_hi = float(F.cosine_similarity(delta_idle_part.unsqueeze(0), delta_hub_part.unsqueeze(0)).item()) if (hn > 1e-12 and inorm > 1e-12) else 0.0
                cos_sbps = max(0, min(20000, int(round((cos_hi + 1.0) * 10000.0))))
                # Require non-antagonistic alignment (cos >= -0.05 -> 9500) and cap idle norm <= 0.75 * hub_norm
                alpha_q16 = gov.rattle_dblock_trust_region_q16(
                    min(100000000, max(1, int(round(inorm * 65536.0)))),
                    min(100000000, max(1, int(round(hn * 65536.0)))),
                    49152,  # 0.75 * hub_norm cap
                    cos_sbps,
                    9500,   # min_cos = -0.05
                )
                rattle_calls += 1
                if alpha_q16 > 0:
                    tr_accepted += 1
                    delta_worker = delta_hub_part + (alpha_q16 / 65536.0) * delta_idle_part
                else:
                    tr_rejected += 1
                    delta_worker = delta_hub_part
            else:
                delta_worker = delta_hub_part

            worker_compute_s += time.monotonic() - tc0

            # Measure exact cosine alignment against Hub's TRUE full-model update!
            if delta_worker.norm().item() > 1e-12 and delta_hub_true.norm().item() > 1e-12:
                c_true = float(F.cosine_similarity(delta_worker.unsqueeze(0), delta_hub_true.unsqueeze(0)).item())
                align_cos_list.append(c_true)

            # Hub consensus merge (identical alpha=0.15 across all 4 arms!)
            with torch.no_grad():
                off = 0
                for p in model.core.parameters():
                    n = p.numel()
                    p.add_(merge_alpha * delta_worker[off:off + n].view_as(p))
                    off += n

        # Proved Rattle credit accounting
        uniq_tok = int(gov.rattle_dblock_credit_unique(hub_fresh_tok, local_dblock_tok, replay_tok))
        tot_tok = int(gov.rattle_dblock_credit_total(hub_fresh_tok, local_dblock_tok, replay_tok))
        rattle_calls += 2

        dev_m = eval_split(model, dev_data, device)
        test_m = eval_split(model, test_data, device)
        arm_results[arm] = {
            "dev": dev_m,
            "test": test_m,
            "mean_cos_vs_true_hub": round(float(np.mean(align_cos_list)), 5) if align_cos_list else 0.0,
            "hub_fresh_tokens": hub_fresh_tok,
            "local_dblock_tokens": local_dblock_tok,
            "replay_tokens": replay_tok,
            "rattle_unique_new_tokens": uniq_tok,
            "rattle_total_processed_tokens": tot_tok,
            "trust_region_accepted": tr_accepted,
            "trust_region_rejected": tr_rejected,
            "rattle_governor_calls": rattle_calls,
            "worker_compute_s": round(worker_compute_s, 3),
            "wall_s": round(time.monotonic() - t_arm0, 2),
        }
        del model, worker_core, frozen_snap, hub_opt
        torch.cuda.empty_cache()

    return {
        "seed": seed,
        "warm_start_dev": warm_dev,
        "warm_start_test": warm_test,
        "arms": arm_results,
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.cuda.reset_peak_memory_stats(device)
    gov = load_rattle_gov(SO_PATH)

    train_all = load_byte_tensor(DATA_DIR / "wikitext2.train.bin")
    dev_data = load_byte_tensor(DATA_DIR / "wikitext2.dev.bin")
    test_data = load_byte_tensor(DATA_DIR / "wikitext2.test.bin")
    mid = len(train_all) // 2
    stream_a = train_all[:mid]   # Hub-only stream (262,144 bytes)
    stream_b = train_all[mid:]   # Worker disjoint local stream (262,144 bytes)

    seeds = [101, 202]
    per_seed = []
    for s in seeds:
        t0 = time.monotonic()
        res = run_seed(s, gov, device, stream_a, stream_b, dev_data, test_data)
        per_seed.append(res)
        print(f"[seed={s}] done in {time.monotonic() - t0:.1f}s | warm test K4={res['warm_start_test']['k4_bpb']}", flush=True)
        for aname, ad in res["arms"].items():
            print(
                f"  {aname:28s} devK4={ad['dev']['k4_bpb']:.5f} testK4={ad['test']['k4_bpb']:.5f} "
                f"dGain={ad['test']['depth_gain_bpb']:+.5f} cosTrue={ad['mean_cos_vs_true_hub']:+.5f} "
                f"uniq={ad['rattle_unique_new_tokens']} rep={ad['replay_tokens']} "
                f"tr={ad['trust_region_accepted']}/{ad['trust_region_accepted']+ad['trust_region_rejected']}",
                flush=True,
            )

    peak_vram_mb = round(torch.cuda.max_memory_reserved(device) / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0

    # Aggregate 2-seed means
    agg = {}
    for aname in per_seed[0]["arms"]:
        agg[aname] = {
            "mean_dev_k4_bpb": round(float(np.mean([r["arms"][aname]["dev"]["k4_bpb"] for r in per_seed])), 5),
            "mean_test_k4_bpb": round(float(np.mean([r["arms"][aname]["test"]["k4_bpb"] for r in per_seed])), 5),
            "mean_test_k1_bpb": round(float(np.mean([r["arms"][aname]["test"]["k1_bpb"] for r in per_seed])), 5),
            "mean_test_depth_gain_bpb": round(float(np.mean([r["arms"][aname]["test"]["depth_gain_bpb"] for r in per_seed])), 5),
            "mean_cos_vs_true_hub": round(float(np.mean([r["arms"][aname]["mean_cos_vs_true_hub"] for r in per_seed])), 5),
            "rattle_unique_new_tokens": per_seed[0]["arms"][aname]["rattle_unique_new_tokens"],
            "replay_tokens": per_seed[0]["arms"][aname]["replay_tokens"],
            "rattle_total_processed_tokens": per_seed[0]["arms"][aname]["rattle_total_processed_tokens"],
            "trust_region_accept_total": sum(r["arms"][aname]["trust_region_accepted"] for r in per_seed),
            "trust_region_reject_total": sum(r["arms"][aname]["trust_region_rejected"] for r in per_seed),
            "rattle_governor_calls_total": sum(r["arms"][aname]["rattle_governor_calls"] for r in per_seed),
        }

    base_test = agg["A0_idle_wait_baseline"]["mean_test_k4_bpb"]
    for aname, d in agg.items():
        d["delta_test_k4_bpb_vs_A0"] = round(d["mean_test_k4_bpb"] - base_test, 5)

    report = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "peak_vram_reserved_mib": peak_vram_mb,
        "rattle_so_sha256": hashlib.sha256(SO_PATH.read_bytes()).hexdigest(),
        "seeds": seeds,
        "rounds_per_arm": 30,
        "hub_steps_per_round": 8,
        "aggregate": agg,
        "per_seed": per_seed,
        "caveat": "Controlled 4.8M Dory-ELR proxy on official WikiText-2 train(A/B)/dev/test splits; validates relative behavior of slow-WAN idle policies under exact hub cadence before any 700M live cutover.",
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nDONE! peak_vram_reserved_mib={peak_vram_mb} MiB | receipt={OUT_JSON}", flush=True)
    print(json.dumps(agg, indent=2), flush=True)


if __name__ == "__main__":
    main()
