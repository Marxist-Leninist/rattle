#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Phase 2 Matched 2-Seed GPU Ablation: Fixing the MSE-Inertia Defect via
True Sakana Sec.5.5 Local-Data DiffusionBlocks + Frozen-Coda Next-Token LM-CE!

Phase 1 proved that pure hidden-state MSE (both Dot's bridge replay A1 and
local frozen-h_star MSE A2/A3) hurts held-out K4 BPB (+0.004..+0.005) and
drives cos(delta_worker, delta_hub_true) more negative (-0.055 -> -0.087).

Phase 2 tests the exact mechanistic fix on the IDENTICAL 2 seeds (101, 202),
warm-start checkpoints, and WikiText-2 train(A/B)/dev/test splits:
  A0_idle_wait_baseline         : Current Node 4 (2 hub bridges/rd, idle during WAN wait)
  A4_sakana_1pass_local_LM_CE   : Zero hub bridges! During WAN wait, runs 4 single-pass
                                  Sakana DiffusionBlocks noisy-Core steps on unseen local Stream B
                                  supervised by FROZEN-Coda next-token CE (0 Prelude/Coda backprop,
                                  frozen Prelude+Coda synced only every 10 rounds = 80 steps!).
  A5_rattle_hybrid_1pass_LM_CE  : Fresh hub bridges FIRST (2 steps, never starved) + 2 unseen local
                                  Stream-B single-pass DiffusionBlocks LM-CE steps during WAN idle,
                                  governed by proved `librattle_dblock_idle_v1_proved.so`!
  A6_rattle_local_k4_LM_CE      : Zero hub bridges! 4 local Stream-B K=4 Core steps supervised by
                                  frozen Prelude+Coda LM-CE (isolates 1-pass DiffusionBlocks vs K=4!).
"""
from __future__ import annotations

import copy
import ctypes
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_dblock_ablation as p1


def local_dblock_lmce_step(
    worker_core: p1.DoryELRCore,
    worker_opt: torch.optim.Optimizer,
    frozen_snap: p1.DoryELRModel,
    lx: torch.Tensor,
    ly: torch.Tensor,
    gov,
    rng_torch: torch.Generator,
    mode: str = "1pass_noisy_lmce",
) -> float:
    """Train ONLY `worker_core` on unseen local Stream B `(lx, ly)` using frozen
    periodic Prelude + Coda snapshot (zero Prelude/Coda weight updates, zero hub bridges!)."""
    worker_opt.zero_grad(set_to_none=True)
    with torch.no_grad():
        h_pre = frozen_snap.run_prelude(lx)
        if mode == "1pass_noisy_lmce":
            # Sakana Sec.5.5 single-pass recurrent diffusion denoising:
            # sample intermediate trajectory state + EDM noise, then predict next-token logits
            # after ONE shared-core denoising pass through frozen Coda!
            h_star_ref, _ = frozen_snap.core.forward_k(h_pre, k_loops=4)
            t_val = 0.50 + 0.45 * float(torch.rand(1, device=lx.device, generator=rng_torch).item())
            sigma = 0.04 + 0.21 * float(torch.rand(1, device=lx.device, generator=rng_torch).item())
            sigma_q16 = max(1310, min(524288, int(round(sigma * 65536.0))))
            c_skip = gov.rattle_dblock_edm_cskip_q16(sigma_q16, 65536) / 65536.0
            rms = h_star_ref.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-4)
            eps = torch.randn(h_star_ref.shape, generator=rng_torch, device=lx.device, dtype=h_star_ref.dtype) * rms
            h_noisy = (1.0 - t_val) * h_pre + t_val * h_star_ref + sigma * eps

    if mode == "1pass_noisy_lmce":
        pred_raw = worker_core.step_once(h_noisy, h_pre)
        h_out = c_skip * h_noisy + (1.0 - c_skip) * pred_raw
    elif mode == "k4_lmce":
        h_out, _ = worker_core.forward_k(h_pre, k_loops=4)
    else:
        raise ValueError(mode)

    # Pass through FROZEN Coda+LM head (frozen_snap params have requires_grad=False!)
    logits = frozen_snap.run_coda(h_out)
    loss = F.cross_entropy(logits.reshape(-1, 256), ly.reshape(-1))
    loss.backward()
    torch.nn.utils.clip_grad_norm_(worker_core.parameters(), 1.0)
    worker_opt.step()
    return float(loss.item())


def run_seed_p2(seed: int, gov, device: torch.device, stream_a: torch.Tensor, stream_b: torch.Tensor, dev_data: torch.Tensor, test_data: torch.Tensor) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    B, T = 8, 128
    tok_per_step = B * T
    warmup_steps = 300
    n_rounds = 30
    hub_steps_per_round = 8
    merge_alpha = 0.15

    # Exact same warm-start & batch sequence as Phase 1!
    base_model = p1.DoryELRModel().to(device)
    base_opt = torch.optim.AdamW(base_model.parameters(), lr=8e-4, weight_decay=0.01)
    rng_warm = np.random.default_rng(seed * 1000 + 1)
    for _ in range(warmup_steps):
        xb, yb = p1.sample_batch(stream_a, rng_warm, B, T, device)
        base_opt.zero_grad(set_to_none=True)
        logits, _, _, _ = base_model(xb, k_loops=4)
        loss = F.cross_entropy(logits.reshape(-1, 256), yb.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
        base_opt.step()

    warm_dev = p1.eval_split(base_model, dev_data, device)
    warm_test = p1.eval_split(base_model, test_data, device)
    warm_state = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
    warm_opt_state = copy.deepcopy(base_opt.state_dict())

    rng_hub = np.random.default_rng(seed * 1000 + 2)
    hub_batches = [
        [p1.sample_batch(stream_a, rng_hub, B, T, torch.device("cpu")) for _ in range(hub_steps_per_round)]
        for _ in range(n_rounds)
    ]
    rng_loc = np.random.default_rng(seed * 1000 + 3)
    local_batches = [
        [p1.sample_batch(stream_b, rng_loc, B, T, torch.device("cpu")) for _ in range(4)]
        for _ in range(n_rounds)
    ]

    arm_names = [
        "A0_idle_wait_baseline",
        "A4_sakana_1pass_local_LM_CE",
        "A5_rattle_hybrid_1pass_LM_CE",
        "A6_rattle_local_k4_LM_CE",
    ]
    arm_results = {}

    for arm in arm_names:
        model = p1.DoryELRModel().to(device)
        model.load_state_dict({k: v.to(device) for k, v in warm_state.items()})
        hub_opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
        hub_opt.load_state_dict(copy.deepcopy(warm_opt_state))
        for g in hub_opt.param_groups:
            g["lr"] = 5e-4

        worker_core = p1.DoryELRCore(256, 4, 768, n_layers=2).to(device)
        frozen_snap = p1.DoryELRModel().to(device)
        frozen_snap.load_state_dict({k: v.to(device) for k, v in warm_state.items()})
        frozen_snap.eval()
        for param in frozen_snap.parameters():
            param.requires_grad_(False)
        prelude_age = 0
        max_prelude_age = 80

        rng_t = torch.Generator(device=device)
        rng_t.manual_seed(seed * 100 + arm_names.index(arm) + 17)

        hub_fresh_tok = 0
        local_dblock_tok = 0
        replay_tok = 0
        align_cos_list = []
        rattle_calls = 0
        worker_compute_s = 0.0
        t_arm0 = time.monotonic()

        for r in range(n_rounds):
            if r % 10 == 0:
                frozen_snap.load_state_dict({k: v.detach().clone() for k, v in model.state_dict().items()})
                frozen_snap.eval()
                for param in frozen_snap.parameters():
                    param.requires_grad_(False)
                prelude_age = 0

            w_core_start = p1.core_vec(model.core)
            p1.set_core_from_state(worker_core, model.core)
            worker_opt = torch.optim.AdamW(worker_core.parameters(), lr=5e-4, weight_decay=0.01)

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

            delta_hub_true = p1.core_vec(model.core) - w_core_start
            prelude_age += hub_steps_per_round

            tc0 = time.monotonic()
            fresh_done = 0
            local_done = 0
            if arm in ("A0_idle_wait_baseline", "A5_rattle_hybrid_1pass_LM_CE"):
                act_busy = gov.rattle_dblock_idle_decide(1, 1, 1, 1, 0, 0, 5000, 48000, 0, 0, 0, 1, 0, 4, prelude_age, max_prelude_age)
                rattle_calls += 1
                assert act_busy == 0
                for h_pre_b, h_star_b in bridges:
                    p1.dblock_step(worker_core, worker_opt, h_pre_b, h_star_b, gov, rng_t, use_edm_precond=True)
                    fresh_done += 1
                    hub_fresh_tok += tok_per_step

            if arm == "A4_sakana_1pass_local_LM_CE":
                for li in range(4):
                    act = gov.rattle_dblock_idle_decide(1, 1, 1, 0, 0, 0, 8000, 48000, 0, 0, 0, 1, local_done, 4, prelude_age, max_prelude_age)
                    rattle_calls += 1
                    if act == 1:
                        lx, ly = local_batches[r][li]
                        local_dblock_lmce_step(worker_core, worker_opt, frozen_snap, lx.to(device), ly.to(device), gov, rng_t, mode="1pass_noisy_lmce")
                        local_done += 1
                        local_dblock_tok += tok_per_step

            elif arm == "A5_rattle_hybrid_1pass_LM_CE":
                for li in range(2):
                    act = gov.rattle_dblock_idle_decide(1, 1, 1, 0, 0, 0, 8000, 44000, 0, fresh_done, 0, 1, local_done, 2, prelude_age, max_prelude_age)
                    rattle_calls += 1
                    if act == 1:
                        lx, ly = local_batches[r][li]
                        local_dblock_lmce_step(worker_core, worker_opt, frozen_snap, lx.to(device), ly.to(device), gov, rng_t, mode="1pass_noisy_lmce")
                        local_done += 1
                        local_dblock_tok += tok_per_step

            elif arm == "A6_rattle_local_k4_LM_CE":
                for li in range(4):
                    act = gov.rattle_dblock_idle_decide(1, 1, 1, 0, 0, 0, 8000, 48000, 0, 0, 0, 1, local_done, 4, prelude_age, max_prelude_age)
                    rattle_calls += 1
                    if act == 1:
                        lx, ly = local_batches[r][li]
                        local_dblock_lmce_step(worker_core, worker_opt, frozen_snap, lx.to(device), ly.to(device), gov, rng_t, mode="k4_lmce")
                        local_done += 1
                        local_dblock_tok += tok_per_step

            delta_worker = p1.core_vec(worker_core) - w_core_start
            worker_compute_s += time.monotonic() - tc0

            if delta_worker.norm().item() > 1e-12 and delta_hub_true.norm().item() > 1e-12:
                c_true = float(F.cosine_similarity(delta_worker.unsqueeze(0), delta_hub_true.unsqueeze(0)).item())
                align_cos_list.append(c_true)

            with torch.no_grad():
                off = 0
                for p in model.core.parameters():
                    n = p.numel()
                    p.add_(merge_alpha * delta_worker[off:off + n].view_as(p))
                    off += n

        uniq_tok = int(gov.rattle_dblock_credit_unique(hub_fresh_tok, local_dblock_tok, replay_tok))
        tot_tok = int(gov.rattle_dblock_credit_total(hub_fresh_tok, local_dblock_tok, replay_tok))
        rattle_calls += 2

        dev_m = p1.eval_split(model, dev_data, device)
        test_m = p1.eval_split(model, test_data, device)
        arm_results[arm] = {
            "dev": dev_m,
            "test": test_m,
            "mean_cos_vs_true_hub": round(float(np.mean(align_cos_list)), 5) if align_cos_list else 0.0,
            "hub_fresh_tokens": hub_fresh_tok,
            "local_dblock_tokens": local_dblock_tok,
            "replay_tokens": replay_tok,
            "rattle_unique_new_tokens": uniq_tok,
            "rattle_total_processed_tokens": tot_tok,
            "rattle_governor_calls": rattle_calls,
            "worker_compute_s": round(worker_compute_s, 3),
            "wall_s": round(time.monotonic() - t_arm0, 2),
        }
        del model, worker_core, frozen_snap, hub_opt
        torch.cuda.empty_cache()

    return {"seed": seed, "warm_start_dev": warm_dev, "warm_start_test": warm_test, "arms": arm_results}


def main():
    so_path = Path(sys.argv[1])
    data_dir = Path(sys.argv[2])
    out_json = Path(sys.argv[3])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.cuda.reset_peak_memory_stats(device)
    gov = p1.load_rattle_gov(so_path)

    train_all = p1.load_byte_tensor(data_dir / "wikitext2.train.bin")
    dev_data = p1.load_byte_tensor(data_dir / "wikitext2.dev.bin")
    test_data = p1.load_byte_tensor(data_dir / "wikitext2.test.bin")
    mid = len(train_all) // 2
    stream_a, stream_b = train_all[:mid], train_all[mid:]

    seeds = [101, 202]
    per_seed = []
    for s in seeds:
        t0 = time.monotonic()
        res = run_seed_p2(s, gov, device, stream_a, stream_b, dev_data, test_data)
        per_seed.append(res)
        print(f"[seed={s}] done in {time.monotonic() - t0:.1f}s | warm test K4={res['warm_start_test']['k4_bpb']}", flush=True)
        for aname, ad in res["arms"].items():
            print(
                f"  {aname:30s} devK4={ad['dev']['k4_bpb']:.5f} testK4={ad['test']['k4_bpb']:.5f} "
                f"dGain={ad['test']['depth_gain_bpb']:+.5f} cosTrue={ad['mean_cos_vs_true_hub']:+.5f} "
                f"comp={ad['worker_compute_s']:.2f}s uniq={ad['rattle_unique_new_tokens']}",
                flush=True,
            )

    peak_vram_mb = round(torch.cuda.max_memory_reserved(device) / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0
    agg = {}
    for aname in per_seed[0]["arms"]:
        agg[aname] = {
            "mean_dev_k4_bpb": round(float(np.mean([r["arms"][aname]["dev"]["k4_bpb"] for r in per_seed])), 5),
            "mean_test_k4_bpb": round(float(np.mean([r["arms"][aname]["test"]["k4_bpb"] for r in per_seed])), 5),
            "mean_test_k1_bpb": round(float(np.mean([r["arms"][aname]["test"]["k1_bpb"] for r in per_seed])), 5),
            "mean_test_depth_gain_bpb": round(float(np.mean([r["arms"][aname]["test"]["depth_gain_bpb"] for r in per_seed])), 5),
            "mean_cos_vs_true_hub": round(float(np.mean([r["arms"][aname]["mean_cos_vs_true_hub"] for r in per_seed])), 5),
            "mean_worker_compute_s": round(float(np.mean([r["arms"][aname]["worker_compute_s"] for r in per_seed])), 3),
            "rattle_unique_new_tokens": per_seed[0]["arms"][aname]["rattle_unique_new_tokens"],
            "replay_tokens": per_seed[0]["arms"][aname]["replay_tokens"],
        }
    base_test = agg["A0_idle_wait_baseline"]["mean_test_k4_bpb"]
    for aname, d in agg.items():
        d["delta_test_k4_bpb_vs_A0"] = round(d["mean_test_k4_bpb"] - base_test, 5)

    report = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "peak_vram_reserved_mib": peak_vram_mb,
        "rattle_so_sha256": hashlib.sha256(so_path.read_bytes()).hexdigest(),
        "seeds": seeds,
        "aggregate": agg,
        "per_seed": per_seed,
    }
    out_json.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nPHASE 2 DONE! peak_vram_reserved_mib={peak_vram_mb} MiB", flush=True)
    print(json.dumps(agg, indent=2), flush=True)


if __name__ == "__main__":
    main()
