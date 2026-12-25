#!/usr/bin/env python3
"""
Causal Training-Side Native Calibration Verification for K=32 Detached 2-Pass DiffusionBlocks:
Our safe-calibration study showed ||head|| / tau* ~= 10.0 across all 6 K=32 seeds:
  - 2pass takes ~900 steps in 30s (vs ~1950 for 1pass), leaving ||head|| at 8.89 / 9.04 on
    seeds 6201 & 6203 (under-confident -> tau* = 0.870 / 0.846) while 6202 reached 9.84 (tau*=1.00).
Here we test giving ONLY `m.head.weight` a 1.5x LR multiplier (under the EXACT same 30.0s wall clock,
EXACT same Rattle `||head|| <= 10.0` cap, and EXACT same seeds 6201-6203), then evaluate all 3 new
checkpoints + the 3 K=16 v2_2pass_final checkpoints via our formally proved Rattle Safe-Calibration Gate.
"""
import copy
import json
import math
import pathlib
import random
import time
import torch
import native_v2 as native
from model_v2 import ModelV2
from train_k32_v2 import (
    read_data, sample, sigma_draw, evaluate,
    rattle_gpu_clip_and_gate, clamp_head_norm_, T, B, EVAL_DRAWS, SEEDS,
)
from eval_safe_calib_v3 import eval_one_checkpoint


def train_2pass_headcal(seed: int, data, head_lr_mult: float = 1.5, wall_target: float = 30.0):
    m = ModelV2("diffusion", 32, 64, T, 32, seed).cuda()
    base_lr = 3e-4
    head_params = [m.head.weight]
    other_params = [p for n, p in m.named_parameters() if n != "head.weight"]
    opt = torch.optim.AdamW(
        [
            {"params": other_params, "lr": base_lr, "base_lr": base_lr},
            {"params": head_params, "lr": base_lr * head_lr_mult, "base_lr": base_lr * head_lr_mult},
        ],
        weight_decay=0.01,
    )
    params_list = list(m.parameters())
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    data_rng = random.Random(seed + 111)
    noise = torch.Generator().manual_seed(seed + 222)
    sg = torch.Generator().manual_seed(seed + 333)

    start = time.perf_counter()
    eval_s = 0.0
    best_dev_bpb = float("inf")
    best_state = None
    skipped_steps = clipped_steps = 0
    steps = 0
    m.train()

    for step in range(4000):
        elapsed_now = max(0.0, time.perf_counter() - start - eval_s)
        prog = min(1.0, elapsed_now / max(1e-6, wall_target))
        mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = pg["base_lr"] * mult

        x, y, _ = sample(data["train"], data_rng)
        x, y = x.cuda(), y.cuda()
        opt.zero_grad(set_to_none=True)
        eps = torch.randn((B, T, 32), generator=noise).cuda()
        sig = sigma_draw(sg, B).cuda()
        loss_val = m.detached_twopass_step(x, y, sig, eps, snr_norm=True, step_ratio=0.5)
        gate, _, _ = rattle_gpu_clip_and_gate(params_list, max_norm=1.0)
        if gate == 0 or not math.isfinite(loss_val):
            skipped_steps += 1
        else:
            if gate == 2:
                clipped_steps += 1
            opt.step()
            clamp_head_norm_(m, 10.0)

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start - eval_s
        hit_wall = elapsed >= wall_target
        if ((step + 1) % 80 == 0) or hit_wall:
            s0 = time.perf_counter()
            dev = evaluate(m, "diffusion_2pass_stable", data["validation"], 7711, 16, draws=EVAL_DRAWS, tau=1.0)
            eval_s += time.perf_counter() - s0
            if math.isfinite(dev["predictive_bpb"]) and dev["predictive_bpb"] < best_dev_bpb:
                best_dev_bpb = dev["predictive_bpb"]
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in m.state_dict().items()})
            m.train()
        if hit_wall:
            steps = step + 1
            break

    peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
    hnorm = float(m.head.weight.data.norm().item())
    out_dir = pathlib.Path("results_k32_headcal")
    out_dir.mkdir(exist_ok=True)
    ckpt_path = out_dir / f"k32-2pass-headcal-{seed}.final.pt"
    torch.save(
        {
            "arm": "diffusion_2pass_headcal",
            "depth": 32,
            "seed": seed,
            "step": steps,
            "head_lr_mult": head_lr_mult,
            "head_norm": hnorm,
            "peak_alloc_mb": round(peak_mb, 2),
            "model": {k: v.detach().cpu() for k, v in m.state_dict().items()},
        },
        ckpt_path,
    )
    print(f"[TRAIN k32_2pass_headcal seed={seed}] steps={steps} wall={elapsed:.2f}s hnorm={hnorm:.3f} peak={peak_mb:.2f}MB skipped={skipped_steps} clipped={clipped_steps}", flush=True)
    return ckpt_path


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    native.load("db_kernels_v2.ptx")
    data = read_data()

    print("=== 1. Train 3-seed x 30s K=32 Detached 2-Pass with head_lr_mult=1.5 (Rattle ||head||<=10.0) ===", flush=True)
    new_ckpts = []
    for s in SEEDS:
        p = train_2pass_headcal(s, data, head_lr_mult=1.5, wall_target=30.0)
        new_ckpts.append((f"k32_2pass_headcal_{s}", str(p), 32))

    # Also add K=16 v2_2pass_final (3 seeds) for cross-depth verification
    extra_k16 = []
    for s in SEEDS:
        p = pathlib.Path(f"results_main/v2-2pass-{s}.final.pt")
        if p.exists():
            extra_k16.append((f"k16_v2_2pass_final_{s}", str(p), 16))

    print("\n=== 2. Evaluate all 3 new K=32 headcal + 3 K=16 v2_2pass checkpoints with Rattle Safe-Calibration Gate ===", flush=True)
    results = []
    for lbl, p, d in new_ckpts + extra_k16:
        results.append(eval_one_checkpoint(lbl, p, d, data))

    groups = {}
    for r in results:
        g = r["label"].rsplit("_", 1)[0]
        groups.setdefault(g, []).append(r)

    summary = {}
    print("\n=== HEADCAL + K16 GROUP SUMMARY (3-Seed Means, M=16) ===", flush=True)
    for g, rows in groups.items():
        def mean_of(fn): return round(sum(fn(x) for x in rows) / len(rows), 4)
        summary[g] = {
            "n_seeds": len(rows),
            "mean_head_norm": mean_of(lambda x: x["head_norm"]),
            "mean_old_tau": mean_of(lambda x: x["old_naive_tau"]),
            "mean_cand_tau": mean_of(lambda x: x["continuous_cand_tau"]),
            "mean_safe_tau": mean_of(lambda x: x["rattle_safe_tau"]),
            "gate_admits": f"{sum(x['rattle_gate_admit'] for x in rows)}/{len(rows)}",
            "test32_raw_m16": mean_of(lambda x: x["test32_m16"]["raw"]["test_bpb"]),
            "test32_old_naive_m16": mean_of(lambda x: x["test32_m16"]["old_naive"]["test_bpb"]),
            "test32_rattle_safe_m16": mean_of(lambda x: x["test32_m16"]["rattle_safe"]["test_bpb"]),
            "test32_regressions_old": sum(1 for x in rows if x["test32_m16"]["old_naive"]["test_bpb"] > x["test32_m16"]["raw"]["test_bpb"] + 1e-6),
            "test32_regressions_safe": sum(1 for x in rows if x["test32_m16"]["rattle_safe"]["test_bpb"] > x["test32_m16"]["raw"]["test_bpb"] + 1e-6),
            "test128_raw_m16": mean_of(lambda x: x["test128_m16"]["raw"]["test_bpb"]),
            "test128_old_naive_m16": mean_of(lambda x: x["test128_m16"]["old_naive"]["test_bpb"]),
            "test128_rattle_safe_m16": mean_of(lambda x: x["test128_m16"]["rattle_safe"]["test_bpb"]),
            "test128_regressions_old": sum(1 for x in rows if x["test128_m16"]["old_naive"]["test_bpb"] > x["test128_m16"]["raw"]["test_bpb"] + 1e-6),
            "test128_regressions_safe": sum(1 for x in rows if x["test128_m16"]["rattle_safe"]["test_bpb"] > x["test128_m16"]["raw"]["test_bpb"] + 1e-6),
        }
        print(f"  {g:22s}: {json.dumps(summary[g])}", flush=True)

    pathlib.Path("results_k32_headcal/headcal_and_k16_report.json").write_text(
        json.dumps({"group_summary": summary, "per_checkpoint": results}, indent=2) + "\n"
    )
    print("HEADCAL_AND_K16_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
