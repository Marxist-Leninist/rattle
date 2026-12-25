"""Rattle PTX v2 Sustained K=16 DiffusionBlocks Trainer (2nd Improvement Pass).
Matched to the frozen WikiText-2 K=16 protocol (T=32, B=2, K=16, W=32, H=64, seeds 6201-6203).

Arms supported:
  - diffusion_1pass_stable : 1-pass DiffusionBlocks + Rattle GPU stability controls
  - diffusion_2pass_stable : Detached 2-pass DiffusionBlocks (O(1) act mem, zero BPTT) + stability controls
  - diffusion_1pass_raw    : Unstabilized baseline control (reproduces K=16 collapse)

All stability decisions mirror the formally proved Rattle contracts in gpu_fp32_stability.rt:
  - stable_edm_weight_cap (db_gpu_stable_edm_weight)
  - gpu_step_stability_gate (db_gpu_finite_norm_sq + db_gpu_scale_clamp)
  - val_rollback_update (monotonic best-validation checkpoint retention)
  - mixture_nll_envelope (db_gpu_scaled_log_softmax + db_gpu_mix_logprobs)
"""
import argparse
import copy
import hashlib
import json
import math
import os
import pathlib
import random
import resource
import time
import torch
import torch.nn.functional as F
import native_v2 as native
from model_v2 import ModelV2

DATA = pathlib.Path(os.environ["DB_DATA"])
T = 32
B = 2
K = 16
EVAL_DRAWS = 4
QUALITY_TARGET_BPB = 5.25
SEEDS = (6201, 6202, 6203)


def need(x, m):
    if not x:
        raise RuntimeError(m)


def read_data():
    m = json.loads((DATA / "manifest.json").read_bytes())
    need(m["schema"] == "wikitext-byte-document.v1", "dataset provenance")
    out = {}
    seen = set()
    for split, f in [("train", "train.bin"), ("validation", "validation.bin"), ("test", "test.bin")]:
        meta = m["splits"][split]
        raw = (DATA / f).read_bytes()
        need(hashlib.sha256(raw).hexdigest() == meta["sha256"], "exact dataset sha")
        docs = []
        for d in meta["documents"]:
            start, n = d["offset"], d["length"]
            b = raw[start : start + n]
            need(len(b) == n and hashlib.sha256(b).hexdigest() == d["sha256"], "document digest")
            need(d["sha256"] not in seen, "duplicate document")
            seen.add(d["sha256"])
            if n >= T + 1:
                docs.append((start, n, d["sha256"]))
        need(bool(docs), "eligible documents")
        out[split] = (raw, docs, meta["sha256"])
    return out


def sample(split, rng, count=B):
    raw, docs, _ = split
    xx, yy, offset = [], [], []
    for _ in range(count):
        start, n, h = docs[rng.randrange(len(docs))]
        p = start + rng.randrange(n - T)
        row = raw[p : p + T + 1]
        xx.append(list(row[:-1]))
        yy.append(list(row[1:]))
        offset.append([p, h])
    return torch.tensor(xx, dtype=torch.long), torch.tensor(yy, dtype=torch.long), offset


def sigma_draw(g, b, sigma_min=0.002, sigma_max=80.0):
    out = []
    while len(out) < b:
        s = math.exp(-1.2 + 1.2 * float(torch.randn((), generator=g)))
        if sigma_min <= s <= sigma_max:
            out.append(s)
    return torch.tensor(out, dtype=torch.float32)


def evaluate(m, split, seed, windows, draws=EVAL_DRAWS, tau=1.0):
    d = random.Random(seed)
    ng = torch.Generator().manual_seed(seed + 900)
    n = 0
    loss = 0.0
    correct = 0
    offsets = []
    m.eval()
    saved_counts = native.COUNT.copy()
    native.reset()
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(windows // B):
            x, y, off = sample(split, d)
            x, y = x.cuda(), y.cuda()
            lp = m.sample_mixture_logp(x, ng, draws=draws, tau=tau)
            n += y.numel()
            loss += float((-lp.gather(-1, y[..., None]).sum()).item())
            correct += int((lp.argmax(-1) == y).sum().item())
            offsets += off
    torch.cuda.synchronize()
    secs = time.perf_counter() - t0
    eval_counts = native.COUNT.copy()
    native.COUNT.clear()
    native.COUNT.update(saved_counts)
    return {
        "predictive_nll_nats": loss / n,
        "predictive_bpb": (loss / n) / math.log(2),
        "top1": correct / n,
        "tokens": n,
        "draws": draws,
        "tau": tau,
        "seconds": secs,
        "offsets_sha256": hashlib.sha256(json.dumps(offsets, sort_keys=True).encode()).hexdigest(),
        "native_counts": eval_counts,
        "diffusion_likelihood_exact": False,
    }


def rattle_gpu_clip_and_gate(params, max_norm=1.0):
    """Implements gpu_step_stability_gate using Rattle PTX db_gpu_finite_norm_sq + db_gpu_scale_clamp."""
    grads = [p.grad for p in params if p.grad is not None]
    norm_sq, nonfinite = native.finite_norm_sq(grads)
    if nonfinite > 0 or not math.isfinite(norm_sq):
        return 0, norm_sq, nonfinite
    if norm_sq <= max_norm * max_norm:
        return 1, norm_sq, 0
    scale = max_norm / math.sqrt(norm_sq)
    for g in grads:
        native.scale_clamp_(g, scale=scale, max_abs=max_norm)
    return 2, norm_sq, 0


def clamp_head_norm_(model, head_max_norm):
    """Optional Rattle-PTX-enforced bound on head.weight L2 norm to prevent overconfident logit explosion."""
    if head_max_norm <= 0:
        return
    w = model.head.weight.data
    nsq, bad = native.finite_norm_sq([w])
    if bad == 0 and nsq > head_max_norm * head_max_norm:
        scale = head_max_norm / math.sqrt(nsq)
        native.scale_clamp_(w, scale=scale, max_abs=head_max_norm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["diffusion_1pass_stable", "diffusion_2pass_stable", "diffusion_1pass_raw"], required=True)
    ap.add_argument("--seed", type=int, choices=SEEDS, required=True)
    ap.add_argument("--wall-target", type=float, default=30.0)
    ap.add_argument("--max-steps", type=int, default=4000)
    ap.add_argument("--w-cap", type=float, default=8.0)
    ap.add_argument("--snr-norm", action="store_true")
    ap.add_argument("--sigma-min", type=float, default=0.002)
    ap.add_argument("--head-max-norm", type=float, default=0.0)
    ap.add_argument("--step-ratio", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--cosine-lr", action="store_true")
    ap.add_argument("--probe-every", type=int, default=80)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    native.load("db_kernels_v2.ptx")
    data = read_data()

    setup0 = time.perf_counter()
    m = ModelV2("diffusion", 32, 64, T, K, args.seed).cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    torch.cuda.synchronize()
    setup_s = time.perf_counter() - setup0
    torch.cuda.reset_peak_memory_stats()

    data_rng = random.Random(args.seed + 111)
    noise = torch.Generator().manual_seed(args.seed + 222)
    sg = torch.Generator().manual_seed(args.seed + 333)
    params_list = list(m.parameters())
    params_count = sum(p.numel() for p in params_list)

    start = time.perf_counter()
    cpu0 = time.process_time()
    native.reset()
    tr = []
    probes = []
    eval_s = 0.0
    cpu_eval_s = 0.0
    peak_a = 0
    peak_r = 0
    skipped_steps = 0
    clipped_steps = 0

    best_dev_bpb = float("inf")
    best_dev_step = 0
    best_dev_time = 0.0
    best_state = None
    m.train()

    steps = args.max_steps
    for step in range(args.max_steps):
        if args.cosine_lr:
            elapsed_now = max(0.0, time.perf_counter() - start - eval_s)
            prog = min(1.0, elapsed_now / max(1e-6, args.wall_target))
            cur_lr = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

        x, y, _offs = sample(data["train"], data_rng)
        x, y = x.cuda(), y.cuda()
        opt.zero_grad(set_to_none=True)
        eps = torch.randn((B, T, 32), generator=noise).cuda()
        sig = sigma_draw(sg, B, sigma_min=args.sigma_min).cuda()

        if args.arm == "diffusion_1pass_raw":
            clean = m.codebook[y]
            z = native.blend(clean, eps, torch.ones_like(sig), sig)
            d = m.denoise(x, z, sig)
            logits = m.head(d)
            ce = F.cross_entropy(logits.transpose(1, 2), y, reduction="none").mean(1)
            w = (sig * sig + 0.25) / ((sig * 0.5) ** 2)
            loss = (w * ce).mean()
            need(torch.isfinite(loss), "nonfinite training loss")
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(params_list, 1.0)
            need(torch.isfinite(grad), "nonfinite grad")
            opt.step()
            loss_val = float(loss.detach())
        elif args.arm == "diffusion_1pass_stable":
            loss = m.stable_diff_loss(x, y, sig, eps, w_cap=args.w_cap, snr_norm=args.snr_norm)
            loss_val = float(loss.detach())
            if math.isfinite(loss_val):
                loss.backward()
                gate, _nsq, _bad = rattle_gpu_clip_and_gate(params_list, max_norm=1.0)
                if gate == 0:
                    skipped_steps += 1
                else:
                    if gate == 2:
                        clipped_steps += 1
                    opt.step()
                    clamp_head_norm_(m, args.head_max_norm)
            else:
                skipped_steps += 1
        else:
            # Detached 2-pass local training: Pass 1 frees graph before Pass 2 runs!
            loss_val = m.detached_twopass_step(
                x, y, sig, eps, w_cap=args.w_cap, snr_norm=args.snr_norm, step_ratio=args.step_ratio
            )
            gate, _nsq, _bad = rattle_gpu_clip_and_gate(params_list, max_norm=1.0)
            if gate == 0 or not math.isfinite(loss_val):
                skipped_steps += 1
            else:
                if gate == 2:
                    clipped_steps += 1
                opt.step()
                clamp_head_norm_(m, args.head_max_norm)

        tr.append(loss_val)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start - eval_s
        hit_wall = elapsed >= args.wall_target
        if (step + 1 in (40, 80, 120, 160)) or ((step + 1) % args.probe_every == 0) or hit_wall or (step + 1 == args.max_steps):
            peak_a = max(peak_a, torch.cuda.max_memory_allocated())
            peak_r = max(peak_r, torch.cuda.max_memory_reserved())
            s0 = time.perf_counter()
            p0 = time.process_time()
            dev = evaluate(m, data["validation"], 7711, 16, draws=EVAL_DRAWS, tau=1.0)
            eval_s += time.perf_counter() - s0
            cpu_eval_s += time.process_time() - p0
            head_norm = float(m.head.weight.data.norm().item())
            # Rattle val_rollback_update contract: promote iff finite and strictly improved!
            dev_bpb = dev["predictive_bpb"]
            promoted = math.isfinite(dev_bpb) and dev_bpb < best_dev_bpb
            if promoted:
                best_dev_bpb = dev_bpb
                best_dev_step = step + 1
                best_dev_time = elapsed
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in m.state_dict().items()})
            probes.append({
                "step": step + 1,
                "training_seconds": elapsed,
                "dev_bpb": dev_bpb,
                "best_dev_bpb": best_dev_bpb,
                "promoted": promoted,
                "head_norm": head_norm,
            })
            m.train()
            torch.cuda.reset_peak_memory_stats()
        if hit_wall:
            steps = step + 1
            break

    torch.cuda.synchronize()
    total_wall = time.perf_counter() - start
    wall = total_wall - eval_s
    gpu_peak_alloc = max(peak_a, torch.cuda.max_memory_allocated())
    gpu_peak_reserved = max(peak_r, torch.cuda.max_memory_reserved())
    cpu_s = time.process_time() - cpu0 - cpu_eval_s
    counts = native.COUNT.copy()
    tokens = steps * B * T

    # Evaluate FINAL step weights (proves sustained stability without collapse)
    final_dev = evaluate(m, data["validation"], 7711, 16, draws=EVAL_DRAWS, tau=1.0)
    final_test = evaluate(m, data["test"], 8821, 32, draws=EVAL_DRAWS, tau=1.0)
    final_head_norm = float(m.head.weight.data.norm().item())

    # Save final checkpoint
    out_path = pathlib.Path(args.out)
    final_ckpt = out_path.with_suffix(".final.pt")
    torch.save({"arm": args.arm, "seed": args.seed, "step": steps, "model": m.state_dict()}, final_ckpt)

    # Restore Rattle monotonic rollback-selected best validation checkpoint and evaluate
    rollback_dev = final_dev
    rollback_test = final_test
    rollback_head_norm = final_head_norm
    best_ckpt = out_path.with_suffix(".best.pt")
    if best_state is not None:
        m.load_state_dict({k: v.cuda() for k, v in best_state.items()})
        rollback_dev = evaluate(m, data["validation"], 7711, 16, draws=EVAL_DRAWS, tau=1.0)
        rollback_test = evaluate(m, data["test"], 8821, 32, draws=EVAL_DRAWS, tau=1.0)
        rollback_head_norm = float(m.head.weight.data.norm().item())
        torch.save({"arm": args.arm, "seed": args.seed, "step": best_dev_step, "model": best_state}, best_ckpt)

    result = {
        "arm": args.arm,
        "seed": args.seed,
        "depth_K": K,
        "width": 32,
        "hidden": 64,
        "parameters": params_count,
        "config": {
            "w_cap": args.w_cap,
            "snr_norm": args.snr_norm,
            "sigma_min": args.sigma_min,
            "head_max_norm": args.head_max_norm,
            "step_ratio": args.step_ratio,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "cosine_lr": args.cosine_lr,
            "wall_target_s": args.wall_target,
        },
        "steps": steps,
        "tokens": tokens,
        "training_wall_s": wall,
        "target_bytes_s": tokens / wall,
        "train_cuda_peak_allocated_bytes": gpu_peak_alloc,
        "train_cuda_peak_reserved_bytes": gpu_peak_reserved,
        "skipped_nonfinite_steps": skipped_steps,
        "clipped_steps": clipped_steps,
        "first_observed_target_5p25": next((q for q in probes if q["dev_bpb"] <= QUALITY_TARGET_BPB), None),
        "first_observed_target_4p75": next((q for q in probes if q["dev_bpb"] <= 4.75), None),
        "best_dev_bpb": best_dev_bpb,
        "best_dev_step": best_dev_step,
        "best_dev_time_s": best_dev_time,
        "final_head_norm": final_head_norm,
        "rollback_head_norm": rollback_head_norm,
        "final_dev": final_dev,
        "final_test": final_test,
        "rollback_dev": rollback_dev,
        "rollback_test": rollback_test,
        "learning_gain_per_s_final": (8.0 - final_test["predictive_bpb"]) / wall,
        "learning_gain_per_s_rollback": (8.0 - rollback_test["predictive_bpb"]) / max(1e-6, best_dev_time if best_dev_time > 0 else wall),
        "native_counts": counts,
        "dev_probes": probes,
        "final_ckpt_sha256": hashlib.sha256(final_ckpt.read_bytes()).hexdigest(),
        "best_ckpt_sha256": hashlib.sha256(best_ckpt.read_bytes()).hexdigest() if best_ckpt.exists() else None,
    }
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        f"{args.arm:24s} seed={args.seed} steps={steps:4d} wall={wall:5.2f}s "
        f"peak_mb={gpu_peak_alloc/1e6:5.2f} final_test={final_test['predictive_bpb']:.4f} "
        f"best_dev={best_dev_bpb:.4f}@{best_dev_step} rollback_test={rollback_test['predictive_bpb']:.4f} "
        f"head_norm={final_head_norm:.2f} skip={skipped_steps} clip={clipped_steps}"
    )


if __name__ == "__main__":
    main()
