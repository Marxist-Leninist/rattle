"""Rattle PTX v2 Depth-Parameterized (K=16 / K=32) 4-Arm Sustained GPU Trainer.
All 4 arms use Rattle-emitted db_kernels_v2.ptx (sm_75) and identical CUDA workspace
settings for apples-to-apples peak VRAM, ms/step, time-to-quality, and 30s held-out bpb.

Arms:
  - standard               : K-layer standard autoregressive Transformer (K unique blocks)
  - loop                   : Conventional K-step Looped Transformer with full BPTT (1 shared block)
  - diffusion_1pass_stable : 1-pass DiffusionBlocks + Rattle GPU SNR stability + rollback
  - diffusion_2pass_stable : Detached 2-pass DiffusionBlocks (O(1) act mem, zero BPTT) + stability
"""
import argparse
import copy
import hashlib
import json
import math
import os
import pathlib
import random
import time
import torch
import torch.nn.functional as F
import native_v2 as native
from model_v2 import ModelV2

DATA = pathlib.Path(os.environ.get("DB_DATA", "/workspace/dot-rattle-looped.KcN4fR/data"))
T = 32
B = 2
EVAL_DRAWS = 4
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


def ar_forward(m, x):
    h = m.clean(x)
    TT = x.shape[1]
    for b in m.blocks:
        h = b(h, m.ar_mask[:TT, :TT])
    return m.head(m.final(h))


def loop_forward(m, x, eps):
    TT = x.shape[1]
    h = m.mixed(x, 0.5 * eps, torch.zeros(x.shape[0], device=x.device))
    mask = m.db_mask if TT == m.t else native.mask(TT)
    for _ in range(m.k):
        h = m.blocks[0](h, mask)
    return m.head(m.final(h[:, TT:]))


def evaluate(m, arm, split, seed, windows, draws=EVAL_DRAWS, tau=1.0):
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
            if arm == "standard":
                lp = native.scaled_log_softmax(ar_forward(m, x), tau=tau)
            elif arm == "loop":
                eps = torch.randn((B, T, m.w), generator=ng).cuda()
                lp = native.scaled_log_softmax(loop_forward(m, x, eps), tau=tau)
            else:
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
        "draws": 1 if arm in ("standard", "loop") else draws,
        "tau": tau,
        "seconds": secs,
        "offsets_sha256": hashlib.sha256(json.dumps(offsets, sort_keys=True).encode()).hexdigest(),
        "native_counts": eval_counts,
        "diffusion_likelihood_exact": arm == "standard",
        "predictive_distribution": "deterministic_ar_categorical" if arm == "standard" else ("finite_stochastic_loop_draw" if arm == "loop" else "finite_denoiser_probability_mixture"),
    }


def rattle_gpu_clip_and_gate(params, max_norm=1.0):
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
    if head_max_norm <= 0:
        return
    w = model.head.weight.data
    nsq, bad = native.finite_norm_sq([w])
    if bad == 0 and nsq > head_max_norm * head_max_norm:
        scale = head_max_norm / math.sqrt(nsq)
        native.scale_clamp_(w, scale=scale, max_abs=head_max_norm)


def main():
    inclusive_start = time.perf_counter()
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["standard", "loop", "diffusion_1pass_stable", "diffusion_2pass_stable"], required=True)
    ap.add_argument("--depth", type=int, default=32)
    ap.add_argument("--width", type=int, choices=[128], default=128)
    ap.add_argument("--hidden", type=int, choices=[256], default=256)
    ap.add_argument("--seed", type=int, choices=SEEDS, required=True)
    ap.add_argument("--wall-target", type=float, default=60.0)
    ap.add_argument("--inclusive-target", type=float, default=180.0)
    ap.add_argument("--probe-seconds", type=float, default=15.0)
    ap.add_argument("--max-steps", type=int, default=4000)
    ap.add_argument("--head-max-norm", type=float, default=10.0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--cosine-lr", action="store_true")
    ap.add_argument("--probe-every", type=int, default=80)
    ap.add_argument("--candidate", choices=["schedule","anchor"], required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    native.load("db_kernels_v2.ptx")
    data = read_data()

    model_arm = "standard" if args.arm == "standard" else "diffusion"
    m = ModelV2(model_arm, args.width, args.hidden, T, args.depth, args.seed).cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    data_rng = random.Random(args.seed + 111)
    noise = torch.Generator().manual_seed(args.seed + 222)
    sg = torch.Generator().manual_seed(args.seed + 333)
    params_list = list(m.parameters())
    params_count = sum(p.numel() for p in params_list)

    schedule_rng = torch.Generator().manual_seed(args.seed+444)
    sigma_bins = [0]*8
    anchored_examples = 0
    def repair_sigma():
        sig = sigma_draw(sg, B)
        i = schedule_index[0]
        schedule_index[0] += 1
        if args.candidate == "schedule" and i % 4 == 0:
            # At every fourth update, cover two consecutive equal-log bins.
            q = torch.rand(B,generator=schedule_rng)
            bins = (torch.arange(B) + (i//4)*B) % 8
            sig = .002*(80/.002)**((bins+q)/8)
        if args.candidate == "anchor" and i % 4 == 0:
            sigma_bins[7] += B
        else:
            for v in sig:
                k = min(7,max(0,int(math.log(float(v)/.002)/math.log(80/.002)*8)))
                sigma_bins[k]+=1
        return sig.cuda()
    schedule_index=[0]
    start = time.perf_counter()
    native.reset()
    probes = []
    eval_s = 0.0
    peak_a = 0
    peak_r = 0
    skipped_steps = 0
    clipped_steps = 0
    best_dev_bpb = float("inf")
    best_dev_step = 0
    best_dev_time = 0.0
    best_state = None
    m.train()

    next_probe = args.probe_seconds
    need(args.wall_target > 0 and args.inclusive_target > args.wall_target and args.probe_seconds > 0, "clock scope")
    steps = args.max_steps
    for step in range(args.max_steps):
        if args.cosine_lr:
            elapsed_now = max(0.0, time.perf_counter() - start - eval_s)
            prog = min(1.0, elapsed_now / max(1e-6, args.wall_target))
            cur_lr = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

        x, y, _ = sample(data["train"], data_rng)
        x, y = x.cuda(), y.cuda()
        opt.zero_grad(set_to_none=True)

        if args.arm == "standard":
            loss = F.cross_entropy(ar_forward(m, x).transpose(1, 2), y, reduction="none").mean()
            loss.backward()
            gate, _, _ = rattle_gpu_clip_and_gate(params_list, max_norm=1.0)
            if gate == 0 or not torch.isfinite(loss):
                skipped_steps += 1
            else:
                if gate == 2:
                    clipped_steps += 1
                opt.step()
        elif args.arm == "loop":
            eps = torch.randn((B, T, m.w), generator=noise).cuda()
            loss = F.cross_entropy(loop_forward(m, x, eps).transpose(1, 2), y, reduction="none").mean()
            loss.backward()
            gate, _, _ = rattle_gpu_clip_and_gate(params_list, max_norm=1.0)
            if gate == 0 or not torch.isfinite(loss):
                skipped_steps += 1
            else:
                if gate == 2:
                    clipped_steps += 1
                opt.step()
        elif args.arm == "diffusion_1pass_stable":
            eps = torch.randn((B, T, m.w), generator=noise).cuda()
            sig = repair_sigma()
            if args.candidate == "anchor" and step % 4 == 0:
                anchored_examples += B
                high = torch.full_like(sig,80.0)
                d = m.denoise(x,torch.zeros_like(eps),high)
                loss = F.cross_entropy(m.head(d).transpose(1,2),y,reduction='none').mean()
            else:
                loss = m.stable_diff_loss(x, y, sig, eps, snr_norm=True)
            loss_val = float(loss.detach())
            if math.isfinite(loss_val):
                loss.backward()
                gate, _, _ = rattle_gpu_clip_and_gate(params_list, max_norm=1.0)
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
            eps = torch.randn((B, T, m.w), generator=noise).cuda()
            sig = repair_sigma()
            if args.candidate == "anchor" and step % 4 == 0:
                anchored_examples += B
                high = torch.full_like(sig,80.0)
                z = torch.zeros_like(eps)
                d1 = m.denoise(x,z,high)
                l1 = .5*F.cross_entropy(m.head(d1).transpose(1,2),y,reduction='none').mean()
                z2 = native.euler(z,d1.detach(),80.0,40.0).detach()
                loss_val = float(l1.detach()); l1.backward(); del d1,l1
                d2=m.denoise(x,z2,torch.full_like(sig,40.0)); l2=.5*F.cross_entropy(m.head(d2).transpose(1,2),y,reduction='none').mean()
                loss_val+=float(l2.detach()); l2.backward(); del d2,l2
            else:
                loss_val = m.detached_twopass_step(x, y, sig, eps, snr_norm=True, step_ratio=0.5)
            gate, _, _ = rattle_gpu_clip_and_gate(params_list, max_norm=1.0)
            if gate == 0 or not math.isfinite(loss_val):
                skipped_steps += 1
            else:
                if gate == 2:
                    clipped_steps += 1
                opt.step()
                clamp_head_norm_(m, args.head_max_norm)

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start - eval_s
        hit_wall = elapsed >= args.wall_target
        hit_inclusive = time.perf_counter() - inclusive_start >= args.inclusive_target
        if elapsed >= next_probe or hit_wall or hit_inclusive or (step + 1 == args.max_steps):
            while elapsed >= next_probe:
                next_probe += args.probe_seconds
            peak_a = max(peak_a, torch.cuda.max_memory_allocated())
            peak_r = max(peak_r, torch.cuda.max_memory_reserved())
            s0 = time.perf_counter()
            dev = evaluate(m, args.arm, data["validation"], 7711, 16, draws=EVAL_DRAWS, tau=1.0)
            eval_s += time.perf_counter() - s0
            dev_bpb = dev["predictive_bpb"]
            head_norm = float(m.head.weight.data.norm().item())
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
        if hit_wall or hit_inclusive:
            steps = step + 1
            break

    torch.cuda.synchronize()
    total_wall = time.perf_counter() - start
    wall = total_wall - eval_s
    gpu_peak_alloc = max(peak_a, torch.cuda.max_memory_allocated())
    gpu_peak_reserved = max(peak_r, torch.cuda.max_memory_reserved())
    counts = native.COUNT.copy()
    tokens = steps * B * T

    final_dev = evaluate(m, args.arm, data["validation"], 7711, 16, draws=EVAL_DRAWS, tau=1.0)
    final_test = None # Pilot never evaluates test.
    final_head_norm = float(m.head.weight.data.norm().item())

    out_path = pathlib.Path(args.out)
    final_ckpt = out_path.with_suffix(".final.pt")
    torch.save({"arm": args.arm, "depth": args.depth, "width": args.width, "hidden": args.hidden, "seed": args.seed, "step": steps, "model": m.state_dict(), "optimizer": opt.state_dict(), "data_rng": data_rng.getstate(), "noise_rng": noise.get_state(), "sigma_rng": sg.get_state()}, final_ckpt)

    rollback_dev, rollback_test, rollback_head_norm = final_dev, final_test, final_head_norm
    best_ckpt = out_path.with_suffix(".best.pt")
    if best_state is not None:
        m.load_state_dict({k: v.cuda() for k, v in best_state.items()})
        rollback_dev = evaluate(m, args.arm, data["validation"], 7711, 16, draws=EVAL_DRAWS, tau=1.0)
        rollback_test = None
        rollback_head_norm = float(m.head.weight.data.norm().item())
        torch.save({"arm": args.arm, "depth": args.depth, "seed": args.seed, "step": best_dev_step, "width": args.width, "hidden": args.hidden, "model": best_state}, best_ckpt)

    result = {
        "arm": args.arm,
        "depth_K": args.depth,
        "seed": args.seed,
        "width": args.width,
        "hidden": args.hidden,
        "parameters": params_count,
        "steps": steps,
        "tokens": tokens,
        "training_wall_s": wall,
        "requested_train_budget_s": args.wall_target,
        "requested_inclusive_stop_s": args.inclusive_target,
        "probe_interval_s": args.probe_seconds,
        "train_budget_completed": wall >= args.wall_target,
        "inclusive_censored": bool(hit_inclusive and not hit_wall),
        "lr": args.lr,
        "cosine_lr": args.cosine_lr,
        "cuda_workspace": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "loop_inclusive_wall_s": total_wall,
        "dev_probe_eval_wall_s": eval_s,
        "setup_eval_checkpoints_inclusive_wall_s": time.perf_counter() - inclusive_start,
        "ms_per_step": 1000.0 * wall / steps,
        "target_bytes_s": tokens / wall,
        "train_cuda_peak_allocated_bytes": gpu_peak_alloc,
        "train_cuda_peak_reserved_bytes": gpu_peak_reserved,
        "skipped_nonfinite_steps": skipped_steps,
        "clipped_steps": clipped_steps,
        "first_observed_target_5p25": next((q for q in probes if q["dev_bpb"] <= 5.25), None),
        "first_observed_target_4p85": next((q for q in probes if q["dev_bpb"] <= 4.85), None),
        "best_dev_bpb": best_dev_bpb,
        "best_dev_step": best_dev_step,
        "best_dev_time_s": best_dev_time,
        "final_head_norm": final_head_norm,
        "rollback_head_norm": rollback_head_norm,
        "final_dev": final_dev,
        "final_test": final_test,
        "rollback_dev": rollback_dev,
        "rollback_test": rollback_test,
        "candidate":args.candidate,
        "sigma_log_bin_counts":sigma_bins,
        "anchored_examples":anchored_examples,
        "test_not_evaluated":True,
        "native_counts": counts,
        "dev_probes": probes,
        "final_ckpt_sha256": hashlib.sha256(final_ckpt.read_bytes()).hexdigest(),
        "best_ckpt_sha256": hashlib.sha256(best_ckpt.read_bytes()).hexdigest() if best_ckpt.exists() else None,
    }
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    hit525 = result["first_observed_target_5p25"]
    hit_s = f"{hit525['training_seconds']:.2f}s@{hit525['step']}" if hit525 else "none"
    print(
        f"K={args.depth} {args.arm:22s} s={args.seed} steps={steps:4d} ({result['ms_per_step']:6.2f}ms) "
        f"peak={gpu_peak_alloc/1e6:5.2f}MB hit5.25={hit_s:11s} "
        f"dev-final={final_dev['predictive_bpb']:.4f} dev-rb={rollback_dev['predictive_bpb']:.4f} "
        f"hnorm={final_head_norm:.2f}"
    )


if __name__ == "__main__":
    main()
