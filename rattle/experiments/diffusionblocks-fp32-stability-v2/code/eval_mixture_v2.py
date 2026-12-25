"""Rattle PTX v2 Multi-Sample Probability Mixture & Validation-Calibrated Temperature Study.
Uses Rattle-emitted GPU PTX kernels db_gpu_scaled_log_softmax and db_gpu_mix_logprobs
to compare single-mode ODE (M=1) vs multi-sample mixtures (M=4, 8, 16), both raw (tau=1.0)
and validation-calibrated (tau* fit strictly on validation.bin, evaluated untouched on test.bin).
"""
import argparse
import json
import math
import pathlib
import random
import time
import torch
import native_v2 as native
from model_v2 import ModelV2
from train_v2 import read_data, sample, T, B, K

TAU_GRID = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0)
DRAW_COUNTS = (1, 4, 8, 16)


def collect_draw_logits(m, split, seed, windows, max_draws=16):
    """Collect [max_draws, windows, T, 256] logits + [windows, T] targets once per checkpoint."""
    d = random.Random(seed)
    ng = torch.Generator().manual_seed(seed + 900)
    m.eval()
    t0 = time.perf_counter()
    all_logits = [[] for _ in range(max_draws)]
    all_y = []
    with torch.no_grad():
        for _ in range(windows // B):
            x, y, _ = sample(split, d)
            x = x.cuda()
            all_y.append(y.cuda())
            for di in range(max_draws):
                eps = torch.randn((B, T, m.w), generator=ng).cuda()
                all_logits[di].append(m.sample_logits(x, eps, m.k))
    torch.cuda.synchronize()
    secs_max = time.perf_counter() - t0
    logits_stack = torch.stack([torch.cat(chunks, dim=0) for chunks in all_logits], dim=0).contiguous()
    y_all = torch.cat(all_y, dim=0).contiguous()
    return logits_stack, y_all, secs_max


def score_mixture_gpu(logits_stack, y_all, draws, tau):
    """Evaluate M-draw mixture NLL/bpb/top1 + mean single-draw bpb via Rattle PTX kernels."""
    sub = logits_stack[:draws].contiguous()  # [M, N_win, T, 256]
    M, NW, TT, V = sub.shape
    lp_all = native.scaled_log_softmax(sub, tau=tau)  # [M, NW, T, 256]
    # Compute mean single-draw NLL across the M draws (Jensen upper bound)
    y_exp = y_all[None, ..., None].expand(M, -1, -1, -1)
    single_nlls = (-lp_all.gather(-1, y_exp)).mean(dim=(1, 2, 3))
    mean_single_bpb = float(single_nlls.mean().item()) / math.log(2)
    best_single_bpb = float(single_nlls.min().item()) / math.log(2)

    # Chunk over windows if NW*T*V > 131072 (here 32*32*256 = 262144 > 131072, so chunk in batches of 8 windows = 65536 elts!)
    mix_chunks = []
    chunk_w = 8
    for off in range(0, NW, chunk_w):
        part = lp_all[:, off : off + chunk_w].contiguous()
        if M == 1:
            mix_chunks.append(part[0])
        else:
            mix_chunks.append(native.mix_logprobs(part))
    mix_lp = torch.cat(mix_chunks, dim=0)
    torch.cuda.synchronize()
    mix_nll = float((-mix_lp.gather(-1, y_all[..., None])).mean().item())
    mix_bpb = mix_nll / math.log(2)
    top1 = float((mix_lp.argmax(-1) == y_all).float().mean().item())
    return {
        "draws": draws,
        "tau": tau,
        "test_bpb": mix_bpb,
        "test_top1": top1,
        "mean_single_draw_bpb": mean_single_bpb,
        "best_single_draw_bpb": best_single_bpb,
        "jensen_gain_bpb": mean_single_bpb - mix_bpb,
    }


def eval_checkpoint(ckpt_path, label, data, depth=K):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    k_val = int(ck.get("depth", depth))
    m = ModelV2("diffusion", 32, 64, T, k_val, int(ck.get("seed", 6201))).cuda()
    m.load_state_dict({k: v.cuda() for k, v in ck["model"].items()})
    head_norm = float(m.head.weight.data.norm().item())

    # 1. Validation-only temperature selection (strictly zero test leakage)
    dev_logits, dev_y, dev_secs = collect_draw_logits(m, data["validation"], 7711, 16, max_draws=8)
    tau_dev_scores = {}
    best_tau = 1.0
    best_dev_bpb = float("inf")
    for tau in TAU_GRID:
        sc = score_mixture_gpu(dev_logits, dev_y, draws=8, tau=tau)
        tau_dev_scores[str(tau)] = sc["test_bpb"]
        if sc["test_bpb"] < best_dev_bpb:
            best_dev_bpb = sc["test_bpb"]
            best_tau = tau

    # 2. Untouched held-out Test evaluation across M = 1, 4, 8, 16 at tau=1.0 and tau=best_tau
    test_logits, test_y, test_secs_16 = collect_draw_logits(m, data["test"], 8821, 32, max_draws=16)
    raw_by_m = {}
    cal_by_m = {}
    for draws in DRAW_COUNTS:
        raw_by_m[str(draws)] = score_mixture_gpu(test_logits, test_y, draws=draws, tau=1.0)
        cal_by_m[str(draws)] = score_mixture_gpu(test_logits, test_y, draws=draws, tau=best_tau)

    return {
        "label": label,
        "checkpoint": str(ckpt_path),
        "depth_K": k_val,
        "step": int(ck.get("step", -1)),
        "head_norm": head_norm,
        "val_calibrated_tau": best_tau,
        "val_dev_bpb_at_tau1_m8": tau_dev_scores["1.0"],
        "val_dev_bpb_at_best_tau_m8": best_dev_bpb,
        "test_collect_16draws_s": test_secs_16,
        "raw_tau1": raw_by_m,
        "calibrated_tau": cal_by_m,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, help="JSON list of {label, path}")
    ap.add_argument("--depth", type=int, default=K)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    native.load("db_kernels_v2.ptx")
    data = read_data()

    items = json.loads(pathlib.Path(args.manifest).read_text())
    results = []
    for it in items:
        r = eval_checkpoint(it["path"], it["label"], data, depth=args.depth)
        results.append(r)
        print(
            f"{r['label']:32s} hnorm={r['head_norm']:5.2f} tau*={r['val_calibrated_tau']:4.2f} "
            f"raw[M1={r['raw_tau1']['1']['test_bpb']:.4f} M4={r['raw_tau1']['4']['test_bpb']:.4f} M16={r['raw_tau1']['16']['test_bpb']:.4f}] "
            f"cal[M1={r['calibrated_tau']['1']['test_bpb']:.4f} M16={r['calibrated_tau']['16']['test_bpb']:.4f}] "
            f"jensen16={r['raw_tau1']['16']['jensen_gain_bpb']:+.4f}"
        )

    pathlib.Path(args.out).write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
