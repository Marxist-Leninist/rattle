#!/usr/bin/env python3
"""
Rattle Safe-Calibration Study (v3) for K=32 and K=16 DiffusionBlocks.
Fixes the 16-window coarse-grid overfitting on k32_2pass_final via:
  1. 16x larger split validation strictly inside validation.bin:
     128 Val-Fit windows + 128 Val-Confirm windows = 256 windows (8,192 bytes, disjoint).
  2. Fine continuous temperature optimization via golden-section search in log-tau space
     using Rattle PTX v2 GPU kernels (db_gpu_scaled_log_softmax + db_gpu_mix_logprobs)
     with formally bounded tile sizes (draws * chunk_w * T <= 16384, <= 131072 elts).
  3. Formally proved Rattle Safe-Calibration Gate (`rattle_safe_temp_gate`):
     admits tau_cand ONLY IF n_fit>=128, n_confirm>=128, tau in [0.50, 4.00],
     fit_gain >= 0.002 bpb, cnf_gain >= 0.002 bpb, AND paired LCB (cnf_gain >= 2.0 * cnf_se).
     Otherwise safely falls back to tau = 1.00.
  4. Evaluated head-to-head on untouched test.bin across BOTH:
     - Exact original 32-window test split (seed 8821, M=1,4,8,16) for direct apples-to-apples
     - Expanded 128-window untouched test split (seed 9917, M=1,4,8,16) for tight SEs.
"""
import json
import math
import pathlib
import random
import time
import torch
import native_v2 as native
from model_v2 import ModelV2
from train_v2 import read_data, sample, T, B

OLD_TAU_GRID = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0)
FINE_INIT_GRID = (0.60, 0.72, 0.82, 0.88, 0.92, 0.96, 1.00, 1.04, 1.10, 1.20, 1.40, 1.70, 2.10, 2.60)
DRAW_COUNTS = (1, 4, 8, 16)

# Gate hyperparameters matching formally proved Rattle contract `rattle_safe_temp_gate`
MIN_N_FIT = 128
MIN_N_CONFIRM = 128
TAU_MIN_Q16 = 32768     # 0.50
TAU_MAX_Q16 = 262144    # 4.00
EPS_UBPB = 2000         # 0.002000 bpb minimum practical improvement
Z_Q8 = 512              # 2.00 * SE (97.7% one-sided paired LCB)


def rattle_safe_temp_gate(n_fit: int, n_confirm: int, tau_q16: int,
                          fit_gain_ubpb: int, cnf_gain_ubpb: int, cnf_se_ubpb: int,
                          z_q8: int = Z_Q8, eps_ubpb: int = EPS_UBPB) -> int:
    """Exact Python mirror of formally proved #[total] Rattle contract `rattle_safe_temp_gate`."""
    if n_fit < MIN_N_FIT or n_confirm < MIN_N_CONFIRM:
        return 0
    if tau_q16 < TAU_MIN_Q16 or tau_q16 > TAU_MAX_Q16:
        return 0
    if fit_gain_ubpb < eps_ubpb:
        return 0
    if cnf_gain_ubpb < eps_ubpb:
        return 0
    if cnf_gain_ubpb * 256 < z_q8 * cnf_se_ubpb:
        return 0
    return 1


def collect_draw_logits(m, split, seed, windows, max_draws=16):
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
    secs = time.perf_counter() - t0
    logits_stack = torch.stack([torch.cat(chunks, dim=0) for chunks in all_logits], dim=0).contiguous()
    y_all = torch.cat(all_y, dim=0).contiguous()
    return logits_stack, y_all, secs


def score_mixture_per_window_gpu(logits_stack, y_all, draws, tau):
    """
    Evaluate M-draw mixture per-window bpb [NW] + summary stats via Rattle PTX v2 kernels,
    strictly respecting `rows <= 16384` and `elts <= 131072` tile bounds (chunk_w=8).
    """
    sub = logits_stack[:draws]  # [M, NW, T, 256]
    M, NW, TT, V = sub.shape
    chunk_w = 8  # M<=16, chunk_w=8, T=32 => rows = M*8*32 <= 4096 <= 16384; mix chunk_w*32*256 = 65536 <= 131072
    assert M * chunk_w * TT <= 16384
    assert chunk_w * TT * V <= 131072

    mix_chunks = []
    single_nll_sum = torch.zeros(M, dtype=torch.float64, device="cuda")
    for off in range(0, NW, chunk_w):
        part = sub[:, off : off + chunk_w].contiguous()
        y_part = y_all[off : off + chunk_w]
        lp_part = native.scaled_log_softmax(part, tau=float(tau))
        y_exp = y_part[None, ..., None].expand(M, -1, -1, -1)
        single_nll_sum += (-lp_part.gather(-1, y_exp)).double().sum(dim=(1, 2, 3))
        if M == 1:
            mix_chunks.append(lp_part[0])
        else:
            mix_chunks.append(native.mix_logprobs(lp_part))
    mix_lp = torch.cat(mix_chunks, dim=0)
    torch.cuda.synchronize()

    per_win_bpb = (-mix_lp.gather(-1, y_all[..., None]).squeeze(-1)).float().mean(dim=1) / math.log(2)
    mix_bpb = float(per_win_bpb.mean().item())
    top1 = float((mix_lp.argmax(-1) == y_all).float().mean().item())
    single_bpbs = (single_nll_sum / (NW * TT * math.log(2))).cpu()
    mean_single_bpb = float(single_bpbs.mean().item())
    best_single_bpb = float(single_bpbs.min().item())
    return per_win_bpb.detach().cpu(), {
        "draws": draws,
        "tau": round(float(tau), 4),
        "test_bpb": mix_bpb,
        "test_top1": top1,
        "mean_single_draw_bpb": mean_single_bpb,
        "best_single_draw_bpb": best_single_bpb,
        "jensen_gain_bpb": mean_single_bpb - mix_bpb,
    }


def optimize_tau_continuous(fit_logits, fit_y, draws=8):
    """Coarse bracket on FINE_INIT_GRID + golden-section refinement in log(tau) space."""
    cache = {}
    def eval_tau(tau):
        key = round(float(tau), 5)
        if key not in cache:
            pw, info = score_mixture_per_window_gpu(fit_logits, fit_y, draws, key)
            cache[key] = (info["test_bpb"], pw)
        return cache[key][0]

    grid_vals = [(t, eval_tau(t)) for t in FINE_INIT_GRID]
    best_i = min(range(len(grid_vals)), key=lambda i: grid_vals[i][1])
    lo = math.log(FINE_INIT_GRID[max(0, best_i - 1)])
    hi = math.log(FINE_INIT_GRID[min(len(FINE_INIT_GRID) - 1, best_i + 1)])

    phi = (math.sqrt(5.0) - 1.0) / 2.0
    x1 = hi - phi * (hi - lo)
    x2 = lo + phi * (hi - lo)
    f1 = eval_tau(math.exp(x1))
    f2 = eval_tau(math.exp(x2))
    for _ in range(10):
        if f1 < f2:
            hi = x2; x2 = x1; f2 = f1
            x1 = hi - phi * (hi - lo)
            f1 = eval_tau(math.exp(x1))
        else:
            lo = x1; x1 = x2; f1 = f2
            x2 = lo + phi * (hi - lo)
            f2 = eval_tau(math.exp(x2))
    best_log = x1 if f1 < f2 else x2
    best_tau = round(math.exp(best_log), 4)
    best_bpb = eval_tau(best_tau)
    ref_bpb = eval_tau(1.0)
    return best_tau, best_bpb, ref_bpb


def eval_one_checkpoint(label, ckpt_path, depth_default, data):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    k_val = int(ck.get("depth", depth_default))
    m = ModelV2("diffusion", 32, 64, T, k_val, int(ck.get("seed", 6201))).cuda()
    m.load_state_dict({k: v.cuda() for k, v in ck["model"].items()})
    head_norm = float(m.head.weight.data.norm().item())

    t0 = time.perf_counter()
    # 1. Collect 256 strictly disjoint validation windows (first 16 match old naive protocol!)
    val_lg, val_y, val_secs = collect_draw_logits(m, data["validation"], 7711, 256, max_draws=8)

    # 1a. Reproduce OLD naive 16-window coarse-grid calibration (for exact apples-to-apples comparison)
    old_best_tau, old_best_bpb = 1.0, float("inf")
    for tau in OLD_TAU_GRID:
        _, sc = score_mixture_per_window_gpu(val_lg[:, :16], val_y[:16], 8, tau)
        if sc["test_bpb"] < old_best_bpb:
            old_best_bpb = sc["test_bpb"]; old_best_tau = tau

    # 1b. NEW Rattle Safe-Calibration: 128 Val-Fit + 128 disjoint Val-Confirm
    fit_lg, fit_y = val_lg[:, :128], val_y[:128]
    cnf_lg, cnf_y = val_lg[:, 128:256], val_y[128:256]

    tau_cand, fit_bpb_cand, fit_bpb_ref = optimize_tau_continuous(fit_lg, fit_y, draws=8)
    cnf_pw_ref, cnf_info_ref = score_mixture_per_window_gpu(cnf_lg, cnf_y, 8, 1.0)
    cnf_pw_cand, cnf_info_cand = score_mixture_per_window_gpu(cnf_lg, cnf_y, 8, tau_cand)

    diff = cnf_pw_ref - cnf_pw_cand  # positive = cand improves over tau=1.0
    cnf_gain = float(diff.mean().item())
    cnf_se = float(diff.std(unbiased=True).item()) / math.sqrt(len(diff))
    t_stat = cnf_gain / cnf_se if cnf_se > 1e-12 else 0.0
    fit_gain = float(fit_bpb_ref - fit_bpb_cand)

    tau_q16 = int(round(tau_cand * 65536))
    fit_gain_ubpb = int(round(max(0.0, fit_gain) * 1_000_000)) if fit_gain >= 0 else -1
    cnf_gain_ubpb = int(round(cnf_gain * 1_000_000))
    cnf_se_ubpb = int(math.ceil(cnf_se * 1_000_000))
    gate_admit = rattle_safe_temp_gate(128, 128, tau_q16, fit_gain_ubpb, cnf_gain_ubpb, cnf_se_ubpb)
    safe_tau = tau_cand if gate_admit == 1 else 1.0

    # 2a. Untouched Original 32-window Test Split (exact seed 8821 matching v2!)
    test32_lg, test32_y, _ = collect_draw_logits(m, data["test"], 8821, 32, max_draws=16)
    res_test32 = {"raw": {}, "old_naive": {}, "rattle_safe": {}, "continuous_ungated": {}}
    for dr in DRAW_COUNTS:
        _, res_test32["raw"][str(dr)] = score_mixture_per_window_gpu(test32_lg, test32_y, dr, 1.0)
        _, res_test32["old_naive"][str(dr)] = score_mixture_per_window_gpu(test32_lg, test32_y, dr, old_best_tau)
        _, res_test32["rattle_safe"][str(dr)] = score_mixture_per_window_gpu(test32_lg, test32_y, dr, safe_tau)
        _, res_test32["continuous_ungated"][str(dr)] = score_mixture_per_window_gpu(test32_lg, test32_y, dr, tau_cand)

    # 2b. Expanded 128-window Untouched Test Split (seed 9917, 4x larger test precision!)
    test128_lg, test128_y, _ = collect_draw_logits(m, data["test"], 9917, 128, max_draws=16)
    pw_raw128, info_raw128 = score_mixture_per_window_gpu(test128_lg, test128_y, 16, 1.0)
    pw_old128, info_old128 = score_mixture_per_window_gpu(test128_lg, test128_y, 16, old_best_tau)
    pw_safe128, info_safe128 = score_mixture_per_window_gpu(test128_lg, test128_y, 16, safe_tau)
    pw_ung128, info_ung128 = score_mixture_per_window_gpu(test128_lg, test128_y, 16, tau_cand)
    info_raw128["se_bpb"] = round(float(pw_raw128.std(unbiased=True).item()) / math.sqrt(128), 5)
    info_old128["se_bpb"] = round(float(pw_old128.std(unbiased=True).item()) / math.sqrt(128), 5)
    info_safe128["se_bpb"] = round(float(pw_safe128.std(unbiased=True).item()) / math.sqrt(128), 5)
    info_ung128["se_bpb"] = round(float(pw_ung128.std(unbiased=True).item()) / math.sqrt(128), 5)

    dt = round(time.perf_counter() - t0, 1)
    print(
        f"{label:26s} ({dt:4.1f}s) | hnorm={head_norm:5.2f} | old_tau={old_best_tau:4.2f} -> cand={tau_cand:5.3f} "
        f"(cnf={cnf_gain:+.5f}±{cnf_se:.5f} t={t_stat:+.2f} gate={gate_admit}) => safe={safe_tau:5.3f} | "
        f"T32[raw={res_test32['raw']['16']['test_bpb']:.4f} old={res_test32['old_naive']['16']['test_bpb']:.4f} safe={res_test32['rattle_safe']['16']['test_bpb']:.4f}] | "
        f"T128[raw={info_raw128['test_bpb']:.4f} old={info_old128['test_bpb']:.4f} safe={info_safe128['test_bpb']:.4f}]",
        flush=True,
    )
    return {
        "label": label,
        "checkpoint": str(ckpt_path),
        "depth_K": k_val,
        "head_norm": round(head_norm, 4),
        "old_naive_tau": old_best_tau,
        "continuous_cand_tau": tau_cand,
        "fit_gain_bpb": round(fit_gain, 6),
        "confirm_gain_bpb": round(cnf_gain, 6),
        "confirm_se_bpb": round(cnf_se, 6),
        "confirm_t_stat": round(t_stat, 3),
        "rattle_gate_inputs": {
            "n_fit": 128, "n_confirm": 128, "tau_q16": tau_q16,
            "fit_gain_ubpb": fit_gain_ubpb, "cnf_gain_ubpb": cnf_gain_ubpb,
            "cnf_se_ubpb": cnf_se_ubpb, "z_q8": Z_Q8, "eps_ubpb": EPS_UBPB,
        },
        "rattle_gate_admit": gate_admit,
        "rattle_safe_tau": safe_tau,
        "test32_m16": {k: res_test32[k]["16"] for k in res_test32},
        "test32_all_draws": res_test32,
        "test128_m16": {
            "raw": info_raw128, "old_naive": info_old128,
            "rattle_safe": info_safe128, "continuous_ungated": info_ung128,
        },
    }


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    native.load("db_kernels_v2.ptx")
    data = read_data()

    # Discover all 12 target checkpoints (6 K=32 + 6 K=16 including severely miscalibrated baseline_raw!)
    targets = [
        ("k32_2pass_final_6201", "results_k32/k32-2pass-6201.final.pt", 32),
        ("k32_2pass_final_6202", "results_k32/k32-2pass-6202.final.pt", 32),
        ("k32_2pass_final_6203", "results_k32/k32-2pass-6203.final.pt", 32),
        ("k32_1pass_rollback_6201", "results_k32/k32-1pass-6201.best.pt", 32),
        ("k32_1pass_rollback_6202", "results_k32/k32-1pass-6202.best.pt", 32),
        ("k32_1pass_rollback_6203", "results_k32/k32-1pass-6203.best.pt", 32),
    ]
    # Add K=16 checkpoints if present on disk
    k16_cands = [
        ("k16_v2_2pass_final_6201", "results/v2-2pass-6201.final.pt", 16),
        ("k16_v2_2pass_final_6202", "results/v2-2pass-6202.final.pt", 16),
        ("k16_v2_2pass_final_6203", "results/v2-2pass-6203.final.pt", 16),
        ("k16_baseline_raw_6201", "/workspace/rattle-dblock-k16-20261225/results/k16-diffusion-6201.final.pt", 16),
        ("k16_baseline_raw_6202", "/workspace/rattle-dblock-k16-20261225/results/k16-diffusion-6202.final.pt", 16),
        ("k16_baseline_raw_6203", "/workspace/rattle-dblock-k16-20261225/results/k16-diffusion-6203.final.pt", 16),
    ]
    # Fallback search for K=16 paths if slightly different
    base_k16_dirs = [pathlib.Path("results"), pathlib.Path("results_v2"), pathlib.Path("/workspace/dot-rattle-looped.KcN4fR/results")]
    for lbl, p, d in k16_cands:
        if pathlib.Path(p).exists():
            targets.append((lbl, p, d))
        else:
            fname = pathlib.Path(p).name
            for bd in base_k16_dirs:
                if (bd / fname).exists():
                    targets.append((lbl, str(bd / fname), d))
                    break

    print(f"Running Rattle Safe-Calibration v3 across {len(targets)} checkpoints...", flush=True)
    out = []
    for lbl, p, d in targets:
        out.append(eval_one_checkpoint(lbl, p, d, data))

    # Group summaries
    groups = {}
    for r in out:
        g = r["label"].rsplit("_", 1)[0]
        groups.setdefault(g, []).append(r)

    summary = {}
    print("\n=== GROUP SUMMARY (3-Seed Means, M=16) ===", flush=True)
    for g, rows in groups.items():
        def mean_of(fn): return round(sum(fn(x) for x in rows) / len(rows), 4)
        n_reg_old_32 = sum(1 for x in rows if x["test32_m16"]["old_naive"]["test_bpb"] > x["test32_m16"]["raw"]["test_bpb"] + 1e-6)
        n_reg_safe_32 = sum(1 for x in rows if x["test32_m16"]["rattle_safe"]["test_bpb"] > x["test32_m16"]["raw"]["test_bpb"] + 1e-6)
        n_reg_old_128 = sum(1 for x in rows if x["test128_m16"]["old_naive"]["test_bpb"] > x["test128_m16"]["raw"]["test_bpb"] + 1e-6)
        n_reg_safe_128 = sum(1 for x in rows if x["test128_m16"]["rattle_safe"]["test_bpb"] > x["test128_m16"]["raw"]["test_bpb"] + 1e-6)
        summary[g] = {
            "n_seeds": len(rows),
            "mean_old_tau": mean_of(lambda x: x["old_naive_tau"]),
            "mean_cand_tau": mean_of(lambda x: x["continuous_cand_tau"]),
            "mean_safe_tau": mean_of(lambda x: x["rattle_safe_tau"]),
            "gate_admits": f"{sum(x['rattle_gate_admit'] for x in rows)}/{len(rows)}",
            "test32_raw_m16": mean_of(lambda x: x["test32_m16"]["raw"]["test_bpb"]),
            "test32_old_naive_m16": mean_of(lambda x: x["test32_m16"]["old_naive"]["test_bpb"]),
            "test32_rattle_safe_m16": mean_of(lambda x: x["test32_m16"]["rattle_safe"]["test_bpb"]),
            "test32_cont_ungated_m16": mean_of(lambda x: x["test32_m16"]["continuous_ungated"]["test_bpb"]),
            "test32_regressions_old": n_reg_old_32,
            "test32_regressions_safe": n_reg_safe_32,
            "test128_raw_m16": mean_of(lambda x: x["test128_m16"]["raw"]["test_bpb"]),
            "test128_old_naive_m16": mean_of(lambda x: x["test128_m16"]["old_naive"]["test_bpb"]),
            "test128_rattle_safe_m16": mean_of(lambda x: x["test128_m16"]["rattle_safe"]["test_bpb"]),
            "test128_cont_ungated_m16": mean_of(lambda x: x["test128_m16"]["continuous_ungated"]["test_bpb"]),
            "test128_regressions_old": n_reg_old_128,
            "test128_regressions_safe": n_reg_safe_128,
        }
        print(f"  {g:22s}: {json.dumps(summary[g])}", flush=True)

    out_p = pathlib.Path("results_k32/safe_calibration_v3_report.json")
    out_p.write_text(json.dumps({"gate_params": {"min_n_fit": MIN_N_FIT, "min_n_confirm": MIN_N_CONFIRM, "tau_min_q16": TAU_MIN_Q16, "tau_max_q16": TAU_MAX_Q16, "eps_ubpb": EPS_UBPB, "z_q8": Z_Q8}, "group_summary": summary, "per_checkpoint": out}, indent=2) + "\n")
    print("SAFE_CALIBRATION_V3_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
