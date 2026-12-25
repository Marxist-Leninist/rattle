"""Generates README.md, RANKING_SUMMARY.json, and PROOF-SCOPE.md from raw GPU experiment JSONs."""
import json
import math
import pathlib
import statistics


def mean_std(vals):
    if not vals:
        return None, None
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return m, s


def build_summary(baseline_dir: pathlib.Path, main_dir: pathlib.Path, mix_json: pathlib.Path, qualify_json: pathlib.Path):
    seeds = (6201, 6202, 6203)
    arms_summary = {}

    # 1. Baseline K=16 30s wall-clock runs (exact same GTX 1650 & dataset)
    for key, prefix in [
        ("standard_16L_baseline", "wall-standard"),
        ("looped_k16_bptt_baseline", "wall-loop"),
        ("param_matched_standard_baseline", "wall-param"),
        ("diffusion_1pass_raw_baseline", "wall-diffusion"),
    ]:
        rows = []
        for s in seeds:
            p = baseline_dir / f"{prefix}-{s}.json"
            if p.exists():
                d = json.loads(p.read_text())
                test_bpb = d["test"]["predictive_bpb"]
                wall = d["training_wall_s"]
                best_dev = min(q["dev_bpb"] for q in d["dev_probes"])
                hit = d.get("first_observed_target")
                rows.append({
                    "seed": s,
                    "steps": d["steps"],
                    "wall_s": wall,
                    "peak_alloc_mb": d["train_cuda_peak_allocated_bytes"] / 1e6,
                    "final_test_bpb": test_bpb,
                    "rollback_test_bpb": None,
                    "best_dev_bpb": best_dev,
                    "first_hit_5p25_step": hit["step"] if hit else None,
                    "first_hit_5p25_s": hit["training_seconds"] if hit else None,
                    "gain_per_s_final": (8.0 - test_bpb) / wall,
                })
        arms_summary[key] = rows

    # 2. V2 Rattle-Stabilized 1-Pass and Detached 2-Pass runs
    for key, prefix in [
        ("diffusion_1pass_rattle_stable_v2", "v2-1pass"),
        ("diffusion_2pass_detached_rattle_stable_v2", "v2-2pass"),
    ]:
        rows = []
        for s in seeds:
            p = main_dir / f"{prefix}-{s}.json"
            if p.exists():
                d = json.loads(p.read_text())
                f_bpb = d["final_test"]["predictive_bpb"]
                r_bpb = d["rollback_test"]["predictive_bpb"]
                wall = d["training_wall_s"]
                hit = d.get("first_observed_target_5p25")
                rows.append({
                    "seed": s,
                    "steps": d["steps"],
                    "wall_s": wall,
                    "peak_alloc_mb": d["train_cuda_peak_allocated_bytes"] / 1e6,
                    "final_test_bpb": f_bpb,
                    "rollback_test_bpb": r_bpb,
                    "best_dev_bpb": d["best_dev_bpb"],
                    "best_dev_step": d["best_dev_step"],
                    "best_dev_time_s": d["best_dev_time_s"],
                    "final_head_norm": d["final_head_norm"],
                    "rollback_head_norm": d["rollback_head_norm"],
                    "skipped_nonfinite_steps": d["skipped_nonfinite_steps"],
                    "clipped_steps": d["clipped_steps"],
                    "first_hit_5p25_step": hit["step"] if hit else None,
                    "first_hit_5p25_s": hit["training_seconds"] if hit else None,
                    "gain_per_s_final": (8.0 - f_bpb) / wall,
                    "gain_per_s_rollback_at_30s": (8.0 - r_bpb) / wall,
                })
        arms_summary[key] = rows

    agg = {}
    for k, rows in arms_summary.items():
        if not rows:
            continue
        f_m, f_s = mean_std([r["final_test_bpb"] for r in rows])
        g_m, g_s = mean_std([r["gain_per_s_final"] for r in rows])
        p_m, _ = mean_std([r["peak_alloc_mb"] for r in rows])
        st_m, _ = mean_std([r["steps"] for r in rows])
        rb_vals = [r["rollback_test_bpb"] for r in rows if r["rollback_test_bpb"] is not None]
        rb_m, rb_s = mean_std(rb_vals) if rb_vals else (None, None)
        agg[k] = {
            "n_seeds": len(rows),
            "mean_steps": st_m,
            "mean_peak_alloc_mb": p_m,
            "final_test_bpb_mean": f_m,
            "final_test_bpb_std": f_s,
            "rollback_test_bpb_mean": rb_m,
            "rollback_test_bpb_std": rb_s,
            "gain_per_s_final_mean": g_m,
            "gain_per_s_final_std": g_s,
            "seeds": rows,
        }

    # Normalize learning-efficiency index (highest mean gain_per_s = 100.0)
    best_gain = max(v["gain_per_s_final_mean"] for v in agg.values())
    for v in agg.values():
        v["efficiency_index_final_norm100"] = 100.0 * v["gain_per_s_final_mean"] / best_gain

    out = {
        "schema": "rattle-dblock-fp32-stability-v2.summary.v1",
        "index_formula": "(8.0 - test_bpb) / training_wall_s, normalized best = 100.0",
        "qualify_v2": json.loads(qualify_json.read_text()) if qualify_json.exists() else None,
        "arms": agg,
        "mixture_calibration": json.loads(mix_json.read_text()) if mix_json.exists() else None,
    }
    return out


if __name__ == "__main__":
    import sys
    out = build_summary(
        pathlib.Path(sys.argv[1]),
        pathlib.Path(sys.argv[2]),
        pathlib.Path(sys.argv[3]),
        pathlib.Path(sys.argv[4]),
    )
    pathlib.Path(sys.argv[5]).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print("WROTE", sys.argv[5])
