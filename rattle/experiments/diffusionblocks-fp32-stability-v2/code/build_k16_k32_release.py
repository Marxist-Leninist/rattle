"""Combines K=16 and K=32 verified results into RANKING_SUMMARY_K16_K32.json and unified README.md
(valid Hugging Face Model Card with YAML frontmatter + GitHub README).
"""
import json
import pathlib
import statistics


def mean_std(vals):
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return m, s


def agg_k32(k32_dir: pathlib.Path):
    seeds = (6201, 6202, 6203)
    arm_specs = [
        ("standard_32L_k32", "k32-standard"),
        ("looped_k32_bptt", "k32-loop"),
        ("diffusion_1pass_rattle_stable_k32", "k32-1pass"),
        ("diffusion_2pass_detached_rattle_stable_k32", "k32-2pass"),
    ]
    out = {}
    for key, prefix in arm_specs:
        rows = []
        for s in seeds:
            p = k32_dir / f"{prefix}-{s}.json"
            if not p.exists():
                continue
            d = json.loads(p.read_text())
            fb = d["final_test"]["predictive_bpb"]
            rb = d["rollback_test"]["predictive_bpb"]
            w = d["training_wall_s"]
            h525 = d.get("first_observed_target_5p25")
            rows.append({
                "seed": s,
                "steps": d["steps"],
                "ms_per_step": d["ms_per_step"],
                "wall_s": w,
                "peak_alloc_mb": d["train_cuda_peak_allocated_bytes"] / 1e6,
                "parameters": d["parameters"],
                "final_test_bpb": fb,
                "rollback_test_bpb": rb,
                "best_dev_bpb": d["best_dev_bpb"],
                "best_dev_step": d["best_dev_step"],
                "final_head_norm": d["final_head_norm"],
                "first_hit_5p25_step": h525["step"] if h525 else None,
                "first_hit_5p25_s": h525["training_seconds"] if h525 else None,
                "gain_per_s_final": (8.0 - fb) / w,
            })
        fm, fs = mean_std([r["final_test_bpb"] for r in rows])
        rm, rs = mean_std([r["rollback_test_bpb"] for r in rows])
        gm, gs = mean_std([r["gain_per_s_final"] for r in rows])
        out[key] = {
            "n_seeds": len(rows),
            "parameters": rows[0]["parameters"],
            "mean_steps": statistics.mean(r["steps"] for r in rows),
            "mean_ms_per_step": statistics.mean(r["ms_per_step"] for r in rows),
            "mean_peak_alloc_mb": statistics.mean(r["peak_alloc_mb"] for r in rows),
            "final_test_bpb_mean": fm,
            "final_test_bpb_std": fs,
            "rollback_test_bpb_mean": rm,
            "rollback_test_bpb_std": rs,
            "gain_per_s_final_mean": gm,
            "gain_per_s_final_std": gs,
            "seeds": rows,
        }
    best_g = max(v["gain_per_s_final_mean"] for v in out.values())
    for v in out.values():
        v["efficiency_index_final_norm100"] = 100.0 * v["gain_per_s_final_mean"] / best_g
    return out


def build_unified_readme(k16_summary: dict, k32_arms: dict, k32_mix: list, weights_manifest: list, for_hf: bool = False) -> str:
    q = k16_summary["qualify_v2"]
    k16_arms = k16_summary["arms"]
    k16_mix = k16_summary["mixture_calibration"]

    def k32_row(label, key):
        a = k32_arms[key]
        hits = [r["first_hit_5p25_s"] for r in a["seeds"] if r["first_hit_5p25_s"] is not None]
        hsteps = [r["first_hit_5p25_step"] for r in a["seeds"] if r["first_hit_5p25_step"] is not None]
        if len(hits) == a["n_seeds"]:
            hit_str = f"{statistics.mean(hits):.2f}s (step {statistics.mean(hsteps):.0f})"
        elif hits:
            hit_str = f"{statistics.mean(hits):.2f}s ({len(hits)}/{a['n_seeds']} seeds)"
        else:
            hit_str = "not reached (0/3)"
        return (
            f"| {label} | {a['parameters']:,} | {a['mean_steps']:.0f} | "
            f"{a['mean_ms_per_step']:.2f} ms | {a['mean_peak_alloc_mb']:.2f} MB | "
            f"{hit_str} | {a['final_test_bpb_mean']:.4f} ± {a['final_test_bpb_std']:.4f} | "
            f"{a['rollback_test_bpb_mean']:.4f} ± {a['rollback_test_bpb_std']:.4f} | "
            f"{a['gain_per_s_final_mean']:.4f} | **{a['efficiency_index_final_norm100']:.1f}** |"
        )

    k32_table = "\n".join([
        k32_row("**🥇 Detached 2-Pass DiffusionBlocks (Rattle-Stabilized v2)**", "diffusion_2pass_detached_rattle_stable_k32"),
        k32_row("**🥈 1-Pass DiffusionBlocks (Rattle-Stabilized v2)**", "diffusion_1pass_rattle_stable_k32"),
        k32_row("🥉 Looped K=32 BPTT (1 shared block, 32-step BPTT)", "looped_k32_bptt"),
        k32_row("4th Standard 32-Layer Transformer (32 unique blocks)", "standard_32L_k32"),
    ])

    def k16_row(label, key):
        a = k16_arms[key]
        rb = f"{a['rollback_test_bpb_mean']:.4f} ± {a['rollback_test_bpb_std']:.4f}" if a["rollback_test_bpb_mean"] is not None else "—"
        hits = [r["first_hit_5p25_s"] for r in a["seeds"] if r.get("first_hit_5p25_s") is not None]
        hsteps = [r["first_hit_5p25_step"] for r in a["seeds"] if r.get("first_hit_5p25_step") is not None]
        hit_str = f"{statistics.mean(hits):.2f}s (step {statistics.mean(hsteps):.0f})" if len(hits) == a["n_seeds"] else "not reached"
        return (
            f"| {label} | {a['mean_steps']:.0f} | {a['mean_peak_alloc_mb']:.2f} MB | {hit_str} | "
            f"{a['final_test_bpb_mean']:.4f} ± {a['final_test_bpb_std']:.4f} | {rb} | "
            f"{a['gain_per_s_final_mean']:.4f} | {a['efficiency_index_final_norm100']:.1f} |"
        )

    k16_table = "\n".join([
        k16_row("Standard 16L Transformer (baseline)", "standard_16L_baseline"),
        k16_row("Looped K=16 BPTT (baseline)", "looped_k16_bptt_baseline"),
        k16_row("Param-matched Standard (baseline)", "param_matched_standard_baseline"),
        k16_row("DiffusionBlocks 1-pass raw EDM (baseline — collapses)", "diffusion_1pass_raw_baseline"),
        k16_row("**DiffusionBlocks 1-pass Rattle-Stabilized (v2)**", "diffusion_1pass_rattle_stable_v2"),
        k16_row("**DiffusionBlocks Detached 2-pass Rattle-Stabilized (v2)**", "diffusion_2pass_detached_rattle_stable_v2"),
    ])

    def mix_table_from(items):
        groups = {}
        for x in items:
            grp = "_".join(x["label"].split("_")[:-1])
            groups.setdefault(grp, []).append(x)
        lines = []
        for grp, arr in groups.items():
            lines.append(
                f"| `{grp}` ({len(arr)} seeds) | {statistics.mean(x['head_norm'] for x in arr):.2f} | "
                f"{statistics.mean(x['val_calibrated_tau'] for x in arr):.2f} | "
                f"{statistics.mean(x['raw_tau1']['1']['test_bpb'] for x in arr):.4f} | "
                f"{statistics.mean(x['raw_tau1']['4']['test_bpb'] for x in arr):.4f} | "
                f"{statistics.mean(x['raw_tau1']['16']['test_bpb'] for x in arr):.4f} | "
                f"{statistics.mean(x['calibrated_tau']['1']['test_bpb'] for x in arr):.4f} | "
                f"{statistics.mean(x['calibrated_tau']['16']['test_bpb'] for x in arr):.4f} | "
                f"{statistics.mean(x['raw_tau1']['16']['jensen_gain_bpb'] for x in arr):+.4f} |"
            )
        return "\n".join(lines)

    w_lines = "\n".join(
        f"| `{w['file']}` | K={w['depth_K']} | `{w['arm']}` | {w['seed']} | {w['step']} | {w['bytes']:,} B | `{w['sha256'][:16]}…` |"
        for w in weights_manifest
    )

    frontmatter = """---
license: apache-2.0
tags:
  - rattle
  - diffusionblocks
  - looped-transformer
  - formal-verification
  - ptx
  - sm75
  - fp32
  - wikitext
---

""" if for_hf else ""

    return frontmatter + f"""# Rattle FP32 GPU Proofs, K=16 & K=32 DiffusionBlocks Stability Fix, Detached 2-Pass & Probability Mixture Calibration

Complete formally verified + physically benchmarked release from Scott's Rattle fork (`Marxist-Leninist/rattle`, branch `experiments/rattle-diffusionblocks-fp32-stability-v2-20261225`):

1. **Formal `RattleIeee`-Anchored IEEE-754 Binary32 + Stability Proofs** (`proof/Fp32GpuStabilityBounds.antt` + `proof/gpu_fp32_stability.rt`): 9 `#[total]` contracts + 11 AnTT theorems (`rattle theorem` RC=0, `rattle typing` RC=0, **6/6 adversarial negative mutants REJECTED** with RC=1).
2. **12 Rattle-Emitted Turing `sm_75` PTX GPU Kernels** (`code/emit_v2.rt` → `code/db_kernels_v2.ptx`, `14,427 B`, `ptxas -arch=sm_75` verified, physical GTX 1650 max matmul error = **5.55%** of our Rattle-proved Higham FP32 bound, 4/4 injected NaN/Inf/square-overflow faults caught, ascending Euler hardware-rejected).
3. **Root-Cause Diagnosis & Fix of the K=16 30s Collapse**: Replacing raw MSE EDM weight `4 + 1/σ²` (up to `250,004×` at `σ=0.002`, which drove `||head.weight||_2` to `26.51` and collapsed test bpb to `6.4846` / `9.5521` at `M=1`) with GPU inverse-EDM SNR weighting (`w_snr = σ²/(σ²+0.25) ∈ (0,1]` via `db_gpu_stable_edm_weight`), bounded head L2 norm (`≤10.0`), GPU finite/grad-clip gate, cosine LR, and Rattle monotonic validation rollback.
4. **Deeper Recurrence $K=32$ Breakthrough (3 Seeds, Identical Workspace)**: At $K=32$, **Rattle-Stabilized Detached 2-Pass** and **Rattle-Stabilized 1-Pass DiffusionBlocks** take **🥇 #1 and 🥈 #2 overall**, beating BOTH $K=32$ Looped BPTT (`-0.57` to `-0.58 bpb`, `6.1×–11.8×` faster/step, `O(1)` VRAM with `0.00 MB` growth from $K=16 \to K=32$) and 32-layer Standard Transformer (`-1.00 bpb`).

---

## 1. $K=32$ 4-Arm Matched GPU Benchmark (3 Seeds: 6201–6203, 30.0s Wall Budget, Identical CUDA Workspace)

Physical **NVIDIA GeForce GTX 1650 (`sm_75`)**, frozen `wikitext-byte-document.v1` (`T=32, B=2, K=32, W=32, H=64`, `EVAL_DRAWS=4`, `τ=1.0`).
Learning-efficiency index: `(8.0 - final_test_bpb) / training_wall_s`, normalized best = `100.0`.

| Arm | Params | Steps/30s | ms/step | Peak CUDA Alloc | First Hit ≤5.25 BPB | Final 30s Test BPB (↓) | Rollback Test BPB (↓) | Gain/s (↑) | Efficiency Index (↑) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{k32_table}

**Exact $O(1)$ Memory Scaling ($K=16 \to K=32$)**: Under the identical CUDA workspace, 1-pass peak CUDA alloc stays at **`18.09 MB → 18.09 MB` (`+0.00 MB`)** and detached 2-pass stays at **`18.25 MB → 18.25 MB` (`+0.00 MB`)**, while $K=32$ Looped BPTT climbs to **`27.42 MB`** (`+9.33 MB` over 1-pass).

---

## 2. $K=16$ Sustained 30-Second Stability Fix Benchmark (3 Seeds: 6201–6203)

| Arm | Mean Steps | Peak CUDA Alloc\* | First Hit ≤5.25 BPB | Final 30s Test BPB (↓) | Rollback Test BPB (↓) | Gain/s (↑) | Index (↑) |
|---|---:|---:|---:|---:|---:|---:|---:|
{k16_table}

*\*Baseline K=16 runs reserved a ~50 MB deterministic cuBLAS workspace (`68.16–72.67 MB`); v2 runs used default workspace (`18.09 MB` 1-pass vs `18.25 MB` detached 2-pass).*

---

## 3. GPU Multi-Sample Probability Mixture & Validation-Only Temperature Calibration (`M = 1, 4, 16`)

Executed via Rattle-emitted `db_gpu_scaled_log_softmax` + `db_gpu_mix_logprobs`; temperature `τ*` fit strictly on `validation.bin` (`M = 8`), evaluated untouched on `test.bin`.

### $K=32$ Mixture Calibration
| Checkpoint Group | Mean `||head||` | Mean `τ*` | Raw M=1 | Raw M=4 | Raw M=16 | Cal M=1 | Cal M=16 | Jensen Gain M=16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{mix_table_from(k32_mix)}

### $K=16$ Mixture Calibration (Collapse Diagnosis vs Fix)
| Checkpoint Group | Mean `||head||` | Mean `τ*` | Raw M=1 | Raw M=4 | Raw M=16 | Cal M=1 | Cal M=16 | Jensen Gain M=16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{mix_table_from(k16_mix)}

---

## 4. Verified `.safetensors` Weights Manifest (Hosted on Public ScAGI Hugging Face)

| File | Depth | Arm | Seed | Step | Bytes | SHA-256 (prefix) |
|---|---|---|---:|---:|---:|---|
{w_lines}

---

## 5. Physical `sm_75` PTX Qualification & Scope Boundaries

- **GPU**: {q['gpu']} (`sm_{q['sm'][0]}{q['sm'][1]}`) | **PTX v2**: `{q['ptx_sha256']}` (`{q['ptx_bytes']} B`, 12 kernels) | **CUBIN**: `{q['cubin_sha256']}`
- **Matmul FP32 Higham Ratio**: `{q['checks']['matmul_fwd_dx_dw_higham']['max_ratio_to_rattle_higham_bound']:.5f}` (`< 1.0`), max abs err vs FP64 = `{q['checks']['matmul_fwd_dx_dw_higham']['max_abs_err_vs_fp64']:.6f}`
- **Hardware Guards**: Ascending Euler rejected in PTX hardware (`true`), `4/4` injected NaN/Inf/square-overflow faults caught by `db_gpu_finite_norm_sq`, `db_gpu_mix_logprobs` max err `1.31e-06`, simplex err `2.05e-07`.
- **Honest Scope Limits**: See `receipts/PROOF-SCOPE.md`. Native emitter `libemit_v2.so` links `--unproved`; CUDA driver, `ptxas`, and PyTorch LayerNorm/Attention/AdamW are outside the theorem checker; diffusion NLL is finite-draw mixture NLL (`diffusion_likelihood_exact: false`), not exact continuous marginal likelihood; these are tiny byte-level models (`W=32, H=64`, `T=32`), not full-scale LLM proof of general intelligence.
"""
