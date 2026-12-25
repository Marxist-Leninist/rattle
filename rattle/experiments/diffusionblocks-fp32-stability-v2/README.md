# Rattle FP32 GPU Proofs, Stability Controls, Detached 2-Pass DiffusionBlocks & Probability Mixture Calibration (K=16)

This experiment extends Scott's Rattle fork with:
1. **Formal IEEE-754 Binary32 (`RattleIeee`-anchored) rounding, overflow, stability-layer, detached 2-pass, and mixture proofs** (`proof/Fp32GpuStabilityBounds.antt` + `proof/gpu_fp32_stability.rt`, `rattle theorem` RC=0, `rattle typing` RC=0, **6/6 adversarial negative mutants rejected** with RC=1).
2. **12 Rattle-emitted Turing `sm_75` PTX GPU kernels** (`code/emit_v2.rt` → `code/db_kernels_v2.ptx`, `14,427` bytes, assembled by `ptxas -arch=sm_75`, qualified on physical NVIDIA GeForce GTX 1650 against CPU FP64 references and our Rattle-proved Higham error bound).
3. **Root-cause diagnosis & fix of the K=16 30-second DiffusionBlocks instability collapse**:
   - **Root cause**: In the baseline K=16 study, applying the MSE EDM loss weight `w(σ) = (σ² + 0.25) / (0.5σ)² = 4 + 1/σ²` (up to `250,004×` at `σ = 0.002`) directly to discrete cross-entropy over-weighted trivial small-`σ` states where `z ≈ codebook[y]` already leaked the target byte. This drove `||head.weight||_2` from `~5.8` up to `26.5` (4.5× higher than BPTT/Standard), causing severe overconfidence on multi-step inference trajectories (`9.55 bpb` at `M=1`) and collapsing 30-second test bpb from `~4.70` to **`6.4846 bpb`** across all three seeds.
   - **Fix**: Rattle-proved bounded inverse-EDM SNR weighting (`w_snr(σ) = 1 / (0.25 * w_edm(σ)) = σ² / (σ² + 0.25) ∈ (0, 1]`, executed via GPU `db_gpu_stable_edm_weight` with `testp.finite.f32`), Rattle GPU finite-check + gradient clipping (`db_gpu_finite_norm_sq` + `db_gpu_scale_clamp`), bounded head L2 norm (`<= 10.0`), cosine LR schedule, and Rattle-proved monotonic validation rollback (`val_rollback_update`).
4. **2nd Improvement Pass: Detached 2-Pass DiffusionBlocks (`O(1)` activation memory, zero BPTT)** + **GPU Multi-Sample Probability Mixture Calibration** (`db_gpu_scaled_log_softmax` + `db_gpu_mix_logprobs`, comparing `M = 1, 4, 8, 16` draws raw vs validation-calibrated temperature `τ*`).

---

## 1. Sustained 30-Second K=16 GPU Benchmark (3 Seeds: 6201, 6202, 6203)

Exact matched protocol on physical **NVIDIA GeForce GTX 1650 (`sm_75`)**, frozen `wikitext-byte-document.v1` splits (`T=32, B=2, K=16, W=32, H=64`, `EVAL_DRAWS=4`, `τ=1.0`, `30.0s` wall budget).

Learning-efficiency index formula: `gain_per_s = (8.0 - final_test_bpb) / training_wall_s`, normalized to best = `100.0`.

| Arm | Seeds | Mean Steps | Peak CUDA Alloc* | First Hit ≤5.25 BPB (↓) | Final 30s Test BPB (↓) | Rollback Test BPB (↓) | Gain/s (↑) | Efficiency Index (↑) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Standard 16L Transformer (baseline) | 3 | 283 | 71.13 MB | 16.84s (step 160) | 4.6413 ± 0.0602 | — | 0.1118 | 100.0 |
| Looped K=16 BPTT (baseline) | 3 | 280 | 72.67 MB | 17.40s (step 160) | 4.7905 ± 0.0159 | — | 0.1068 | 95.6 |
| Param-matched Standard (baseline) | 3 | 274 | 68.87 MB | not reached | 5.8499 ± 0.1400 | — | 0.0716 | 64.1 |
| DiffusionBlocks 1-pass raw EDM (baseline — collapses) | 3 | 1964 | 68.16 MB | 6.37s (step 400) | 6.4846 ± 0.0055 | — | 0.0505 | 45.2 |
| **DiffusionBlocks 1-pass Rattle-Stabilized (v2)** | 3 | 1949 | 18.09 MB | 5.61s (step 320) | 4.7937 ± 0.0162 | 4.7452 ± 0.0106 | 0.1069 | 95.6 |
| **DiffusionBlocks Detached 2-pass Rattle-Stabilized (v2)** | 3 | 897 | 18.25 MB | 13.52s (step 400) | 4.7888 ± 0.0330 | 4.7888 ± 0.0330 | 0.1070 | 95.7 |

*Honest notes*:
- **Peak CUDA Alloc**: Baseline runs reserved a ~50 MB deterministic cuBLAS workspace (`68.16–72.67 MB`; `loop` minus `diffusion` delta = `+4.51 MB` for `K=16` vs `K=1` activations). V2 runs used PyTorch's default workspace (`18.09 MB` for 1-pass vs `18.25 MB` for detached 2-pass — a `+0.16 MB` delta confirming `O(1)` activation memory across passes).
- **Time-to-Quality**: Stabilized 1-pass reached `dev_bpb ≤ 5.25` in **`5.61 s` (step 320)** — **`3.10×` faster** than K=16 BPTT (`17.41 s`, step 160; step multiplier `m = 2.0 ≪ 16`) and **`3.00×` faster** than Standard 16L (`16.84 s`). Detached 2-pass reached `5.25` in **`13.53 s` (step 400)** (`1.29×` faster than BPTT, `2m = 5 < 16` inside our Rattle break-even theorem) and improved monotonically to the very last step on all 3/3 seeds (`4.7888` final bpb, beating BPTT's `4.7905` with zero rollback).
- **Sustained 30s Quality**: Stabilized 1-pass eliminates the `6.4846` collapse (`4.7937` final, `-1.6910 bpb`), and with Rattle monotonic rollback reaches **`4.7452 ± 0.0106 bpb`** (beating K=16 BPTT on 3/3 seeds). Standard 16L (`4.6413`) still leads in absolute 30s quality because it uses 16× more unique block parameters.

---

## 2. Multi-Sample Probability Mixture & Validation-Only Temperature Calibration (GPU PTX v2)

Evaluated on untouched `test.bin` (32 windows = 2,048 target bytes) across `M = 1, 4, 8, 16` denoising draws using Rattle-emitted `db_gpu_scaled_log_softmax` and `db_gpu_mix_logprobs`. Temperature `τ*` is fit strictly on `validation.bin` (`M = 8`) with zero test leakage.

| Checkpoint Group | Mean `||head||` | Mean `τ*` | Raw M=1 BPB | Raw M=4 BPB | Raw M=8 BPB | Raw M=16 BPB | Calibrated M=1 BPB | Calibrated M=16 BPB | Jensen Gain M=16 (BPB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_raw` (3 seeds) | 26.51 | 1.83 | 9.5521 | 6.5996 | 5.8282 | 5.3880 | 6.6228 | 5.0444 | +4.2845 |
| `v2_1pass_final` (3 seeds) | 10.00 | 1.00 | 4.8640 | 4.7940 | 4.7829 | 4.7775 | 4.8640 | 4.7775 | +0.1322 |
| `v2_1pass_rollback` (3 seeds) | 9.97 | 1.00 | 4.7622 | 4.7460 | 4.7446 | 4.7436 | 4.7622 | 4.7436 | +0.0342 |
| `v2_2pass_final` (3 seeds) | 9.12 | 0.83 | 4.8002 | 4.7893 | 4.7884 | 4.7877 | 4.7723 | 4.7554 | +0.0220 |

---

## 3. Physical `sm_75` PTX Qualification & Rattle Formal Proof Receipts

- **GPU**: NVIDIA GeForce GTX 1650 (`sm_75`)
- **PTX v2 SHA-256**: `491f5bf165b86fc026f16b411d1105de2f4134842ea1ba19a03cb5a5d78ef839` (`14427` bytes, 12 kernels)
- **`ptxas -arch=sm_75` CUBIN SHA-256**: `193be50fb2ac17d4c7e259563e171532452eb80aeb9c262e7512256a3869d7e6`
- **Matmul FP32 Higham Ratio** (`db_gpu_fwd/dx/dw` max error / Rattle-proved `2·n·u·|A||B|`): `0.05549` (`< 1.0`, strictly inside proved envelope; max abs err `0.000173`)
- **Hardware Guards**: Ascending Euler (`t > s`) rejected in PTX hardware (`true`); `db_gpu_finite_norm_sq` caught `4/4` injected NaN/Inf/square-overflow faults; `db_gpu_stable_edm_weight` capped `250,004×` (`σ=0.002`) cleanly to `w_cap`; `db_gpu_mix_logprobs` max error vs FP64 = `1.31e-06`, simplex sum error = `2.05e-07`.

See `receipts/PROOF-SCOPE.md`, `receipts/PROOF_SHA256SUMS.txt`, `receipts/PTX_SHA256SUMS.txt`, and `results/RANKING_SUMMARY.json` for complete raw per-seed metrics, negative-mutant rejections, and explicit scope boundaries.
