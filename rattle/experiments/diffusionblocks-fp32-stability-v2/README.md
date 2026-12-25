# Rattle FP32 GPU Proofs, K=16 & K=32 DiffusionBlocks Stability Fix, Detached 2-Pass & Probability Mixture Calibration

Complete formally verified + physically benchmarked release from Scott's Rattle fork (`Marxist-Leninist/rattle`, branch `experiments/rattle-diffusionblocks-fp32-stability-v2-20261225`):

1. **Formal `RattleIeee`-Anchored IEEE-754 Binary32 + Stability Proofs** (`proof/Fp32GpuStabilityBounds.antt` + `proof/gpu_fp32_stability.rt`): 9 `#[total]` contracts + 11 AnTT theorems (`rattle theorem` RC=0, `rattle typing` RC=0, **6/6 adversarial negative mutants REJECTED** with RC=1).
2. **12 Rattle-Emitted Turing `sm_75` PTX GPU Kernels** (`code/emit_v2.rt` → `code/db_kernels_v2.ptx`, `14,427 B`, `ptxas -arch=sm_75` verified, physical GTX 1650 max matmul error = **5.55%** of our Rattle-proved Higham FP32 bound, 4/4 injected NaN/Inf/square-overflow faults caught, ascending Euler hardware-rejected).
3. **Root-Cause Diagnosis & Fix of the K=16 30s Collapse**: Replacing raw MSE EDM weight `4 + 1/σ²` (up to `250,004×` at `σ=0.002`, which drove `||head.weight||_2` to `26.51` and collapsed test bpb to `6.4846` / `9.5521` at `M=1`) with GPU inverse-EDM SNR weighting (`w_snr = σ²/(σ²+0.25) ∈ (0,1]` via `db_gpu_stable_edm_weight`), bounded head L2 norm (`≤10.0`), GPU finite/grad-clip gate, cosine LR, and Rattle monotonic validation rollback.
4. **Deeper Recurrence $K=32$ Breakthrough (3 Seeds, Identical Workspace)**: At $K=32$, **Rattle-Stabilized Detached 2-Pass** and **Rattle-Stabilized 1-Pass DiffusionBlocks** take **🥇 #1 and 🥈 #2 overall**, beating BOTH $K=32$ Looped BPTT (`-0.57` to `-0.58 bpb`, `6.1×–11.8×` faster/step, `O(1)` VRAM with `0.00 MB` growth from $K=16 	o K=32$) and 32-layer Standard Transformer (`-1.00 bpb`).

---

## 1. $K=32$ 4-Arm Matched GPU Benchmark (3 Seeds: 6201–6203, 30.0s Wall Budget, Identical CUDA Workspace)

Physical **NVIDIA GeForce GTX 1650 (`sm_75`)**, frozen `wikitext-byte-document.v1` (`T=32, B=2, K=32, W=32, H=64`, `EVAL_DRAWS=4`, `τ=1.0`).
Learning-efficiency index: `(8.0 - final_test_bpb) / training_wall_s`, normalized best = `100.0`.

| Arm | Params | Steps/30s | ms/step | Peak CUDA Alloc | First Hit ≤5.25 BPB | Final 30s Test BPB (↓) | Rollback Test BPB (↓) | Gain/s (↑) | Efficiency Index (↑) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **🥇 Detached 2-Pass DiffusionBlocks (Rattle-Stabilized v2)** | 25,792 | 920 | 32.64 ms | 18.25 MB | 13.33s (step 400) | 4.7630 ± 0.0071 | 4.7619 ± 0.0089 | 0.1079 | **100.0** |
| **🥈 1-Pass DiffusionBlocks (Rattle-Stabilized v2)** | 25,792 | 1786 | 16.81 ms | 18.09 MB | 5.58s (step 320) | 4.8156 ± 0.0160 | 4.7469 ± 0.0136 | 0.1061 | **98.4** |
| 🥉 Looped K=32 BPTT (1 shared block, 32-step BPTT) | 25,792 | 151 | 198.83 ms | 27.42 MB | 30.06s (2/3 seeds) | 5.3295 ± 0.0160 | 5.3295 ± 0.0160 | 0.0888 | **82.3** |
| 4th Standard 32-Layer Transformer (32 unique blocks) | 283,712 | 116 | 259.37 ms | 24.62 MB | not reached (0/3) | 5.7597 ± 0.0469 | 5.7597 ± 0.0469 | 0.0743 | **68.9** |

**Exact $O(1)$ Memory Scaling ($K=16 	o K=32$)**: Under the identical CUDA workspace, 1-pass peak CUDA alloc stays at **`18.09 MB → 18.09 MB` (`+0.00 MB`)** and detached 2-pass stays at **`18.25 MB → 18.25 MB` (`+0.00 MB`)**, while $K=32$ Looped BPTT climbs to **`27.42 MB`** (`+9.33 MB` over 1-pass).

---

## 2. $K=16$ Sustained 30-Second Stability Fix Benchmark (3 Seeds: 6201–6203)

| Arm | Mean Steps | Peak CUDA Alloc\* | First Hit ≤5.25 BPB | Final 30s Test BPB (↓) | Rollback Test BPB (↓) | Gain/s (↑) | Index (↑) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Standard 16L Transformer (baseline) | 283 | 71.13 MB | 16.84s (step 160) | 4.6413 ± 0.0602 | — | 0.1118 | 100.0 |
| Looped K=16 BPTT (baseline) | 280 | 72.67 MB | 17.40s (step 160) | 4.7905 ± 0.0159 | — | 0.1068 | 95.6 |
| Param-matched Standard (baseline) | 274 | 68.87 MB | not reached | 5.8499 ± 0.1400 | — | 0.0716 | 64.1 |
| DiffusionBlocks 1-pass raw EDM (baseline — collapses) | 1964 | 68.16 MB | 6.37s (step 400) | 6.4846 ± 0.0055 | — | 0.0505 | 45.2 |
| **DiffusionBlocks 1-pass Rattle-Stabilized (v2)** | 1949 | 18.09 MB | 5.61s (step 320) | 4.7937 ± 0.0162 | 4.7452 ± 0.0106 | 0.1069 | 95.6 |
| **DiffusionBlocks Detached 2-pass Rattle-Stabilized (v2)** | 897 | 18.25 MB | 13.52s (step 400) | 4.7888 ± 0.0330 | 4.7888 ± 0.0330 | 0.1070 | 95.7 |

*\*Baseline K=16 runs reserved a ~50 MB deterministic cuBLAS workspace (`68.16–72.67 MB`); v2 runs used default workspace (`18.09 MB` 1-pass vs `18.25 MB` detached 2-pass).*

---

## 3. GPU Multi-Sample Probability Mixture & Validation-Only Temperature Calibration (`M = 1, 4, 16`)

Executed via Rattle-emitted `db_gpu_scaled_log_softmax` + `db_gpu_mix_logprobs`; temperature `τ*` fit strictly on `validation.bin` (`M = 8`), evaluated untouched on `test.bin`.

### $K=32$ Mixture Calibration
| Checkpoint Group | Mean `||head||` | Mean `τ*` | Raw M=1 | Raw M=4 | Raw M=16 | Cal M=1 | Cal M=16 | Jensen Gain M=16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `k32_1pass_final` (3 seeds) | 10.00 | 1.17 | 4.8893 | 4.8169 | 4.7999 | 4.8455 | 4.7783 | +0.1359 |
| `k32_1pass_rollback` (3 seeds) | 9.88 | 1.00 | 4.7657 | 4.7477 | 4.7450 | 4.7657 | 4.7450 | +0.0375 |
| `k32_2pass_final` (3 seeds) | 9.26 | 0.83 | 4.7767 | 4.7635 | 4.7615 | 4.8029 | 4.7805 | +0.0269 |

### $K=16$ Mixture Calibration (Collapse Diagnosis vs Fix)
| Checkpoint Group | Mean `||head||` | Mean `τ*` | Raw M=1 | Raw M=4 | Raw M=16 | Cal M=1 | Cal M=16 | Jensen Gain M=16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_raw` (3 seeds) | 26.51 | 1.83 | 9.5521 | 6.5996 | 5.3880 | 6.6228 | 5.0444 | +4.2845 |
| `v2_1pass_final` (3 seeds) | 10.00 | 1.00 | 4.8640 | 4.7940 | 4.7775 | 4.8640 | 4.7775 | +0.1322 |
| `v2_1pass_rollback` (3 seeds) | 9.97 | 1.00 | 4.7622 | 4.7460 | 4.7436 | 4.7622 | 4.7436 | +0.0342 |
| `v2_2pass_final` (3 seeds) | 9.12 | 0.83 | 4.8002 | 4.7893 | 4.7877 | 4.7723 | 4.7554 | +0.0220 |

---

## 4. Verified `.safetensors` Weights Manifest (Hosted on Public ScAGI Hugging Face)

| File | Depth | Arm | Seed | Step | Bytes | SHA-256 (prefix) |
|---|---|---|---:|---:|---:|---|
| `k16_v2_1pass_rollback_s6201.safetensors` | K=16 | `diffusion_1pass_stable` | 6201 | 640 | 142,632 B | `e94c4d86569d897f…` |
| `k16_v2_1pass_rollback_s6202.safetensors` | K=16 | `diffusion_1pass_stable` | 6202 | 560 | 142,632 B | `3f7f2417efa9c8a6…` |
| `k16_v2_1pass_rollback_s6203.safetensors` | K=16 | `diffusion_1pass_stable` | 6203 | 560 | 142,632 B | `0fccd726d8229bad…` |
| `k16_v2_2pass_final_s6201.safetensors` | K=16 | `diffusion_2pass_stable` | 6201 | 887 | 142,632 B | `a723c398aca68e3e…` |
| `k16_v2_2pass_final_s6202.safetensors` | K=16 | `diffusion_2pass_stable` | 6202 | 948 | 142,632 B | `539e2ea4559d7798…` |
| `k16_v2_2pass_final_s6203.safetensors` | K=16 | `diffusion_2pass_stable` | 6203 | 855 | 142,632 B | `6d46189f030d1ae9…` |
| `k32_standard_s6201.safetensors` | K=32 | `standard` | 6201 | 116 | 1,194,952 B | `f5927d3461e393cc…` |
| `k32_loop_bptt_s6201.safetensors` | K=32 | `loop` | 6201 | 151 | 142,616 B | `b9fcf3549c733a4e…` |
| `k32_v2_1pass_rollback_s6201.safetensors` | K=32 | `diffusion_1pass_stable` | 6201 | 560 | 142,632 B | `e2b4c6626cac538b…` |
| `k32_v2_1pass_rollback_s6202.safetensors` | K=32 | `diffusion_1pass_stable` | 6202 | 560 | 142,632 B | `aa7ce3d093f52aff…` |
| `k32_v2_1pass_rollback_s6203.safetensors` | K=32 | `diffusion_1pass_stable` | 6203 | 560 | 142,632 B | `b704ec3742fa5da3…` |
| `k32_v2_2pass_final_s6201.safetensors` | K=32 | `diffusion_2pass_stable` | 6201 | 907 | 142,632 B | `5733e034548ac5b4…` |
| `k32_v2_2pass_final_s6202.safetensors` | K=32 | `diffusion_2pass_stable` | 6202 | 960 | 142,632 B | `92dc25086ca1512b…` |
| `k32_v2_2pass_final_s6203.safetensors` | K=32 | `diffusion_2pass_stable` | 6203 | 894 | 142,632 B | `70257a3f82119175…` |

---

## 5. Physical `sm_75` PTX Qualification & Scope Boundaries

- **GPU**: NVIDIA GeForce GTX 1650 (`sm_75`) | **PTX v2**: `491f5bf165b86fc026f16b411d1105de2f4134842ea1ba19a03cb5a5d78ef839` (`14427 B`, 12 kernels) | **CUBIN**: `193be50fb2ac17d4c7e259563e171532452eb80aeb9c262e7512256a3869d7e6`
- **Matmul FP32 Higham Ratio**: `0.05549` (`< 1.0`), max abs err vs FP64 = `0.000173`
- **Hardware Guards**: Ascending Euler rejected in PTX hardware (`true`), `4/4` injected NaN/Inf/square-overflow faults caught by `db_gpu_finite_norm_sq`, `db_gpu_mix_logprobs` max err `1.31e-06`, simplex err `2.05e-07`.
- **Honest Scope Limits**: See `receipts/PROOF-SCOPE.md`. Native emitter `libemit_v2.so` links `--unproved`; CUDA driver, `ptxas`, and PyTorch LayerNorm/Attention/AdamW are outside the theorem checker; diffusion NLL is finite-draw mixture NLL (`diffusion_likelihood_exact: false`), not exact continuous marginal likelihood; these are tiny byte-level models (`W=32, H=64`, `T=32`), not full-scale LLM proof of general intelligence.

---

## v2.1 Update — Rattle Safe-Calibration Gate & Native `k32_2pass` Head-Norm Fix (Zero Regressions Across 12/12 Checkpoints)

### Root Cause of the Original `k32_2pass_final` Calibration Overfit
In v2, `eval_mixture_v2.py` searched a coarse `0.25`-step grid (`0.50, 0.75, 1.00, ...`) on only **`16` validation windows (`512` bytes)** with zero significance guard — causing seed `6201` to jump from `1.00 -> 0.75` for a `0.000167 bpb` noise wiggle (`+0.0387 bpb` regression on test) and regressing `k32_2pass_final` overall (`4.7615 -> 4.7805`).

### Two Complementary Fixes (Both Verified on Untouched `test.bin`)
1. **Formally Proved Rattle Safe-Calibration Gate (`proofs/safe_calib/` — ZERO `--unproved`):**
   - `SafeTempCalibBounds.antt` + `safe_temp_calib.rt` + `Lib.antt` proved through `rattle theorem RC=0`, `rattle typing RC=0`, unconditional zero-`--unproved` `rattle verdict RC=0` (`safe_temp_calib.elf` `RC=0`), and **`6/6` targeted adversarial negative mutants rejected (`RC=1`)**.
   - Requires `128 Val-Fit + 128 disjoint Val-Confirm` windows (`16x` larger validation set strictly inside `validation.bin`), continuous golden-section optimization in `log tau` using Rattle PTX v2 GPU kernels (`db_gpu_scaled_log_softmax` + `db_gpu_mix_logprobs` under formally proved `rows <= 16384` tile bounds), practical gain floor `>= 0.002 bpb`, out-of-fold confirm agreement, and paired **`2.0`-SE lower confidence bound (`t >= 2.0`)** before departing from `tau = 1.00`.
2. **Causal Training-Side Native Calibration Fix (`k32_2pass_headcal`):**
   - Across all 6 original `K=32` checkpoints, `||head|| / tau* ~= 10.0` (`6201`: `8.89 / 0.870 = 10.22`, `6203`: `9.04 / 0.846 = 10.69`, `6202`: `9.84 / 1.000 = 9.84`), because 2-pass takes half as many steps in 30s (`~900` vs `~1,950` for 1-pass).
   - Giving `head.weight` a `1.5x` LR multiplier under the **exact same 30.0s wall clock and Rattle `||head|| <= 10.0` cap** (`17.41 MB` peak alloc) brings all `3/3` seeds to `||head|| = 10.000` natively, achieves **native `tau* = 1.000` calibration on `3/3` seeds (`gate = 0/3`)**, and improves raw `tau = 1.0` test BPB directly (`4.7615 -> 4.7531` T32, `4.7016 -> 4.6914` T128).

### 12-Checkpoint Head-to-Head Results (3-Seed Means, `M=16`, Untouched `test.bin`)

| Group (3 seeds each) | Mean `||head||` | Old 16-win `tau` | Rattle Safe `tau*` (Admits) | T32 Raw `M=16` | T32 Old Naive | **T32 Rattle Safe** | T128 Raw `M=16` | T128 Old Naive | **T128 Rattle Safe** | Regressions (Old -> Safe) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`k32_2pass_final`** | 9.26 | 0.833 | **0.905** (2/3) | 4.7615 | 4.7805 *(+0.0190)* | **4.7469** *(-0.0146)* | 4.7016 | 4.7079 *(+0.0063)* | **4.6807** *(-0.0209)* | 2/3 -> **0/3** |
| **`k32_1pass_rollback`** | 9.88 | 1.000 | **1.000** (0/3) | 4.7450 | 4.7450 | **4.7450** *(ungated 4.7455)* | 4.6828 | 4.6828 | **4.6828** | 0/3 -> **0/3** |
| **`k32_2pass_headcal` (1.5x head LR)** | **10.00** | 1.000 | **1.000** (0/3 native!) | **4.7531** | 4.7531 | **4.7531** | **4.6914** | 4.6914 | **4.6914** | 0/3 -> **0/3** |
| **`k16_v2_2pass_final`** | 9.12 | 0.833 | **0.863** (2/3) | 4.7877 | 4.7554 | **4.7460** *(-0.0417)* | 4.7315 | 4.6874 | **4.6806** *(-0.0509)* | 0/3 -> **0/3** |

* **Honest Scope Limits:** Rattle formally proves the integer Q16/micro-bpb safe-calibration gate, unit fallback, convex shrinkage box preservation, and GPU tile bounds (`unproved_flag_used: false`); continuous golden-section search, PyTorch/CUDA kernels, and statistical distribution assumptions (`t >= 2.0` normality) remain outside the formal theorem checker.
