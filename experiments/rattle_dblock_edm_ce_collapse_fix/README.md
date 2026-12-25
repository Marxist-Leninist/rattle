# Formal Root-Cause Proof & Resolution of DiffusionBlocks Discrete-CE EDM Collapse (K=16 & K=32)

This experiment formally proves the root cause of the **DiffusionBlocks K=16 discrete cross-entropy EDM collapse** (`w(sigma) = (sigma^2 + 0.25)/(0.5*sigma)^2 = 4 + 1/sigma^2` up to `250,004x` at `sigma = 0.002`, `||head.weight||_2 -> 26.51+`, extreme single-draw `M=1` overconfidence), verifies **5 new Turing `sm_75` FP32 PTX kernels** emitted by a `rattle verdict` binary (zero `--unproved`), and isolates every causal factor in a **39-run controlled multi-seed GPU ablation** across K=16 (8 arms x 3 seeds) and K=32 (5 arms x 3 seeds) on real Turing `sm_75` hardware (NVIDIA GeForce GTX 1660 SUPER).

---

## 1. Key Discovery: A Two-Stage Root Cause (Why Weighting Fixes Alone Are Not Enough)

1. **Stage 1 — Exact `c_out^2` Cancellation Dichotomy (Formalized in `proof/proofs/EdmDiscreteCeCollapse.antt`):**
   - For squared-error (**MSE**) loss `w_edm(sigma) * ||d - c_y||^2`, the EDM weight `w_edm = 1 / c_out^2 = (sigma^2 + sigma_d^2) / (sigma^2 * sigma_d^2)` **identically cancels** `c_out^2 = O(sigma^2)` (`thm_mse_edm_exact_cout_cancellation`), keeping gradients `O(1)` at every `sigma`.
   - For **discrete cross-entropy** `w(sigma) * CE(W d, y)` with an unconstrained linear head `W`, `dCE/dW = (p - e_y) d^T` carries **zero powers of `c_out`**. Multiplying by `w_edm` therefore amplifies small-`sigma` head gradients by **`250,004x`** at `sigma = 0.002` (`> 50,000x` vs `sigma = 1.0`, `> 62,498x` vs `sigma = 80.0`; `thm_mse_edm_weight_ratio_vs_unit_gt_50000x`, `thm_mse_edm_weight_ratio_vs_max_gt_62498x`) right where the EDM skip connection `c_skip(0.002) = 250,000 / 250,004 > 99.998%` (`thm_cskip_small_sigma_leakage_gt_99998pct`) passes `codebook[y]` straight into `d = c_skip * z + c_out * f`.

2. **Stage 2 — Unconstrained Softmax Head-Norm Runaway (Exposed by Controlled 2x2 Ablation):**
   - Even after completely eliminating the `250,004x` weight blowup via **Inverse-EDM** `w_inv = sigma^2 / (sigma^2 + 0.25)` (`> 3.9e9x` relative ratio reversal) **or even hard-zeroing all updates with `c_skip > 0.50`**, an unconstrained linear head still drifts to **`||W||_2 = 25.0–27.2`** over ~4,200 steps and collapses single-draw `M=1` test loss to **`7.47–8.66 bpb`** (`overconfidence gap = +0.46 to +0.53`).
   - **Proved Architectural Resolution:** Replacing the unconstrained linear head with a **Cosine-Normalized Spherical Output Head** `logit_c(z) = g * clamp(<z, W_c> / (||z||_eps * ||W_c||_eps), -1, 1)` (proved unconditionally by general `W`-dimensional Cauchy-Schwarz `thm_cauchy_schwarz_w_dim`, algebraic scaling invariance `thm_cosine_head_scale_invariance`, and worst-case `M=1` NLL ceiling `ln(V) + 2*g_max` in `thm_cosine_head_m1_nll_ceiling`) combined with **Leakage-Gated Inverse-EDM** (`c_skip <= 0.50`) and **O(1)-VRAM Detached 2-Pass training** completely eliminates both head-norm runaway and multi-step Euler overconfidence.

---

## 2. Formal Verification Receipts (AnTT + Unconditional `rattle verdict`)

| Component | Compiler Pipeline | Key Proofs / Scope | SHA-256 Receipt |
|---|---|---|---|
| **Core Formal Proof** (`proof/src/main.rt` + `proof/proofs/EdmDiscreteCeCollapse.antt` + `Lib.antt`) | `rattle theorem` (RC=0) -> `rattle typing` (RC=0) -> **unconditional `rattle verdict`** (RC=0, **ZERO `--unproved`**, **ZERO FFI axioms**), native exec RC=0 | 28 AnTT theorems & lemmas anchored to `RattleIeee.Float`/`Bits` (incl. general `W`-dim Cauchy-Schwarz & scale invariance over `List N`); 14 `#[total]` Rattle functions; 3 AnTT proof-hook discharges | `.theorem`: `2b7ad2f2825a…`<br>`.typing`: `9e5b358a997f…`<br>`edm_ce_verdict`: `01afa3d028b9…` (79,064 B) |
| **Fail-Closed Mutant Suite** (`proof/run_mutants.py`) | 10 targeted adversarial mutations against `rattle theorem` | **10/10 rejected (RC=1, zero `.theorem` emitted)** covering weight blowup, blowup detector, `c_skip` swap, unbounded `w_inv`, uncapped Min-SNR, bypassed leakage gate, unclamped cosine scale, `M=1` ceiling, 2D Lagrange sign, and FP32 exponent overflow | `receipts/mutants_summary.json` |
| **Rattle-Verdict PTX v3 Emitter** (`ptx/emit_v3_verdict.rt` -> `ptx/db_kernels_v3.ptx`) | `rattle theorem` -> `rattle typing` -> **`rattle verdict`** (RC=0, **ZERO `--unproved`**, single `putchar` stdout axiom) | Emits 5 Turing `sm_75` FP32 kernels (6,049 B, bit-exact): `db_gpu_inv_edm_weight`, `db_gpu_leakage_gated_snr_weight`, `db_gpu_min_snr_weight`, `db_gpu_cosine_head_logits`, `db_gpu_edm_mse_row_loss`; `ptxas -arch=sm_75` compiles with 0 stack frame, 0 register spills (14–28 regs) | `emit_v3_verdict`: `f763c0cc89cb…`<br>`db_kernels_v3.ptx`: `31f5e13fe25f…`<br>`db_kernels_v3.cubin`: `fa7e376057eb…` |
| **Turing `sm_75` Hardware Qualification** (`receipts/qualify_v3_report.json`) | Live execution on NVIDIA GeForce GTX 1660 SUPER vs FP64 CPU oracle | `inv_edm` err `2.44e-8`, `leakage_gated` err `2.44e-8` (100% leaking states zeroed), `min_snr` err `1.19e-8`, `cosine_head` err `9.15e-7`, **1000x weight scale invariance err `1.43e-6`**, `edm_mse_row_loss` err `4.13e-6`, `all_pass = true` | `receipts/qualify_v3_report.json` |

---

## 3. Controlled Multi-Seed GPU Ablation Results (Frozen WikiText-2 Byte-Doc, GTX 1660 SUPER)

Protocol matched strictly to the K=16 collapse benchmark: `wikitext-byte-document.v1` (SHA-256 verified per split & document, zero cross-split document overlap), `W=32`, `H=64`, `T=32`, `B=2`, `lr=3e-4`, `wd=0.01`, seeds `{6201, 6202, 6203}`, `20.0s` GPU wall-clock (~3,700–4,470 steps per DiffusionBlocks run, ~2x longer step horizon than the 30s GTX 1650 baseline). All evaluation metrics are raw (`tau=1.0`, zero post-hoc temperature tuning).

### A. Depth K=16 — Full 8-Arm x 3-Seed Causal Decomposition

| Arm (K=16, 3 seeds x 20s) | Final M=1 bpb | Final M=4 bpb | Final M=16 bpb | `\|\|W\|\|_2` / `eff_g` | M=1 Overconf Gap | Max Tok NLL (nats) | Max `\|logit\|` | Late Drift M=1 | Act Δ VRAM | Steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. `raw_mse_edm_ce` (collapsed baseline) | **12.353 ± 0.288** | 7.615 | 5.547 | 36.09 / 36.09 | +0.615 | 24.07 | 19.44 | +5.172 | 0.58 MB | 4,436 |
| 2. `uniform_ce_uncapped` (`w=1`) | 9.804 ± 0.262 | 6.513 | 5.176 | 30.27 / 30.27 | +0.553 | 18.64 | 17.10 | +3.028 | 0.68 MB | 4,367 |
| 3. `inv_edm_ce_uncapped` (`db_gpu_inv_edm_weight`) | 8.301 ± 0.120 | 5.947 | 5.012 | 27.12 / 27.12 | +0.507 | 15.67 | 15.88 | +2.795 | 0.68 MB | 4,209 |
| 4. `leakage_gated_snr_ce` (`c_skip<=0.50`, linear head) | 7.467 ± 0.265 | 5.623 | 4.933 | 25.03 / 25.03 | +0.464 | 14.33 | 14.84 | +2.531 | 0.68 MB | 4,315 |
| 5. `cosine_head_inv_edm_ce` (Cosine Head + Inv-EDM) | 5.437 ± 0.126 | 5.028 | 4.889 | 14.67 / **4.66** | +0.109 | 7.66 | 4.24 | +0.452 | 0.72 MB | 3,815 |
| 6. `cosine_head_leakage_gated_ce` (1-pass full fix) | 5.345 ± 0.042 | 5.002 | 4.892 | 14.86 / **4.41** | +0.074 | 7.58 | 4.03 | +0.400 | 0.72 MB | 3,772 |
| 7. **`cosine_head_2pass_inv_edm` (O(1) 2-pass full fix)** | **4.849 ± 0.055** | **4.784** | **4.767** | 15.78 / **3.91** | **-0.023** | **7.61** | **3.66** | **+0.032** | **0.91 MB** | 1,802 |
| 8. `loop_bptt` (K=16 full BPTT ref) | 4.196 ± 0.010 | 4.196 | 4.196 | 7.52 / 7.52 | -0.056 | 7.65 | 4.62 | +0.000 | 2.10 MB | 617 |

### B. Depth K=32 — 5-Arm x 3-Seed Scaling & O(1) vs O(K) Activation VRAM Verification

| Arm (K=32, 3 seeds x 20s) | Final M=1 bpb | Final M=4 bpb | Final M=16 bpb | `\|\|W\|\|_2` / `eff_g` | M=1 Overconf Gap | Max Tok NLL (nats) | Max `\|logit\|` | Late Drift M=1 | Act Δ VRAM | Steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. `raw_mse_edm_ce` (collapsed baseline) | **13.064 ± 0.306** | 7.916 | 5.643 | 36.18 / 36.18 | +0.635 | 25.57 | 20.75 | +5.578 | 0.58 MB | 4,471 |
| 2. `inv_edm_ce_uncapped` (`db_gpu_inv_edm_weight`) | 8.656 ± 0.188 | 6.115 | 5.096 | 27.17 / 27.17 | +0.527 | 16.75 | 16.91 | +2.989 | 0.68 MB | 4,233 |
| 3. `cosine_head_leakage_gated_ce` (1-pass full fix) | 5.341 ± 0.067 | 5.009 | 4.901 | 14.87 / **4.40** | +0.070 | 7.55 | 4.00 | +0.377 | 0.72 MB | 3,712 |
| 4. **`cosine_head_2pass_inv_edm` (O(1) 2-pass full fix)** | **4.851 ± 0.043** | **4.789** | **4.773** | 15.79 / **3.90** | **-0.030** | **7.58** | **3.66** | **+0.016** | **0.91 MB** | **1,807** |
| 5. `loop_bptt` (K=32 full BPTT ref) | 4.581 ± 0.016 | 4.581 | 4.581 | 5.94 / 5.94 | -0.030 | 7.36 | 3.62 | +0.000 | **3.98 MB** | 318 |

**Headline Improvements (K=32, 3-seed mean):**
- **Single-draw `M=1` test bpb:** **`13.064 -> 4.851 bpb` (`-8.213 bpb`)** vs collapsed baseline; **`-3.805 bpb`** vs uncapped Inverse-EDM.
- **Calibration parity with full BPTT:** `M=1` overconfidence gap **`-0.0305`** (BPTT: `-0.0303`; baseline: `+0.6352`, **21x fix**), max `|logit|` **`3.66`** (BPTT: `3.62`; baseline: `20.75`), max per-token NLL **`7.58 nats`** (BPTT: `7.36`; strictly below our proved ceiling `5.546 + 2 * 3.90 = 13.35 nats`).
- **Near-zero late collapse & single-draw parity:** Late-stage `M=1` drift drops **343x** (`+5.578 -> +0.016 bpb`), and the `M=1` vs `M=16` gap collapses from `7.421 bpb` down to **`0.078 bpb`**.
- **True O(1) vs O(K) activation VRAM & throughput scaling:** `loop_bptt` activation VRAM delta doubles from K=16 (`2.10 MB`) to K=32 (`3.98 MB`) while step rate halves (`617 -> 318`); `cosine_head_2pass_inv_edm` stays flat at **`0.91 MB`** (**4.36x less activation VRAM than K=32 BPTT**) and **`1,807` steps** (**5.68x faster step throughput**), closing the K=32 quality gap to BPTT to `0.27 bpb` at `M=1` and `0.19 bpb` at `M=16`.

---

## 4. Directory Layout

- `proof/proofs/EdmDiscreteCeCollapse.antt` — 28 machine-checked AnTT theorems & lemmas anchored to `RattleIeee.Float`/`Bits`.
- `proof/proofs/Lib.antt` — Module export + 3 AnTT proof-hook discharges wired into `rattle theorem`.
- `proof/src/main.rt` — 14 `#[total]` verified Rattle contracts compiled via unconditional `rattle verdict` (zero `--unproved`, zero FFI axioms).
- `proof/run_mutants.py` — 10-mutant fail-closed adversarial test runner.
- `ptx/emit_v3_verdict.rt` — Unconditional `rattle verdict` Turing `sm_75` PTX emitter (zero `--unproved`, single `putchar` axiom).
- `ptx/db_kernels_v3.ptx` — Bit-exact 5-kernel `sm_75` FP32 PTX output (6,049 bytes).
- `gpu/native_v3.py` — CUDA Driver loader + hardware qualification suite for `db_kernels_v3.ptx`.
- `gpu/train_edm_ce_ablation.py` — Controlled multi-seed K=16 / K=32 GPU ablation harness.
- `receipts/` — `PROOF_RECEIPTS.json`, `mutants_summary.json`, `qualify_v3_report.json`.
- `results/` — Complete `summary_k16.json`, `summary_k32.json`, and all 39 per-seed JSON logs.
- `PROOF-SCOPE.md` — Explicit trust boundaries separating machine-checked proofs from empirical GPU results.
