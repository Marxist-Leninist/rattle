# Rattle Closed-Form Empirical-Bayes Policy & Nonlinear Hardware Boundary Suite

Unified formal proofs (`PolicyBoundaryMath.antt` + `main.rt`), native Rattle AVX2 + `sm_75` PTX kernels (`boundary_engine.rt`, `emit_boundary_ptx.rt`), same-machine physical CPU-vs-GPU nonlinear boundary calibration, multi-architecture withheld-model/withheld-data Empirical-Bayes policy verification, and read-only 906B production safety dry-run.

## 1. Formal Verification Scope & Honest Boundaries

### Formally Proved (`rattle theorem` + `rattle typing` + `rattle verdict` -> `bench.elf` exit `42`)
- **Unified Executable + Proof Source (`main.rt` + `PolicyBoundaryMath.antt`):**
  - `eb-hybrid-strictly-beats-shared`, `eb-hybrid-strictly-beats-local`, `eb-local-beats-shared-iff-precision`, `eb-closed-form-optimal-gap`, `eb-convex-hull-up`: Unbounded-`Nat` cleared-denominator proof that the closed-form precision-weighted hybrid `w* = p_i / (p_0 + p_i)` minimizes Bayes risk across all rational convex weights `a/d`, strictly dominates both shared-only and local-only when `p_0 >= 1, p_i >= 1`, and stays inside the convex hull.
  - `breakeven-strict-gpu-win`, `piecewise-exceeds-naive-linear`, `quad-contention-not-big-o-linear`: Exact closed-form strict-minimal break-even `N* = floor((g0 - c0)/(c1 - g1)) + 1`, proof that piecewise L3 cache-spill CPU cost strictly exceeds naive global linear extrapolation past the knee, and constructive `BigO (q*n^2) n -> bottom`.
  - `RattleAssembly.Machine` `LeastSteps 2` (`prec-sum-fast-is-least-steps` & `prec-sum-fast-halves-steps`): Register-exact 2-step certificate vs 4-step spilled sequence.
  - 6 `#[total]` verified executable functions in `main.rt` (`eb_hybrid_estimate`, `select_policy_regime`, `closed_form_breakeven`, `piecewise_cpu_cost`, `safe_aligned_capacity`, `production_replay_promotion_gate`).
  - **4/4 deliberately broken negative mutants rejected (`rc = 1`):** `mutant_eb_overshoot.rt`, `mutant_breakeven_floor.rt`, `mutant_prod_gate_noreplay.rt`, `PolicyBoundaryMathBad.antt`.
  - Proof receipts (`PROOF-RECEIPT.json`): `bench.theorem` (`f4b27c4d`), `bench.typing` (`616a6a0e`), `bench.elf` (`ae6e80bb`, exit `42`).

### Unproved Native / GPU Runtime Boundary (Verified by Bit-Exact Parity, `ptxas`, and Hardware Measurements)
- `boundary_engine.rt` (compiled with `rattle link --unproved` to native AVX2 `librattle_boundary_engine.so`, 134 `ymm` ops, 0 `zmm` ops) and `emit_boundary_ptx.rt` (emits `adamw_boundary_sm75.ptx`; `ptxas -arch=sm_75 -O3 -v`: 18 regs, 0 stack, 0 spill stores/loads) are verified by runtime bit-exact parity (`uint32` exact match across all 13 sizes = `25,165,056` FP32 outputs) and measured execution, NOT covered by `rattle verdict`.

## 2. Same-Machine Physical CPU vs GPU Nonlinear Boundary Calibration (`GPU-BOUNDARY-MEASURED.json`)

Measured on `vast:59491631` (**AMD Ryzen 5 5600**, 32 MiB L3 cache + **NVIDIA GeForce GTX 1660 SUPER** `sm_75`), 13 sizes (`256 .. 4,194,304` FP32 params = 4 KiB to 64 MiB state), 8 preregistered train sizes vs **5 withheld sizes** (`1024, 8192, 65536, 524288, 2097152`):

- **Bit-exact parity:** `13/13` sizes `uint32` bit-identical (`0.0` max abs err) across Rattle AVX2 CPU, Rattle `sm_75` PTX GPU, and NumPy FP32 reference.
- **CPU L3-to-DRAM nonlinear spill knee:** `N=1M` (16 MiB) = `415.4 us` (`0.396 ns/p`), `N=2M` (32 MiB L3 edge, withheld) = `882.8 us` (`0.421 ns/p`), `N=4M` (64 MiB DRAM spill) = `5,154.0 us` (`1.229 ns/p`, 5.03x marginal slope jump).
- **GPU resident vs transfer-inclusive:** At `N=4.19M`, GPU resident takes `414.8 us` (**12.43x faster than AVX2 CPU**); pinned DMA round-trip takes `9,433.5 us` (2.38x faster than pageable `22,490.5 us`), confirming single-step PCIe round-trips never beat CPU for bandwidth-bound AdamW (`28 B/param`).
- **Out-of-sample withheld-size MAPE (%) across models:**
  - `cpu_rattle_avx2`: `ols_linear` **`1,142.47%`** (unphysical negative intercept `-145.5 us`) vs `rel_wls_linear` `6.94%` (but `-64.7%` error on DRAM `4M`) vs unanchored grid `piecewise_knee` `31.53%` (placed knee at `1M` instead of L3 `2M`) vs **hardware-L3-anchored `piecewise_knee` (`32 MiB = 2,097,152`) = `6.63%`** (max `10.46%`, `0.00%` at `4M` DRAM).
  - `gpu_rattle_resident`: **`piecewise_knee` `5.18%`** (flat `13.42 us` launch floor to `32K`, then `0.098 ns/p`) vs `ols_linear` `7.97%`.
  - `gpu_rattle_pinned_xfer`: **`piecewise_knee` `4.26%`** vs `ols_linear` `8.09%`.
  - `gpu_rattle_pageable_xfer`: **`piecewise_knee` `2.62%`** vs `ols_linear` `8.08%`.
- **Rattle hardware-aware selector on 5 withheld sizes (CPU vs each GPU mode):** `piecewise_knee` / `rel_wls_linear` / `nonlinear_power_floor` achieved **`15/15` (100%, `0.000%` regret)** with CPU↔GPU-resident crossover `N = 21,504` (inside empirical `(16,384, 32,768]`); `ols_linear` dropped to `4/5` (`6.698%` regret, predicting crossover at `140,032`, >5x off).

## 3. Withheld-Model & Withheld-Data Empirical-Bayes Policy Evaluation (`WITHHELD-POLICY-MEASURED.json`)

Fitted shared prior strictly on **3 calibration architectures** (`cal_tf_d64`, `cal_dyadic_d96`, `cal_convmixer_d128`) on 3 disjoint real text corpora (`mu0_dim_log_rho = -9.2925`, `p0_dim = 3.5743`, `sigma2_probe = 0.5872`), then evaluated **compiled native Rattle `rattle_eb_hybrid_f64`** on **4 unseen withheld models** on 4 disjoint real corpora (3 seeds × 180 cosine steps on GTX 1660 SUPER):

- **3 Converged Withheld Architectures** (`withheld_tf_wide_d192` 1.01M, `withheld_dyadic_deep_l4_d80` 259K, `withheld_906b_block_d128` 460K):
  | Evidence `n_local` | `w_local` | `raw_absolute_shared` bpb (regret) | `dimensionless_shared` bpb (regret) | `local_only` bpb (regret) | **`rattle_eb_hybrid` bpb (regret)** |
  |---:|---:|---:|---:|---:|---:|
  | `0` | `0.000` | `3.7302` (`+0.0395`) | `3.7052` (`+0.0145`) | `3.9913` (`+0.3006`) | **`3.7052` (`+0.0145`)** |
  | `1` | `0.323` | `3.7302` (`+0.0395`) | `3.7052` (`+0.0145`) | `3.7417` (`+0.0510`) | **`3.7070` (`+0.0163`)** |
  | `2` | `0.488` | `3.7302` (`+0.0395`) | `3.7052` (`+0.0145`) | `3.7218` (`+0.0311`) | **`3.7097` (`+0.0189`)** |
  | `4` | `0.656` | `3.7302` (`+0.0395`) | `3.7052` (`+0.0145`) | `3.7119` (`+0.0211`) | **`3.7060` (`+0.0153`)** |
  | `8` | `0.792` | `3.7302` (`+0.0395`) | `3.7052` (`+0.0145`) | `3.7079` (`+0.0172`) | **`3.7047` (`+0.0140`)** |
  - `dimensionless_shared` cut mean withheld regret **2.72x** vs `raw_absolute_shared`.
  - `rattle_eb_hybrid` beat `local_only` and `raw_absolute_shared` at **every** evidence level (`n=0,1,2,4,8`) and achieved the **overall lowest withheld loss (`3.7047` bpb, `+0.0140` regret)** at `n=8` (simultaneously beating `raw_shared`, `dim_shared`, and `local_only`).
- **4th Stress Fixture Failure Reported Honestly:** `withheld_dualscale_906b_surrogate` multiplied `emb` and `head` weights by `8.0`, scaling initial logit variance `64x` and tripping the `loss > 12.0` guard at step 0 before any optimizer step (`12.0000` across all 4 policies, giving full 4-model raw mean `5.7785` bpb at `n=8`).

## 4. Read-Only 906B Production Dry-Run (`PROD-906B-DRYRUN.json`)

- Read frozen baseline receipts (`a791a13d...`, step `10322`, `nll_full = 6.177693`, outer AdamW `3.125e-5`, inner sign-LR `0.707`, 0 overflows across `ar`, `sat_fixed`, `sat_variable`, `nat`) without touching live `vast:58892275`.
- Verified Rattle gate (`production_replay_promotion_gate` + `rattle_eb_hybrid_f64` at `pi = 0`) outputs **`promote = 0` (`unchanged` baseline `3.125e-5` preserved across all 4 objectives)** until matched same-checkpoint replay receipts exist.
