# Rattle 3-Seed AdamW Qualification, Overfitting Fix, and Spill-Free Hoisted Kernel

Verified on GETH (Intel Xeon Skylake, x86_64 Linux, single-threaded BLAS/OpenMP) on 2026-12-24.

## What Was Fixed

In the prior 393,472-parameter single-layer causal attention benchmark (`B=8, T=64, W=256, V=256`, 3 domains: `source`, `license`, `documentation`), only 1 of 3 test seeds had been run and the 60-second longer run degraded sharply because the dev sweep chose constant `lr=0.012` at a 96-step short horizon without warmup, decay, gradient clipping, or an overfitting guard.

This package delivers:

1. **12 formally proved `#[total]` Rattle theorems** (`policy.rt` / `main.rt`, `theorem` + `typing` + native `verdict` ELF exit `42`) covering warmup/cosine LR bounds and monotonicity, decoupled weight-decay contraction, global gradient-clip scaling, dev-only best-checkpoint monotonicity, immediate overfitting-blowup stopping, 4-array disjoint FP32 buffer spans, optimizer state byte accounting (`3,147,776` bytes for `393,472` params), and the 3-seed promotion gate. All **4 negative soundness mutants** (`mutant-lr-floor.rt`, `mutant-overfit-breaker.rt`, `mutant-single-seed.rt`, `mutant-parity-skip.rt`) are rejected with `rc=1` and empty `.theorem` output.
2. **Two compiled native Rattle C-ABI AdamW kernels** (`kernels.rt` -> `librattle_adamw_suite.so`) plus direct C-ABI exports of the proved policy gates (`rattle_policy_overfit_stop`, `rattle_policy_promote_3seed`):
   - `rattle_adamw_exact`: **100% bit-identical (`0.0` max abs diff)** to NumPy and `c_avx2_exact` across `p, m, v` on 1,048,576-param microbenchmarks and across all 3 seeds (`9511`, `9512`, `9513`) at both 384 and 1,024 training steps.
   - `rattle_adamw_hoisted`: algebraically hoists `sc2 = sqrt(c2)`, `step = (lr * sc2) / c1`, `eps_s = eps * sc2`, and folds gradient-clip scale `g_scale` into `om1 = (1-b1)*g_scale` and `om2 = (1-b2)*g_scale^2` (zero extra pass). Cuts the vector hot loop to **20 static instructions, 1 `vdivps`, and 0 stack spills** (vs C exact's 22 instructions / 3 `vdivps` and earlier Rattle's 27 instructions / 3 spills).
3. **Dev-only (seed `9510`) full-horizon diagnosis and tuning** on the frozen GETH corpus (`corpus_sha = 220459bf31109020505140a1609226c91ef5d4c725ed01664d90fa1ff9cd17f8`):
   - Baseline (`constant lr=0.012, wd=0.01, no clip`): peaked at step 512 (`4.1342 bpb`) then exploded to `5.9680 bpb` at step 1,024 (`+1.8337 bpb` regression; Rattle overfit guard triggered at step 384).
   - Selected recipe (`w2_cos_lr006_wd001_clip1`: 64-step linear warmup, cosine decay `0.006 -> 0.0003` over 1,536 steps, `wd=0.01`, global gradient clip `1.0`): improved monotonically to `4.0662` (384) -> `3.8751` (1,024) -> `3.8146 bpb` (1,536 steps, `0.0000` regression).
4. **Complete 3-seed held-out test qualification** (`seeds 9511, 9512, 9513`, counterbalanced across `numpy`, `rattle_exact`, `c_exact`, `rattle_hoisted`, plus 3 matched baseline controls; 15 runs total, all passing finite-difference gradient checks and step-8 exact `.npz` + RNG reload checks):
   - **Bit-exact 3-seed state SHA-256 parity** (`numpy == rattle_exact == c_exact` at step 384 and step 1,024 on all 3/3 seeds).
   - **Held-out test bpb (3-seed mean)**:
     - Baseline (`const lr=0.012`): `4.7089` (384) -> `5.2047` (1,024) -> `5.5951 bpb` (60s equal-time; max regression `+1.9911 bpb`, guard triggered on 3/3 seeds).
     - Fixed (`rattle_exact`): `3.9259` (384) -> `3.7392` (1,024) -> `3.6717 bpb` (60s equal-time; `0.0000 bpb` regression, guard clean on 3/3 seeds).
     - Fixed (`rattle_hoisted`): matches `rattle_exact` within `<= 7.2e-8 bpb` at step 1,024 on all 3 seeds; reaches `3.6724 bpb` at 60s.
   - **Optimizer speed (1,024 updates, 3-seed mean)**: NumPy `4.7452 s`, `rattle_exact` `1.8460 s` (2.57x), `c_exact` `1.8067 s` (2.63x), **`rattle_hoisted` `1.7272 s` (2.75x vs NumPy, 4.4% faster than `c_exact`)**.
   - **Standalone 1,048,576-param microbenchmark (21 interleaved trials)**: NumPy `26.4717 ms`, `rattle_exact` `2.1605 ms`, `c_avx2_exact` `2.0485 ms`, `c_native_exact` `2.0396 ms`, **`rattle_hoisted` `1.8879 ms` (14.0x vs NumPy, faster than both exact C builds, bit-identical to `c_avx2_hoisted` at `1.8910 ms`)**.
   - **Compiled Rattle promotion gate (`rattle_policy_promote_3seed`)**: rejected the old 1-seed run (`0`), rejected the 3-seed baseline (`0`), and promoted the fixed 3-seed candidate (`1`).

## Honest Scope & Limits

- Corpus hash `220459bf...` is frozen from GETH's local Python 3.12 stdlib, `/usr/share/doc/*/copyright`, and `pydoc_data.topics` (same construction code as `d7e5b4cd...` from the earlier cloud container, different host OS package set).
- This qualifies a 393,472-parameter CPU attention training harness with a native Rattle AdamW optimizer and Rattle-proved stability/promotion policy; it is not a full-model neural forward/backward Rattle compiler or a multi-billion-parameter production trainer rollout.
- `rattle_adamw_hoisted` uses algebraically equivalent FP32 hoisting (`max_abs = 5.96e-8` vs unhoisted IEEE-754 order after 8 dense steps, `<= 7.2e-8 bpb` after 1,024 training steps); `rattle_adamw_exact` preserves exact bit-for-bit FP32 equality (`0.0` diff).
