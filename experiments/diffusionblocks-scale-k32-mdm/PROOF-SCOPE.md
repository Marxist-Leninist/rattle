# Formal Verification Scope & Trust Boundaries

This document states exactly what Rattle + AnTT formally proves in this release and what remains outside the theorem checker.

## Formally Checked by Rattle + AnTT (`RC=0` on `rattle theorem` & `rattle typing`, 5/5 Adversarial Mutants Rejected)

Source files: `proofs/ScaleK32MdmBounds.antt`, `proofs/scale_k32_mdm.rt`, `proofs/Lib.antt` (verified receipt in `proofs/PROOF_RECEIPT.json`).

1. **IEEE-754 `binary32` Anchoring (`RattleIeee.Float.binary32` & `RattleIeee.Bits`):**
   - `prec binary32 ≡ 24`, `emax binary32 ≡ 127`, `ones binary32 ≡ 255`, `hid binary32 ≡ 8388608` proved by definitional equality (`refl`) directly against Rattle's checked IEEE-754 library.
2. **Wide 16×16 Tiled GEMM Grid Coverage & Higham Rounding Bound (`wide_tiled_gemm_bounds`, `fp32_wide_higham_bound`, `fp32_wide_dot_max_exp`):**
   - Proves exact 16×16 tile grid coverage (`out ≤ ((out + 15) / 16) * 16`, `r ≤ ((r + 15) / 16) * 16`) for `1 ≤ R ≤ 4096`, `1 ≤ I, J ≤ 1024`.
   - Proves Higham's `binary32` inner-product rounding bound `γ_n ≤ 2*n*u` in exact cross-multiplied integer arithmetic (`n * 2^24 ≤ (2*n) * (2^24 - n)`) for all `n ≤ 2^23`, specialized to `n ≤ 1024` (`γ_1024 ≤ 2048*u = 2^-13`).
   - Proves exponent overflow-freedom (`biased_exp ≤ 237 < 255 = ones binary32`) for `n ≤ 1024` and operand exponents in `[127, 177]`.
3. **Detached 2-Pass $K=32$ Activation Separation & Compute Break-Even (`bptt-activation-not-o1`, `k32_detached_2pass_breakeven`):**
   - Proves unbounded asymptotic separation `BigO (λ k. k * a) (λ _. a) → ⊥` (BPTT activation memory cannot be $O(1)$ in recurrence depth $K$).
   - Proves exact total-compute break-even: `2 * m < K ⇒ (2 * m) * C < K * C`.
4. **Discrete Masked DiffusionBlocks (MDM) $P$-Partition Conservation & Strict VRAM Reduction (`mdm_partition_active_budget`, `mdm_time_bucket_bounds`):**
   - Proves layer conservation (`total_layers = P * lpb`), exact $P$-fold active activation reduction (`P * active_act = e2e_act` and `active_act < e2e_act` for `P ≥ 2, lpb ≥ 1, act ≥ 1`).
   - Proves disjoint, strictly increasing time-bucket coverage over `[t_min, 1.0]` (`t_min ≤ t_lo < t_hi ≤ 1.0`).
5. **Hardware Finite/Clip Gate & Monotonic Rollback (`rattle_gpu_finite_clip_gate`, `monotonic_val_rollback`):**
   - Proves non-finite gradients (`bad_count > 0`) are unconditionally rejected (`admit = false`, `eff_norm = 0`), while finite gradients are admitted with effective norm bounded by `max_norm`.
   - Proves validation rollback never worsens the tracked best validation score (`result ≤ best_bpb` and `result ≤ cand_bpb`).
6. **Adversarial Mutant Rejection (5/5 `rc=1`):**
   - `mutant_wide_tile_oob`, `mutant_fp32_wide_overflow`, `mutant_2pass_breakeven`, `mutant_mdm_partition_leak`, `mutant_finite_gate_admit_nan` all fail `rattle theorem` with non-zero exit code.

## Explicitly Outside the Formal Theorem Checker (Trusted Computing Base / Empirical Qualification)

- **PTX Assembler & GPU Runtime:** NVIDIA `ptxas`, CUDA Driver API (`libcuda.so`), and physical `sm_75` silicon execution are empirically qualified against CPU FP64 and 4/4 injected NaN/±Inf/square-overflow faults (not formally verified in AnTT).
- **PyTorch Autograd & Non-Linear Ops:** `LayerNorm`, `GELU`, `F.scaled_dot_product_attention`, `Embedding`, and `AdamW` optimizer updates execute via PyTorch; all linear projections (`qkv`, `out`, `up`, `down`, `t_proj`, `head`) execute through Rattle-emitted 16×16 tiled `sm_75` PTX (`rattle_gpu_k16.ptx`), and all EDM/Euler/mask/finite-norm/scale-clamp/log-softmax/mixture operations execute through Rattle-emitted 12-kernel `sm_75` PTX v2 (`db_kernels_v2.ptx`).
- **Likelihood Semantics:**
  - **Part A (Continuous EDM DiffusionBlocks):** Reported bits-per-byte is a finite-draw Monte Carlo probability-mixture upper bound (`M ∈ {1, 4, 16}`, `diffusion_likelihood_exact = false`), not exact continuous marginal log-likelihood.
  - **Part B (Discrete Masked DiffusionBlocks):** Reported bits-per-byte is the 16-point stratified continuous-time Rao-Blackwellized absorbing-mask NELBO upper bound (`t ∈ [0.05, 1.0]`).
