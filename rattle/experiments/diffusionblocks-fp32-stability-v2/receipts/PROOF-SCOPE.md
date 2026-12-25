# Formal Proof Scope and Verification Receipts

## What IS Formally Proved (Rattle + AnTT)

1. **RattleIeee-Anchored IEEE-754 Binary32 Theorems** (`proof/Fp32GpuStabilityBounds.antt`):
   - Directly imports Anthropic Rattle's checked IEEE-754 definitions (`RattleIeee.Float.binary32`, `prec`, `emax`, `RattleIeee.Bits.ones`, `hid`) and establishes by `refl`: `prec binary32 = 24`, `emax binary32 = 127`, `ones binary32 = 255`, `hid binary32 = 8388608`.
   - `fp32-higham-gamma-le-2nu`: Exact unbounded proof over `N` that for every inner-product length `n <= 2^23`, the IEEE-754 binary32 Higham sequential accumulation factor satisfies `gamma_n = n*u/(1 - n*u) <= 2*n*u` in exact cross-multiplied form `n * 16777216 <= (2 * n) * (16777216 - n)`.
   - `fp32-ptx-dot-gamma-bound`: Specialized to the PTX kernel dimension cap `n <= 512` (`db_gpu_fwd`, `db_gpu_dx`, `db_gpu_dw`), proving `(2 * n) * S <= 1024 * S` (error envelope `<= 2^-14 * sum |a_k||b_k|`).
   - `fp32-dot-exponent-no-overflow`: Proves that for operand biased exponents `ea, eb in [127, 177]` (`|operand| <= 2^50`) and `n <= 512 = 2^9`, the worst-case accumulated biased exponent stays `<= 236 < ones binary32 (= 255)` — strictly overflow-free (no Inf/NaN).
   - `euler-convex-nonexpansive`: Proves that for descending Euler steps `0 <= t <= s` and `|z|, |d| <= M`, `t * |z| + (s - t) * |d| <= s * M`.
   - `bptt-act-not-big-o-twopass` & `twopass-act-strictly-smaller`: Proves unbounded asymptotic O(1) activation-memory separation (`Detached2PassActSpace k a = a < k * a = BpttActSpace k a` for all `k >= 2`).
   - `twopass-total-compute-wins-below-half-k` & `twopass-total-compute-loses-at-or-above-half-k`: Proves exact repeated-block compute break-even: detached 2-pass beats `K`-step BPTT iff `2 * m < K` (`m < 8` at `K = 16`).

2. **Nine `#[total]` Executable Rattle Contracts** (`proof/gpu_fp32_stability.rt`):
   - `fp32_is_finite_from_exp`, `fp32_dot_max_biased_exp`, `fp32_higham_dot_bound` (discharged via `Fp32GpuStabilityBounds` in `proof/Lib.antt`), `stable_edm_weight_cap`, `euler_nonexpansive_envelope`, `gpu_step_stability_gate`, `val_rollback_update`, `detached_twopass_budget`, `mixture_nll_envelope`.
   - Checked with `rattle theorem` (`RC=0`) and `rattle typing` (`RC=0`).
   - **6/6 targeted adversarial negative mutants REJECTED (`RC=1`, 1 error each)**:
     - `mutant_nan_admit.rt` (accepts `exp == 255` as finite)
     - `mutant_fp32_overflow.rt` (relaxes operand exponent bound to `200`, breaking `< 255`)
     - `mutant_unbounded_edm.rt` (removes `w_cap` enforcement on raw EDM weight)
     - `mutant_euler_ascend.rt` (drops `next_m <= sigma_m` non-expansive guard)
     - `mutant_rollback_regress.rt` (promotes worse validation bpb)
     - `mutant_2pass_breakeven.rt` (under-counts detached 2-pass compute as `1x` instead of `2x`)

3. **Rattle-Emitted PTX v2 (`code/emit_v2.rt` -> `code/db_kernels_v2.ptx`) + Physical `sm_75` Qualification**:
   - Compiled natively via `rattle bodies` + `rattle object -O3 --no-fallback` + `rattle link --unproved` (`libemit_v2.so`).
   - Static PTX verification confirms `.version 7.5`, `.target sm_75`, all standalone FP32 arithmetic ops specify `.rn.f32`, and hardware finite checks use `testp.finite.f32`.
   - Assembled cleanly by NVIDIA `ptxas -arch=sm_75` into `db_kernels_v2.cubin`.
   - Executed on physical NVIDIA GeForce GTX 1650 (`sm_75`): all 12 kernels verified against CPU FP64 references, with `db_gpu_fwd/dx/dw` max error at `5.55%` of the Rattle-proved Higham bound, ascending Euler rejected in hardware, and injected NaN/Inf/square-overflow faults caught by `db_gpu_finite_norm_sq`.

## Honest Scope Boundaries (What Is NOT Proved)

- **Native emitter linking uses `--unproved`**: `libemit_v2.so` copies verified static PTX bytes into a caller buffer; the Rust/Rattle runtime, CUDA driver (`libcuda.so.1`), NVIDIA `ptxas` SASS compiler, and PyTorch LayerNorm/Attention/AdamW ops remain outside the formal theorem checker.
- **FP32 proofs cover bounded arithmetic & stability contracts, not global neural convergence**: Formal contracts prove finiteness, overflow-freedom under bounded inputs, Higham dot-product error envelopes, bounded EDM weights, monotonic validation rollback, and O(1) activation-memory / `2m < K` compute formulas. Actual held-out language-modeling bpb and stability over 30s training are demonstrated empirically on physical GPU, not proved universally for arbitrary datasets or scales.
- **Diffusion predictive NLL is finite-draw mixture NLL, not exact continuous marginal likelihood**: Multi-sample probability mixture (`M = 1, 4, 8, 16`) with validation-only temperature calibration (`tau*`) is a valid proper scoring rule over the discrete byte distribution produced by the `M`-draw mixture estimator, and is explicitly labeled `diffusion_likelihood_exact: false`.
