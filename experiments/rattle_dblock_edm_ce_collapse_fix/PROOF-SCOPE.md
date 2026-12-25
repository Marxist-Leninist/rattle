# Proof Scope & Trust Boundaries

This document explicitly separates what is **machine-checked by AnTT / Rattle** from what is **empirically validated on real Turing `sm_75` GPU hardware**.

## 1. Machine-Checked by AnTT & Unconditional `rattle verdict`

1. **`edm_ce_collapse_proof` (`proof/src/main.rt`, `proof/proofs/EdmDiscreteCeCollapse.antt`, `proof/proofs/Lib.antt`):**
   - Verified with `rattle theorem` (RC=0) -> `rattle typing` (RC=0) -> **unconditional `rattle verdict`** (RC=0, **zero `--unproved`**, **zero FFI axioms**).
   - **Proved universally over unbounded natural numbers (`ℕ`) and arbitrary-length lists (`List ℕ`):**
     - Anchors `prec binary32 = 24`, `emax binary32 = 127`, `ones binary32 = 255`, `hid binary32 = 8388608` directly to `RattleIeee.Float` and `RattleIeee.Bits`.
     - Exact algebraic `c_out^2` cancellation for EDM MSE weighting (`thm_mse_edm_exact_cout_cancellation`).
     - Exact small-`sigma` MSE-EDM blowup (`w_edm(0.002) = 250,004`, `> 50,000x` vs `sigma = 1.0`, `> 62,498x` vs `sigma = 80.0`) and `c_skip(0.002) > 99.998%` skip-connection target leakage.
     - Strict boundedness (`0 < w_inv < 1`), strict monotonicity, and `> 3.9e9x` ratio reversal of Inverse-EDM weighting; boundedness of Min-SNR-`gamma`; soundness of leakage-gating (`c_skip(sigma) <= theta` on every nonzero CE update).
     - General `W`-dimensional Cauchy-Schwarz inequality over arbitrary `List ℕ` (`thm_cauchy_schwarz_w_dim`) and exact algebraic scaling invariance (`thm_cosine_head_scale_invariance`), implying `|g * <d_hat, W_hat_c>| <= g_max` independent of raw weight norm `||W||_2`.
     - Unconditional single-draw `M=1` NLL ceiling `ln(V) + 2 * g_max` (`thm_cosine_head_m1_nll_ceiling`) and IEEE-754 binary32 exponent overflow-freedom (`< 255`) for `db_gpu_cosine_head_logits` (`thm_cosine_head_fp32_no_overflow`).
   - **Fail-closed negative verification:** 10/10 targeted adversarial mutations rejected by `rattle theorem` with RC=1 and zero `.theorem` artifact emitted (`receipts/mutants_summary.json`).

2. **`emit_v3_verdict` (`ptx/emit_v3_verdict.rt`):**
   - Verified with `rattle theorem` -> `rattle typing` -> `rattle verdict` (RC=0, **zero `--unproved`**, conditional solely on standard libc `putchar` stdout axiom).
   - Guarantees byte-exact deterministic emission of `ptx/db_kernels_v3.ptx` (6,049 bytes).

## 2. Empirically Verified on GPU Hardware (NOT Formally Proved by Rattle)

- **CUDA PTX -> SASS translation (`ptxas -arch=sm_75`) and GPU hardware execution:** `ptxas`, NVIDIA CUDA driver (`libcuda.so.1`), and GTX 1660 SUPER silicon execution are trusted external components validated empirically via FP64 oracle parity (`max_abs_err <= 4.13e-6`), 1000x weight-scaling invariance (`1.43e-6`), and zero NaN/Inf across 39 runs (`receipts/qualify_v3_report.json`).
- **PyTorch Autograd & Optimization Harness (`gpu/train_edm_ce_ablation.py`):** AdamW optimizer updates, backward pass differentiation through PyTorch ops, attention softmax, and data sampling are Python/PyTorch harness code—not inside Rattle's verified TCB.
- **Empirical Generalization Bounds:** The K=16 and K=32 test `bpb`, overconfidence gaps, late-stage drift, and activation VRAM measurements are empirical findings on frozen WikiText-2 byte-document splits (`W=32, H=64, T=32, B=2`, 3 seeds, 20s wall budget) and do not constitute formal proofs of convergence on arbitrary model scales or corpora.
