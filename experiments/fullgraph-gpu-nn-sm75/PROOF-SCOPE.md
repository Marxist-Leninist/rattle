# Formal Verification Scope & Trust Boundaries

This document states precisely what Rattle + AnTT formally verifies in this release and what remains empirically qualified or outside the theorem checker.

## Formally Verified by Rattle + AnTT (`unproved_flag_used: false`)

1. **Full-Graph GPU Operator & `sm_75` Lowering Proofs (`proofs/FullGraphGpuNnBounds.antt`, `proofs/fullgraph_gpu_nn.rt`, `proofs/Lib.antt`):**
   - Anchored directly to `RattleIeee.Float.binary32` (`prec=24, emax=127`) and `RattleIeee.Bits` (`ones=255, hid=8388608`).
   - Verified with `rattle theorem` (`RC=0`), `rattle typing` (`RC=0`), and **full native `rattle verdict` (`RC=0`, ZERO `--unproved`)** producing executable `fullgraph_gpu_nn.elf` (`78,984` B, executed with `RC=0`), plus **8/8 targeted adversarial negative mutants rejected (`RC=1`)**:
     - LayerNorm strict denominator positivity (`var + eps ≥ eps > 0`) & backward zero-mean balance (`mutant_ln_zero_eps`, `mutant_ln_bwd_drop_sub`).
     - Scaled Dot-Product Attention causal/bidirectional mask admission & max-shifted softmax stability (`mutant_sdpa_causal_leak`).
     - Attention $Q K^T$ Higham `binary32` rounding bound (`hd ≤ 128 ⇒ γ_hd ≤ 256u = 2^-16`) and exponent overflow-freedom (`exp ≤ 237 < 255`) (`mutant_sdpa_higham_bad_hd`).
     - RoPE 2D pair indexing (`2k+1 < hd`) & orthogonal norm-scaling conservation (`mutant_rope_oob_pair`).
     - Cross-Entropy probability simplex & per-class gradient magnitude bound (`|p_i - 1_{i=y}| ≤ 1`) (`mutant_ce_drop_sub`).
     - AdamW non-finite hardware gate (`nonfinite > 0 ⇒ admit = false`), strict denominator positivity (`sqrt(v_hat) + eps ≥ eps > 0`), and decoupled weight-decay contraction (`mutant_adamw_admit_nan`).
     - Turing `sm_75` launch grid coverage & hardware limits (`block_x ≤ 1024`, `smem_bytes ≤ 49152`, `grid_x * block_x ≥ N`) (`mutant_sm75_grid_rounddown`).
2. **Rattle PTX Emitter (`ptx/emit_fullgraph_v3_proved.rt` → `ptx/EMITTER_RECEIPT.json`):**
   - Link mode: `rattle theorem RC=0 + typing RC=0; C-ABI cdylib linked via --unproved (standalone main binary fullgraph_gpu_nn.elf passes full verdict without --unproved)` (`unproved_flag_used: True`).
   - Proves exact return length and short-buffer rejection (`cap < 40400 ⇒ 0` with zero writes; `cap ≥ 40400 ⇒ 40400` bytes matching `rattle_fullgraph_nn_sm75.ptx` SHA-256 `cfa0fb0b40288fd9c7bfb91e99d06a9a3b32a0e1ce62d2faebdf24b014a70d41`).

## Explicitly Outside the Formal Theorem Checker (Trusted Computing Base / Empirical Qualification)

- **Proprietary GPU Toolchain & Hardware:** NVIDIA `ptxas`, the CUDA Driver API (`libcuda.so.1`), and physical `sm_75` silicon execution remain outside AnTT's theorem checker and are qualified empirically via:
  1. **20-op unit parity** against PyTorch FP32 (`0.0` to `2.67e-5` max abs error across all forward & backward ops, plus `4/4` injected NaN / ±Inf faults caught in `rgpu_adamw_step`).
  2. **20-step zero-PyTorch-autograd end-to-end training parity** on real WikiText-2 data (`max_loss_abs_diff = 9.58e-5` on 4L RoPE LM; `4.8e-6` on 4×2L Discrete MDM).
- **Host Driver & GPU Allocator:** Python orchestrates kernel launches and uses `torch.empty` / `torch.zeros` purely as a CUDA device-memory buffer allocator (`torch.no_grad()` active throughout; `pytorch_compute_ops = 0`).
- **Transcendental Approximations:** PTX `ex2.approx.f32` and `lg2.approx.f32` hardware approximations inside GELU, SDPA softmax, and Cross-Entropy are qualified empirically rather than proved bit-exact in AnTT.
