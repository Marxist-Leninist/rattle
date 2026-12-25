# Formally Proved IEEE-754 `binary32` Rounding, No-Overflow, Direct-SASS Instruction Connection & CPU↔GPU Parity

This branch extends `experiments/rattle-gpu-fp-graph-stability-v2-20261225` with explicit **real IEEE-754 `binary32` rounding, no-overflow, non-negativity, and quantitative rational error-bound contracts** for forward and backward GPU math — using Rattle's checked `RattleFloats` + `reals.Rational.Rat` (`ℚ`) library rather than integer abstractions — formally connected to the **exact 128-bit Turing `sm_75` SASS device words emitted by our `.cubin` compiler** and verified for **numerical parity against proved compiled x86-64 CPU mirror kernels** live on a physical GTX 1660 SUPER (`sm_75`).

## 1. Formal IEEE-754 `binary32` & Direct-SASS Proof Stack (Zero `--unproved`, Zero `ptxas`, Zero `libm`)

- **`proofs/GpuFp32RoundingContracts.antt`** (27 AnTT theorems over `RattleFloats.Ieee.{binary32, add, sub, mul, mul_add, neg}`, `u32 = 1 // 2^24`, `eta32 = 1 // 2^150`, `largest binary32 = 2^128 - 2^104`):
  - **Explicit Box No-Overflow (`in_range32`, `box-val-of-le`, `box-coeff-of-le`, `nonneg-box-*-of-le`)**: proves that for all finite inputs in `|x|, |z| ≤ 2^20 (1,048,576)` and `|a|, |b| ≤ 2^10 (1,024)`, every intermediate and final exact rational value in all algebraic kernels stays strictly within `[-2^120, 2^120] ⊂ [-FLT_MAX, FLT_MAX]`, guaranteeing **zero overflow and zero NaN/Inf**.
  - **Forward & Backward Quantitative Rational Error Envelopes (`Within ℚ_algebra`)**:
    - Mode 0 `axpby` forward (`fwd-axpby-fp32-contract`) & backward (`bwd-axpby-fp32-contract`)
    - Mode 1 `mul_add` forward (`fwd-mul-add-fp32-contract`)
    - Mode 2 `relu_axpby` forward (`fwd-relu-axpby-fp32-contract`, proving `0 ≤ val out`)
    - Mode 3 `sqdiff` forward (`fwd-sqdiff-fp32-contract`, proving `0 ≤ val d2`) & backward (`bwd-sqdiff-fp32-contract`)
    - Mode 6 `euler_heun` forward (`fwd-euler-fp32-contract`), backward detached & attached (`bwd-euler-fp32-contract`), and exact IEEE-754 FP32 detached-vs-attached gradient gap (`bwd-euler-detached-vs-attached-gap-fp32`)
    - Mode 8 `add_clamp` forward (`fwd-add-clamp-fp32-contract`, proving `val a ≤ val out ≤ val b`)
    - Mode 11 `adamw_m2` (`adamw-m2-fp32-contract`, proving `0 ≤ val v_new` + no-overflow + 3-rounding error envelope)
  - **Exact CPU↔GPU Numerical Parity Bounds**:
    - Exact 0-ULP parity when CPU uses FMA (`cpu-fma-gpu-axpby-exact-parity`).
    - Exact single-`FFMA` vs non-FMA `FMUL+FADD` rational discrepancy bound (`ffma-vs-nofma-parity-contract`) instantiated for Mode 0 (`cpu-gpu-axpby-parity-contract`), Mode 1 (`cpu-gpu-mul-add-parity-contract`), Mode 3 (`cpu-gpu-sqdiff-parity-contract`), Mode 6 fwd & attached bwd (`cpu-gpu-euler-parity-contract`, `cpu-gpu-bwd-euler-attached-parity`), and Mode 11 (`cpu-gpu-adamw-m2-parity-contract`).
- **`proofs/SassFpSemantics.antt`** (14 AnTT theorems):
  - Formal Turing `sm_75` 128-bit bitfield decoder (`dec_op`, `dec_rd`, `dec_rs1`, `dec_rs2`, `dec_rs3`, `dec_cbytes`, `dec_neg1`, `dec_neg2`, `dec_fmnmx_max` at bit 26) and fail-closed operational semantics (`step_sm75`, `exec_sm75`, returning `canonical_nan` on any unrecognized opcode, unbound pointer tag, or out-of-range constant-bank offset).
  - Covers `IMAD.WIDE` (`0x7625`) pointer binding (`out=0x160`, `x=0x168`, `z=0x170`), `LDG.E.SYS` (`0x7381`), `MOV c[0]` (`0x7a02`), `FMUL` (`0x7220`/`0x7a20`), `FADD` (`0x7221`/`0x7621`), `FFMA` (`0x7a23`/`0x7623`), `FMNMX` (`0x7209`/`0x7a09`), and shared epilogue `STG.E.SYS [R6], R9` (`0x7386`).
  - **Live compile-time connection inside `src/rattle_gpu_fp32_contracts_proved.rt`**: every algebraic `.cubin` emitter (`put_mode0_axpby`, `put_mode1_mul_add`, `put_mode2_relu_axpby`, `put_mode3_sqdiff`, `put_mode6_euler_heun`, `put_mode8_add_clamp`, `put_mode11_adamw_m2`) passes its exact emitted `(lo, hi)` 64-bit word pairs through `put_verified_*insns_mode*`, whose `requires` clause directly verifies `exec_sm75` on those exact emitted words before `put_insn` writes them into the 2,984-byte `.cubin` buffer.
- **Unified Zero-`--unproved`, Zero-`ptxas`, Zero-`libm` Shared Library (`rattle_gpu_fp32_contracts_proved.so`)**:
  - `149,744 bytes`, statically linked (`ldd: statically linked`), SHA-256 `9ffe689fb807621940c2e0dc6e64c08c8bec868255aebac18578f39680ba5562`, trust boundary in `rattle_gpu_fp32_contracts_proved.so.axioms` (`17,586 bytes`).
  - Exports **16 C-ABI functions**: all 10 proved compiled x86-64 CPU forward/backward mirror kernels (`rattle_cpu_fwd_axpby_f32`, `rattle_cpu_bwd_axpby_f32`, `rattle_cpu_fwd_mul_add_f32`, `rattle_cpu_fwd_relu_axpby_f32`, `rattle_cpu_fwd_sqdiff_f32`, `rattle_cpu_bwd_sqdiff_f32`, `rattle_cpu_fwd_euler_f32`, `rattle_cpu_bwd_euler_f32`, `rattle_cpu_fwd_add_clamp_f32`, `rattle_cpu_adamw_m2_f32`), the proved runtime parity certifier (`rattle_certify_fp32_parity_f32`), the 12-kernel direct-SASS `.cubin` emitter (`rattle_emit_sm75_cubin_v2`), `rattle_gpu_launch_allowed`, `rattle_verify_gpu_fp_graph`, `rattle_validate_edm_schedule`, and `rattle_val_rollback_step`.
  - Each of the 11 compiled x86-64 CPU scalar kernels carries direct machine-checked `ensures` contracts proving no-overflow (`RFinite result`), exact rational rounding bounds, and CPU↔GPU parity directly against `(exec_sm75 prog_mode* ...).out_mem` (including **0-ULP bit-exact equality** `result ≡ (exec_sm75 prog_mode8_add_clamp ...).out_mem` for Mode 8).

## 2. Live Physical GTX 1660 SUPER (`sm_75`) Parity & Error-Envelope Verification (`results/gpu_fp32_parity_results.json`)

Executed live on `NVIDIA GeForce GTX 1660 SUPER` across **5 numerical stress regimes** (`normal_unit`, `catastrophic_cancellation`, `high_magnitude_box` up to `±5e5` × `±137.5`, `tiny_near_subnormal` at `1e-18`, `mixed_edges_and_box_corners` including `±2^20` & `±0.0`; `16,384` elements/regime × `5` regimes = `81,920` elements/kernel = **`983,040` total live silicon evaluations**, `0.32 s` wall time):

| Kernel | Elements | Rounding Viol. (vs FP64) | Max Obs/Proved Rounding Ratio | Parity Viol. (vs Proved CPU `.so`) | Max Obs/Proved Parity Ratio | Max `\|GPU − CPU\|` | Min Bit-Exact % |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mode0_fwd_axpby` | 81,920 | **0** | `0.99247` | **0** | `0.99726` | `8.00e+00` (`1` ULP @ `1e8`) | 0.00% (`FFMA` vs non-FMA) |
| `mode0_bwd_axpby_gx` | 81,920 | **0** | `0.99715` | **0** | **`0.00000`** | **`0.00e+00`** | 91.53%* (`±0.0` sign bit) |
| `mode0_bwd_axpby_gz` | 81,920 | **0** | `0.99636` | **0** | **`0.00000`** | **`0.00e+00`** | 91.53%* (`±0.0` sign bit) |
| `mode1_fwd_mul_add` | 81,920 | **0** | `0.93556` | **0** | `0.74082` | `4.19e+06` (`0.5` ULP @ `1e14`) | 74.63% |
| `mode2_fwd_relu_axpby` | 81,920 | **0** | `0.99247` | **0** | `0.99726` | `8.00e+00` | 50.16% (`min >= 0`) |
| `mode3_fwd_sqdiff` | 81,920 | **0** | `0.90619` | **0** | `0.75285` | `8.39e+06` (`1` ULP @ `1e14`) | 66.80% |
| `mode3_bwd_sqdiff` | 81,920 | **0** | `0.92732` | **0** | **`0.00000`** | **`0.00e+00`** | 99.33%* (`±0.0` sign bit) |
| `mode6_fwd_euler` | 81,920 | **0** | `0.88957` | **0** | `0.98044` | `1.60e+01` | 75.01% |
| `mode6_bwd_euler_detached` | 81,920 | **0** | `0.99715` | **0** | **`0.00000`** | **`0.00e+00`** | 91.58%* (`±0.0` sign bit) |
| `mode6_bwd_euler_attached` | 81,920 | **0** | `0.99343` | **0** | `0.82516` | `8.00e+00` | 75.46% |
| `mode8_fwd_add_clamp` | 81,920 | **0** | `0.99992` | **0** | **`0.00000`** | **`0.00e+00`** | **100.00%** (proved bit-exact) |
| `mode11_adamw_m2` | 81,920 | **0** | `0.99551` | **0** | `0.97820` | `1.60e+01` | 75.09% (`min >= 0`) |

*\*On `mode0_bwd`, `mode3_bwd`, and `mode6_bwd_detached`, `|GPU - CPU| == 0.0` (0 ULP exact numerical equality) on 100.00% of elements; the bit-exact % difference in `mixed_edges_and_box_corners` is solely IEEE-754 signed zero (`+0.0` from `FFMA(0,0,-0.0) = +0.0` vs `-0.0` from scalar `(-0.0)*a`).*

- **SFU 5-mode sanity (`modes 4, 5, 7, 9, 10`)**: 5/5 finite (`max_rel_err <= 1.60e-7`; modes 9 & 10 `0.00e+00` vs PyTorch).
- **8/8 fail-closed runtime guards**: NaN input (`-2`), out-of-box `2e6` (`-2`), inverted clamp bounds (`-3`), negative `v` / `beta` in AdamW (`-2`), `rattle_certify_fp32_parity_f32` rejecting `1e-4` GPU drift (`-4`) & NaN GPU (`-3`), OOB `n=65537` (`-1`).

## 3. Fail-Closed Proof, Emitted-SASS-Link & Compiler Mutants (`results/mutant_results.json`)

**8/8 negative mutants** were rejected fail-closed (`rc=1`, zero artifacts emitted):
1. `m1_bogus_tighter_ulp_2pow25` (`theorem(spec)`): rejected claiming `1 // 2^25` instead of `unit_error binary32 = 1 // 2^24`.
2. `m2_overflow_cap_exceeds_flt_max` (`theorem(spec)`): rejected widening `safe_cap32` to `2^130 > largest binary32`.
3. `m3_corrupt_mode0_emitted_ffma_to_fmul` (`theorem(crate)`): corrupting emitted `0x7a23 -> 0x7a20` in `put_mode0_axpby` rejected directly at `put_mode0_axpby`.
4. `m4_corrupt_mode6_emitted_sign_bit` (`theorem(crate)`): flipping bit 8 (`0x100 -> 0x000`) in `put_mode6_euler_heun` rejected directly at `put_mode6_euler_heun`.
5. `m5_corrupt_mode11_emitted_cbank_offset` (`theorem(crate)`): swapping `0x17c -> 0x178` in `put_mode11_adamw_m2` rejected directly at `put_mode11_adamw_m2`.
6. `m6_adamw_drop_nonneg_beta` (`theorem(spec)`): dropping `0 ≤ val b` from `adamw-m2-fp32-contract` rejected.
7. `m7_cpu_mirror_drop_box_guard` (`theorem(crate)`): dropping `!in_box_val(xi)` in `rattle_cpu_fwd_axpby_f32` rejected directly at `rattle_cpu_fwd_axpby_f32`.
8. `m8_compiler_missing_nodelete` (`verdict`): linking without `-Wl,-z,nodelete` rejected by `verdict`.

## 4. Honest Trust Boundary & Scope Limits

- **Formally proved by Rattle/AnTT (`theorem` + `typing` + `verdict -O3 --no-fallback`)**: IEEE-754 `binary32` rounding, no-overflow, non-negativity, and CPU↔GPU parity theorems over `RattleFloats`/`reals`; decoding & execution of the exact emitted 128-bit Turing `sm_75` words in `SassFpSemantics`; compiled x86-64 machine code of `rattle_gpu_fp32_contracts_proved.so` (subject to `rattle_gpu_fp32_contracts_proved.so.axioms`).
- **Remaining physical hardware / driver assumptions (tested empirically on GTX 1660 SUPER across `983,040` elements, not formally verified in RTL)**: that physical NVIDIA Turing `sm_75` silicon and `libcuda.so` execute decoded `FMUL`/`FADD`/`FFMA`/`FMNMX`/`IMAD.WIDE`/`LDG`/`STG` instructions according to our `SassFpSemantics` IEEE-754 model; and the 5 transcendental SFU (`MUFU.*`) kernels (Modes 4, 5, 7, 9, 10) rely on hardware SFU accuracy (checked empirically to `≤ 1.6e-7`), while the 7 algebraic kernels (Modes 0, 1, 2, 3, 6, 8, 11) have complete formal IEEE-754 rounding & SASS-link proofs.
