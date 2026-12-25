# Native Rattle GPU Direct `sm_75` Parallel FP32 SASS Compiler, Formal DiffusionBlocks Proofs & `K=16`/`K=32` GPU Scaling Study

## Overview

This branch packages four verified artifacts for Scott's Rattle GPU initiative:

1. **Native Rattle GPU Compiler Architecture (`RATTLE_GPU_NATIVE_DESIGN.md`)**: Blueprint for `rattle/compiler/backend/gpu/` mirroring `x86/`, typed `GpuIr` + AnTT proof verifier, dual lowering (direct Turing `sm_75` / Ampere `sm_86` SASS + multi-SM PTX fallback), zero-PyTorch O(1) `tensor_arena.rt`, and open-driver LibreCUDA / Linux Nova portability.
2. **Single-Source `rattle verdict` Direct `sm_75` Parallel FP32 SASS + ELF64 `.cubin` Compiler (`native_sass_fp32/`)**:
   - Built via `rattle theorem -> rattle typing -> rattle verdict` (**zero `--unproved`**, **zero `ptxas`**, **zero PTX**, **zero Python ELF packer**; only 2 audited libc stdio axioms `getchar`/`putchar` in `rattle_gpu_native_fp32_sass.elf.axioms`).
   - Emits 4 multi-thread parallel FP32 SIMD tensor `.cubin`s (`2,984 B` each, `11,936 / 11,936` bytes bit-for-bit identical to independent `ptxas --gpu-name=sm_75 -O3`), proved 1D grid launch safety guard (`8/8` cases PASS), and `4/4` fail-closed compiler mutants rejected (`rc=1`, blocking `verdict`).
   - **Cross-GPU Turing `sm_75` hardware verification** via `libcuda.so.1` (`cuModuleLoadData` + `cuLaunchKernel`, odd lengths `1..4097` + `1M` FP32 + 256 OOB sentinels, `oob_guard_pass = True`):
     - **GTX 1660 SUPER:** `max_err <= 1.91e-6`, **`287.1–287.7 GB/s`** (`85.4%` of 336 GB/s peak).
     - **GTX 1650:** `max_err <= 3.81e-6`, **`88.7–123.0 GB/s`** (`91.4%` of 134.6 GB/s peak).
3. **Formal Rattle Proof of Sakana Appendix C+E.4+E.5 Invariants (`causal_proof_v2/dblock_causal_proof_v2.rt`)**:
   - Proves 8 total functions (`theorem_rc=0`, `typing_rc=0`): `can_attend_2t` (7 zero-leakage postconditions on the `2T x 2T` clean+noisy causal mask), `p_pass_breakeven` (`p * m < k`), `p_pass_act_vram`, `detached_p_pass_act_vram_o1` (strictly `O(1)` peak VRAM in both `p` and `K`), `edm_denom_safe`, `snr_weight_scaled_ppm` (`0 < w < 1`, `<1%` weight whenever `100*sigma^2 <= sigma_data^2`), `snr_weight_strictly_monotonic`, and `euler_step_nonexpansive`.
   - **8/8 fail-closed mutants rejected (`rc=1`, no `.theorem` emitted).**
   - Runtime zero-leakage check on GPU: `future_leak = 0.00e+00`, `noisy_crosstalk = 0.00e+00`.
4. **Same-Hardware `K=16` & `K=32` Faithful Sakana DiffusionBlocks GPU Studies (`benchmarks/`)**:
   - Executed live on GTX 1660 SUPER using both our verdict direct-SASS `.cubin`s (`1.24M` launches at `K=16`; `1.45M` launches / `214.2B` elements at `K=32`) and Rattle `sm_75` tiled GEMM `.cubin` (`2.49M` launches at `K=16`; `3.46M` launches / `101.7T` MACs at `K=32`).
   - Frozen WikiText-2 byte-LM (`d=128, h=4, ff=256, RoPE, B=16, T=64`, 3 seeds `42, 137, 271`, frozen 6L Reference Teacher `test = 2.90 bpb`).

## Key `K=32` 3-Seed Results (`24.0 s`/seed, GTX 1660 SUPER)

| Arm | Params | Steps | `ms/st` | Peak Act VRAM | Max Late Drift | Test `bpb` (1-step / standard) | `K=32` Euler `det` / `mc4` | Teacher `GenPPL` (`d4`/`r4`) | SPI |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | ---: |
| `standard_32L` | 4.28M | 330.3 | 72.79 | 294.4 MiB | +0.0077 | 2.9730 ± 0.0167 | — | 7.81 (`0.833/0.019`) | 96.8 |
| `looped_k32_bptt` | 201.5K | 326.7 | 73.65 | 263.3 MiB | +0.0031 | 3.0633 ± 0.0125 | — | 8.71 (`0.849/0.018`) | 95.0 |
| `huginn_k32_trunc4` | 201.5K | 767.3 | 31.30 | 38.1 MiB | +0.0394 | 3.1038 ± 0.0538 | — | 8.78 (`0.813/0.021`) | 94.2 |
| `dblock_1pass_mse` | 445.3K | 2,634.7 | **9.11** | 41.3 MiB | **+0.0049** | **2.8050 ± 0.0349** *(1-step)* | 4.2553 / 5.4141 | 28.47 (`0.822/0.034`) | **100.0** |
| `dblock_1pass_snr_ce` | 445.3K | 2,561.3 | 9.37 | **38.2 MiB** | +0.0137 | 3.0417 ± 0.0473 *(1-step)* | 3.9708 / 6.8637 | **9.95** (`0.779/0.074`) | 95.4 |
| `dblock_2pass_detached` | 445.3K | 1,363.0 | 17.62 | **40.2 MiB** *(O(1))* | +0.0150 | 3.5659 ± 0.5375 *(1-step)* | **3.8270** / 6.7884 | 37.86 (`0.934/0.011`) | 85.4 |

### Empirical `K=32` Break-Even (`p * m < 32` & Real Wall-Clock Speedup vs `looped_k32_bptt`)

- **`dblock_1pass_mse` crosses real wall-clock break-even at every threshold (`3/3` seeds):**
  - `<= 4.50`: `m=4.82` (`6.64x` FLOP) · **`1.59x` faster wall-clock** (`0.67s vs 1.07s`)
  - `<= 3.90`: `m=5.64` (`5.67x` FLOP) · **`1.40x` faster wall-clock** (`1.84s vs 2.58s`)
  - `<= 3.40`: `m=5.11` (`6.27x` FLOP) · **`1.56x` faster wall-clock** (`4.81s vs 7.53s`)
  - `<= 3.20`: `m=4.41` (`7.26x` FLOP) · **`1.83x` faster wall-clock** (`7.87s vs 14.39s`; also `1.67x` faster than `huginn_k32_trunc4`'s `13.18s`)
- **Honest scope limits:** Small byte-level scale (`0.2M–4.3M` params, `T=64`, `24 s`/seed). Single-step MMSE (`2.8050 bpb`) must not be conflated with `K=32` multi-step Euler ODE (`4.2553` for 1-pass MSE, improved to `3.9708` by Rattle-proved bounded SNR-CE and `3.8270` by strictly `O(1)`-VRAM detached 2-pass); subword scaling and longer horizons remain future work.
