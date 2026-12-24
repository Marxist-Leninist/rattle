# Rattle Packed-Sign4 GPU Kernel Upgrade & Matched `sm_75` Hardware Qualification

## Summary

This branch extends Rattle's typed PTX IR backend (`rattle/experiments/gpu-ptx-backend/`) to emit and qualify packed 4-bit sign weight expansion kernels (`±1.0` per nibble, 2 weights per byte) targeting Turing `sm_75` without any `Inst::Raw` escape hatches.

### What Was Upgraded
1. **Typed PTX IR (`src/lib.rt`, `src/main.rt`)**:
   - Added 10 typed instructions: `OrB32`, `OrB32Imm`, `XorB32Imm`, `MovPackB64`, `LdGlobalU16`, `LdGlobalV2U32`, `StGlobalV4U32`, `StGlobalV4U32Off`, `StGlobalCsV4U32`, `StGlobalCsV4U32Off`.
   - Removed the need for `Inst::Raw("mov.b64 ...")`; all 13 packed-sign4 kernels in `src/sign4_gpu.rt` emit strictly typed IR.
   - Added `--sign4-sm75` CLI flag to `src/main.rt` while preserving all existing PTX/CPU verification flags (`--cpu-test`, `--dyadic-sm75`, `--dyadic-backward-sm75`, `--adamw-sm75`).
2. **13 Packed-Sign4 `sm_75` Kernels (`src/sign4_gpu.rt`)**:
   - `rattle_sign4_byte1_{f32,bf16,f16}`: 1 byte -> 2 weights (arbitrary lengths, tail pass, misaligned fallback).
   - `rattle_sign4_vec2_f32`: 2 bytes (`ld.global.u16`) -> 4 FP32 weights via one 128-bit `st.global.v4.u32` (14 regs).
   - `rattle_sign4_vec4_{f32,bf16,f16}`: 4 bytes (`ld.global.u32`) -> 8 weights via 1–2× 128-bit `st.global.v4.u32` (16–18 regs).
   - `rattle_sign4_vec8_{f32,bf16,f16}` and streaming `rattle_sign4_vec8_cs_{f32,bf16,f16}`: 8 bytes (`ld.global.v2.u32`) -> 16 weights via 2–4× 128-bit `STG.E.128` / `STG.E.EF.128` (20–26 regs).
   - All 13 kernels assembled with `ptxas 12.8 -arch=sm_75 -O3` with **0 bytes stack frame, 0 spills** (8–26 registers vs Triton's 32–44 registers).
3. **Formal Contracts & Negative Mutants (`src/sign4_gpu_verify.rt`, `proofs/Sign4Gpu.antt`, `prove_sign4_local.sh`)**:
   - 19 `#[total]` contracts proved by `rattle theorem` + `rattle typing`: exact IEEE-754/BF16/FP16 sign encodings, 2-weight packing, little-endian `u16`/`u32` byte-lane decomposition, thread-index overflow freedom, in-bounds destination offsets, strict inter-thread write disjointness (`tid1 < tid2 => end(tid1) <= start(tid2)`), exact bulk+tail partition coverage, and host launch-guard non-overlap/alignment invariants.
   - 3 deliberately broken negative mutants (inverted sign polarity, off-by-one tail partition offset, dropped destination alignment check) verified rejected (`RC=1`, empty `.theorem`).

## Measured Hardware Qualification (`NVIDIA GeForce GTX 1660 SUPER`, `sm_75`)

- **Software**: PyTorch `2.9.1+cu128`, CUDA `12.8`, Triton `3.5.1`, `ptxas 12.8.93`
- **Admission**: idle `0%` GPU util, `24°C` before / `28°C` after, `4351 MiB` free VRAM
- **Measured hardware D2D `cudaMemcpy` ceiling** (32 MiB copy = 64 MiB traffic): **291.80 GB/s** (`0.2300 ms`)
- **Negative host guards**: `8/8` invalid/overlapping/misaligned inputs rejected before kernel launch
- **Bit-exact parity (`view(uint8)` SHA-256 / tensor equality)**: `100%` exact across all 15 edge/tail sizes (`n = 1..4097`, including all 256 byte values `0..255`), misaligned `src_ptr % 4 == 1` auto-fallback, and all large shapes up to `n = 16,777,216` bytes (`33,554,432` weights) across FP32, BF16, and FP16.

### Interleaved CUDA Event Benchmark (15 rotated trials × 10–50 repeats)

| Size (`n` bytes / weights) | Dtype | Stock Triton `baseline4` | Staged Triton `paired4` | Rattle `byte1` | Rattle `vec4` | Best Rattle | Speedup vs Base / Pair | Eff. BW (% D2D) |
|---:|---|---:|---:|---:|---:|---|---:|---:|
| 4,096 B (8,192 w) | FP32 | 0.0144 ms | 0.0177 ms | 0.0123 ms | **0.0120 ms** | `rattle_vec4` | **1.20× / 1.47×** | launch-bound |
| 4,096 B (8,192 w) | BF16 | 0.0146 ms | 0.0179 ms | 0.0125 ms | **0.0121 ms** | `rattle_vec4` | **1.21× / 1.48×** | launch-bound |
| 4,096 B (8,192 w) | FP16 | 0.0144 ms | 0.0176 ms | 0.0121 ms | **0.0120 ms** | `rattle_vec8`/`vec4` | **1.20× / 1.47×** | launch-bound |
| 4,194,304 B (8.39M w) | FP32 | 0.1699 ms | 0.1433 ms | **0.1406 ms** | 0.1411 ms | `rattle_byte1` (8 regs) | **1.21× / 1.02×** | **268.6 GB/s (92.0%)** |
| 4,194,304 B (8.39M w) | BF16 | 0.0833 ms | 0.0801 ms | 0.1148 ms | **0.0781 ms** | `rattle_vec4` (16 regs) | **1.07× / 1.03×** | **268.4 GB/s (92.0%)** |
| 4,194,304 B (8.39M w) | FP16 | 0.0833 ms | 0.0801 ms | 0.1147 ms | **0.0781 ms** | `rattle_vec4` (16 regs) | **1.07× / 1.03×** | **268.6 GB/s (92.0%)** |
| 16,777,216 B (33.55M w) | FP32 | 0.6902 ms | 0.5682 ms | **0.5577 ms** | 0.5592 ms | `rattle_byte1` (8 regs) | **1.24× / 1.02×** | **270.8 GB/s (92.8%)** |
| 16,777,216 B (33.55M w) | BF16 | 0.3293 ms | 0.3156 ms | 0.4519 ms | **0.3074 ms** | `rattle_vec4` (16 regs) | **1.07× / 1.03×** | **272.9 GB/s (93.5%)** |
| 16,777,216 B (33.55M w) | FP16 | 0.3292 ms | 0.3156 ms | 0.4518 ms | **0.3074 ms** | `rattle_vec4` (16 regs) | **1.07× / 1.03×** | **272.9 GB/s (93.5%)** |

### Key Finding & Honest Scope Limits
- **Why vectorization mattered on BF16/FP16**: Unvectorized `rattle_byte1` (`LDG.E.U8` + 4B `STG.E`) was 43% slower than Triton on BF16/FP16 (`0.4519 ms` vs `0.3156 ms` at 33.55M weights). Upgrading Rattle's typed IR to emit `ld.global.u32` + 128-bit `st.global.v4.u32` (`rattle_vec4`) accelerated BF16/FP16 by **1.47×**, beating both stock Triton (`1.07×`) and staged Triton (`1.03×`) while reaching **93.5% of measured hardware D2D `cudaMemcpy` bandwidth** (`272.9 / 291.8 GB/s`) with half the registers (`16` vs `32`).
- **Why `rattle_byte1` won on FP32**: Each FP32 thread already writes 8 bytes (`STG.E.64`, 256B/warp) with just 8 registers and 32 SASS instructions, hitting **92.8% of D2D memcpy** (`270.8 GB/s`, `1.24×` faster than stock Triton). Wider `vec8` (64B/thread = 2048B/warp) regressed (`0.659 ms`), confirming 16B/thread (`vec4` BF16/FP16) and 8–16B/thread (`byte1`/`vec4` FP32) are optimal on Turing `sm_75`.
- **Scope limits**:
  - Formal proofs in `src/sign4_gpu_verify.rt` cover pure integer/bit-encoding, indexing, disjointness, partitioning, and launch-guard arithmetic — they do **not** formally prove PTX lowering, `ptxas`, or the NVIDIA CUDA driver.
  - Because standalone unpacking already runs at **92.0%–93.5% of raw D2D memcpy bandwidth**, further end-to-end training speedups require **fusing** packed-sign4 unpacking into the matmul/linear consumer rather than speeding up standalone materialization.
  - Measurements are standalone kernel benchmarks on `GTX 1660 SUPER` (`sm_75`), not full-trainer throughput claims.
