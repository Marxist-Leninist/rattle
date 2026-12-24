# Rattle AdamW Hot-Loop Optimization (`<= 20` insns/8, Zero Spills) + Formal Step & ISA Proofs

Target: reduce Rattle's fused FP32 AdamW hot loop from **27 instructions / 3 stack spills** per 8 FP32 parameters down to **`<= 22` instructions** with **0 stack spills**, **100% bit-identical updates** against GCC `-O3` and NumPy, and **measured speed no worse than C** — plus formal Rattle proofs and hardware-aware ISA fallback.

## Root Cause Identified in Rattle `-O3` Codegen

Disassembly of the prior scalar-loop Rattle AdamW (`ordered.dis` / `fused.rt`, 26–27 insns/8, 3 stack reloads) revealed two compiler-level causes:
1. **Scalar-tail live-range pinning**: Rattle's auto-vectorizer kept the 6 scalar float argument registers (`xmm0, xmm2..xmm6`) live across the entire AVX2 vector loop to feed the in-function scalar tail. That shrank the usable YMM pool from 16 to 10 registers for a loop needing 12 (9 broadcast constants + 3 live temporaries), forcing 3 stack reloads (`[rsp+0x20/0x40/0xa0]`) per 8 elements.
2. **Blind 4× over-unrolling on naive `Simd<f32, 8>`**: Isolating a single `Simd<f32, 8>` loop dropped the body to 22 instructions / 0 spills for `n <= 32`, but for `n > 32` Rattle `-O3` auto-unrolled 4× simultaneously (`9 + 4×3 = 21 > 16` YMM registers), re-introducing stack spills.
3. **Additional `-O3` ISA finding**: Rattle `-O3` packs 128-bit `Simd<f32, 4>` register pairs using AVX2 `vinserti128`/`vextracti128`, confirming `-O3` requires `x86-64-v3` (AVX2) and older CPUs (e.g. Ivy Bridge `i5-3330`) require an audited non-AVX2 fallback tier.

## Pure Rattle `-O3` Fix (`adamw_opt.rt`, Zero Inline Assembly)

- Isolates the bulk vector loop (`#[inline(never)]`) with a `#[repr(C)]` parameter struct pointer (zero scalar float args live across the loop) and a separate `#[inline(never)]` scalar tail.
- Uses Rattle's native `core::simd::Simd<f32, 8>` + `StdFloat`, **scale=1 byte addressing** (`[reg + rax*1]`), **negative-offset single-register countdown** (`add rax, imm; jne` — eliminating `cmp`), load-first ILP scheduling, and explicit 2×/4× sequential chunking (keeping live temps ≤ 4 YMM registers → **13/16 YMM registers**, **0 stack spills**, **0-byte stack frame**).
- Separately provides a clearly labeled PyTorch-style **hoisted-reciprocal** variant (`step_size = lr/c1`, `inv_c2 = 1/c2`) eliminating 2 of 3 vector divisions per 8 lanes, benchmarked honestly against an equal-algorithm hoisted C baseline.

## Verified Measurements (Intel Xeon Skylake-X, `geth`)

All measurements in `MEASURED.json` (`154/154` 8-step bit-exact parity checks across `n ∈ {1, 7, 8, 15, 16, 17, 31, 32, 33, 64, 256, 4096, 65536, 1048576}`, `5/5` 8-step NumPy FP32 exact parity checks, `10/10` negative guard rejections, exact Linux `ptrace(PTRACE_SINGLESTEP)` retired x86-64 instruction counts, 51/51/31 interleaved rotated wall-clock rounds):

| Kernel | Mode | Static insns/8 | Retired insns/8 (`ptrace`) | Stack spills | `n=4K` med (µs) | `n=64K` med (µs) | `n=1M` med (µs) | Retired (`n=4096`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `old_rattle_ordered` | exact | 26–27 | 26.00 | 3 | 6.98 | 121.25 | 2539.64 | 13,668 |
| `c_exact_avx2` (`gcc -O3 -march=haswell`) | exact | 22.00 | 22.00 | 0 | 6.48 | 113.44 | 2459.60 | 11,334 |
| `c_exact_native` (`gcc -O3 -march=native`) | exact | 22.00 | 22.00 | 0 | 6.36 | 109.99 | 2402.96 | 11,314 |
| **`rattle_exact_x2` (Pure Rattle `-O3`)** | **exact** | **20.00** | **20.00** | **0** | **6.42** | **113.71** | **2440.31** | **10,578** |
| **`rattle_exact_x4` (Pure Rattle `-O3`)** | **exact** | **19.50** | **19.50** | **0** | **6.45** | **111.41** | **2427.49** | **10,322** |
| `c_hoisted_avx2` (`gcc -O3 -march=haswell`) | hoisted | 21.00 | 21.00 | 0 | 5.45 | 95.32 | 2343.83 | 10,820 |
| **`rattle_hoisted_x2` (Pure Rattle `-O3`)** | **hoisted** | **19.00** | **19.00** | **0** | **5.28** | **93.95** | **2269.86** | **10,063** |
| **`rattle_hoisted_x4` (Pure Rattle `-O3`)** | **hoisted** | **18.50** | **18.50** | **0** | **5.25** | **92.44** | **2266.92** | **9,807** |
| `c_exact_avx512` (`-mprefer-vector-width=512`) | exact | 11.00 | 11.00 | 0 | 5.87 | 100.76 | 2307.14 | 5,682 |
| `c_exact_ivybridge` (AVX1 fallback, 0 AVX2 ops) | exact | 32.00 | 32.00 | 0 | 8.34 | 147.84 | 2773.29 | 16,460 |
| `c_exact_sse2` (SSE2 fallback, 0 AVX ops) | exact | 52.00 | 52.00 | 0 | 11.05 | 188.34 | 3325.57 | 26,703 |
| NumPy FP32 baseline (`n=1M`) | exact | — | — | — | — | — | 56,810.00 | — |

- **`rattle_exact_x4`** cuts retired instructions per 8 FP32 elements by **-11.4% vs GCC `-O3`** (`19.50` vs `22.00`) and **-25.0% vs prior Rattle** (`26.00`), with **0 bit diffs** against C and NumPy across 8 steps, and **beats `gcc -O3 -march=haswell` at all three tested sizes** (`4K`, `64K`, `1M`) — **23.4× faster than NumPy**!
- **`rattle_hoisted_x4`** (`18.50` retired insns/8, bit-identical to `c_hoisted_avx2`, `max_abs = 2.98e-8` / `rel_l2 = 1.99e-9` vs exact after 8 steps at 1M) **beats hoisted C, exact C, and even AVX-512 exact C at 1M** (`2.267 ms`, **25.1× faster than NumPy**).
- Static opcode audit verified **0** forbidden AVX2/FMA/BMI/ZMM opcodes in `c_exact_ivybridge` and **0** forbidden AVX/YMM/ZMM opcodes in `c_exact_sse2`.

## Formal Rattle Proofs (`main.rt` + `AdamWSteps.antt`)

Machine-checked end-to-end via pinned standalone toolchain (`rattle theorem` → `rattle typing` → `rattle verdict`, native `bench.elf` exit code `42`):
- `bench.theorem` sha256 `8a16ac2acc4f04071d106640bd5187ea13126843e4b8cceb93005bd28ce37609`
- `bench.typing` sha256 `cfa77d370493dd42945f7648bbe824b1423e54f12115ff4413813b9b8ed4deab`
- `bench.elf` sha256 `ae6e80bb46a1c3fb08cb300b32e1d86b6e3ea1ac9a2fb4bfa97ba8f9d94fa73b` (exit `42`)
- **`main.rt` (`#[total]`)**: proves `span_bytes`, `disjoint_spans`, `partition_exact`, `register_budget` (exact register-pressure spill lower bound), `insns_per_32`, and `select_isa_tier` (Never-SIGILL hardware-aware ISA safety & fallback).
- **`AdamWSteps.antt` (`RattleAssembly.Machine`)**: proves `LeastSteps 2` x86-64 optimality for `add rax, 64` and `lea rdi, [rdi + r8*4]` (beating 3-step naive equivalents), plus unbounded-`ℕ` hot-loop step separations (`78*k < 88*k`, `80*k < 88*k`, `78*k + 30*k == 108*k`, `74*k < 84*k`) and the pinned-arg spill lower bound.
- **4/4 negative mutants rejected (`RC=1`)**: `mutant_spill_bound.rt`, `mutant_unsafe_isa.rt`, `mutant_bad_partition.rt`, and `AdamWStepsBad.antt`.

## Honest Scope & Limits

- `main.rt` and `AdamWSteps.antt` are formally proved through `rattle theorem` + `rattle typing` + `rattle verdict`.
- The C-ABI shared library `adamw_opt.so` is linked with `rattle link --unproved` against prebuilt `core.rto` (for foreign-ABI benchmarking) and verified via exhaustive runtime parity + `ptrace` tracing; whole-program foreign-pointer floating-point refinement remains open.
- Measured on Xeon Skylake-X (`geth`); Ivy Bridge physical timing (`i5-3330`) was not disturbed during its live Counts 13B serving/upload and is verified via static opcode audit + x86-64 runtime parity.
