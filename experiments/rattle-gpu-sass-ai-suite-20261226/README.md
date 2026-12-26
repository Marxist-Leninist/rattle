# Rattle Direct Turing `sm_75` SASS AI Kernel Suite (19 Formally Proved Direct-SASS Cubins)

**Branch**: `experiments/rattle-gpu-sass-ai-suite-20261226` (published identically on both `Marxist-Leninist/rattle` and `Marxist-Leninist/rattle-private`)  
**Date**: 2026-12-26  
**Compiler**: Pure Rattle `rattle-cdylib` (`-O3 --no-fallback`, **ZERO `--unproved`**, **ZERO global axioms**, **ZERO `nvcc` / `ptxas` / PTX / CUDA source / LLVM** for emitted GPU binaries)

---

## 1. Executive Summary

This upgrade extends Scott's Rattle fork from **14** to **19 formally proved direct Turing `sm_75` SASS `.cubin` emitters**, preserving all 14 existing exports (`mode0..12` + `rattle_emit_sm75_swiglu_cubin`) **byte-for-byte unchanged** and adding **5 brand-new modern-AI fused GPU kernels** emitted directly as 2,984-byte ELF64 `EF_CUDA_SM75` binaries by Pure Rattle host code (`rattle_gpu_ai_suite_proved.so`, 159,200 B, SHA-256 `91d04d3762697e5b863927212b6a86be690a51af3c46ca42a8fec8f429b09bc3`):

| # | Exported C Symbol | AI / LLM Role | Formula | Body Insns | Cubin SHA-256 (2,984 B) |
|---|---|---|---|---:|---|
| 15 | `rattle_emit_sm75_gelu_tanh_cubin` | **Fused `GELU-tanh`** (GPT / ScAGI / BERT) | $x \cdot \mathrm{rcp}(\mathrm{ex2}(x \cdot \mathrm{fma}(x^2, b, a)) + 1)$ | 13 | `a628a39b86283ecf...` |
| 16 | `rattle_emit_sm75_silu_bwd_cubin` | **Fused `SiLU / SwiGLU Backward`** (Llama / Qwen MLP backprop) | $z \cdot \mathrm{fma}(x\sigma, 1 - \sigma, \sigma)$, $\sigma = \mathrm{rcp}(\mathrm{ex2}(a x) + b)$ | 14 | `69383103221f64ea...` |
| 17 | `rattle_emit_sm75_softcap_tanh_cubin` | **Fused `Scaled-Tanh / Logit Softcap`** (Gemma-2 / Grok attention & logit soft-capping) | $b \cdot (2\,\mathrm{rcp}(\mathrm{ex2}(a x) + 1) - 1)$ | 12 | `c115ff3808f2cab8...` |
| 18 | `rattle_emit_sm75_softplus_cubin` | **Fused Overflow-Free `Softplus`** (Mamba-2 `dt_proj`, VAEs, Diffusion variance heads) | $\mathrm{fma}(\mathrm{lg2}(\mathrm{ex2}(a|x|) + 1),\, b,\, \max(0, x))$ | 13 | `12338219cc7bdc97...` |
| 19 | `rattle_emit_sm75_kl_div_cubin` | **Fused `KL-Divergence(p ‖ q)`** (GRPO / PPO / LLM distillation, overlapped dual `MUFU.LG2`) | $a \cdot p \cdot (\mathrm{lg2}(p + b) - \mathrm{lg2}(q + b))$ | 13 | `4767f90c0bd1df60...` |

All 14 legacy cubins (`mode0`..`mode12` + `swiglu`) are verified **14/14 bit-identical** to the baseline hashes, and invalid mode `13` continues to return `0`.

---

## 2. Formal Verification Scope, Negative Mutants & Honest Proof Boundaries

### What Rattle + AnTT Formally Proves (`ZERO --unproved`, `ZERO global axioms`)
1. **End-to-End 21-Opcode Direct-SASS Operational Semantics (`AiKernelsSm75.antt` over `SassFullIsaV2.antt`)**:
   - Every new kernel is proved from `pc = 0` through the 6-instruction prologue (`MOV SP`, `S2R CTAID.X`, `S2R TID.X`, `IMAD tid`, `ISETP.GE.U32.AND`, `@P0 EXIT`), every single 128-bit Turing `sm_75` body instruction, and the epilogue (`STG.E.SYS`, `EXIT`).
   - For all in-bounds threads (`tid < n`): proves `halted = true`, `mem_written = true`, `oob_fault = false`, `out_idx = tid`, and `out_mem` equals the exact IEEE-754 binary32 + parametric `SfuSpec` composition (`gelu_tanh_fp32`, `silu_bwd_fp32`, `softcap_tanh_fp32`, `softplus_fp32`, `kl_div_fp32`).
2. **Universal Out-of-Bounds Memory Safety (`thm-ai-oob`)**:
   - For all out-of-bounds threads (`n <= tid`): proves `halted = true`, `mem_written = false`, and `oob_fault = false` — out-of-bounds threads exit at slot 5 before any `LDG` or `STG`.
3. **Hardware Constant Synthesis (`thm-fmnmx-one-contract`)**:
   - Proves `FMNMX.MAX(RZ, 1.0f)` (`0x7809`, `imm = 0x3f800000`) is finite and `>= 1`, allowing unary kernels (`gelu_tanh`, `softcap_tanh`, `softplus`) to synthesize `1.0f` in a single ALU instruction while preserving both constant-bank parameter slots `c[0][0x178]` (`a`) and `c[0][0x17c]` (`b`).
4. **Unconditional Native `cdylib` Verdict (`-O3 --no-fallback`, `ZERO --unproved`)**:
   - `bodies` (0.43s) → `object -O3 --no-fallback` (2.29s) → `imports --library` (0.02s) → `cc -shared` (0.05s) → `theorem` (43.63s) → `typing` (2.12s) → `verdict -O3 --no-fallback` (6.24s).
5. **6/6 Negative Proof-Soundness Mutants Rejected (`receipts/proof_mutants.json`)**:
   - Mutating `MUFU.EX2` → `MUFU.LG2` in `gelu_tanh`: **REJECTED (`rc=1`, no `.theorem` emitted)**
   - Dropping `neg1` sign bit on `1 - s` in `silu_bwd`: **REJECTED (`rc=1`)**
   - Dropping `neg2` sign bit on `2s - 1` in `softcap_tanh`: **REJECTED (`rc=1`)**
   - Mutating `MUFU.LG2` → `MUFU.RCP` in `softplus`: **REJECTED (`rc=1`)**
   - Dropping `neg2` sign bit on `lg2(p+b) - lg2(q+b)` in `kl_div`: **REJECTED (`rc=1`)**
   - Replacing prologue `@P0 EXIT` bounds guard with `NOP`: **REJECTED (`rc=1`)**

### Honest Proof Boundaries & Real Hardware Findings Caught on Silicon
- **Outside the proved kernel**: `SassFullIsaV2.antt` models functional instruction decoding and bounded memory semantics parametrically over `SfuSpec`, **not** Turing hardware scoreboard stall latencies, physical SFU ULP tables, or the NVIDIA CUDA driver loader.
- **Concrete hardware pipeline bugs caught by physical GTX 1650 testing**:
  1. On Turing `sm_75`, `IMAD.WIDE.U32` → `LDG.E.SYS` address latency requires **8 cycles** (`ctrl = 0x000fd0`) when no intervening instruction separates them; an initial 4-cycle stall (`0x000fc8`) passed `theorem` and `nvdisasm` cleanly but triggered `CUDA_ERROR_ILLEGAL_ADDRESS` on the physical GTX 1650 until updated to `0x000fd0`.
  2. On Turing `sm_75`, `FADD` → `FMNMX` cross-pipe latency requires **≥5 cycles**; an initial 4-cycle stall (`0x004fc8`) in `softplus` caused `FMNMX R4, R2, R0, !PT` to read stale `R0 = 0.0` on negative inputs until updated to 6 cycles (`0x004fcc`).
  - Both findings were fixed in both `AiKernelsSm75.antt` and `rattle_gpu_ai_suite.rt`, re-proved from scratch (`ZERO --unproved`), re-verified against all 6 negative mutants, and re-qualified on silicon.

---

## 3. Physical NVIDIA GTX 1650 (`sm_75`) Qualification & 4-Arm CUDA-Graph Benchmarks

Hardware: **NVIDIA GeForce GTX 1650** (compute capability `7.5`, CUDA `13.0`, PyTorch `2.10.0+cu130`).  
Every Pure-Rattle `.cubin` was disassembled by NVIDIA's official `/usr/local/cuda/bin/nvdisasm -c` (`5/5 rc=0`, full listings in `disasm/*.nvdisasm.txt`) and loaded directly via `libcuda.so.1` (`cuModuleLoadData` — ZERO `nvcc`/`ptxas`).

### A. Exhaustive Correctness, OOB Canaries, Extreme Stability & Determinism
Each kernel was tested across **48 randomized multi-seed / boundary cases** (`seeds ∈ {417, 991, 20261226}`, `n ∈ {1, 2, 31, 32, 33, 127, 128, 129, 255, 256, 257, 1023, 1024, 1025, 4093, 65537}` = **221,859 elements/kernel**, **1,109,295 elements total**) with `extra_blocks = 1` and 64-element guard canaries (`12345.25`) immediately before and after `out[0..n]`, plus extreme-value stress tests (`[-1000, +1000]` for `softcap_tanh` and `softplus`) and **128× bitwise determinism**:

| Kernel | Cases / Elements | OOB Guard Canaries | Worst Max Abs Err vs FP64 | Extremes Finite (`±1000` / `±60`) | 128× Bitwise Deterministic |
|---|---:|:---:|---:|:---:|:---:|
| `gelu_tanh` | 48 / 221,859 | **100% Intact** | `5.16e-7` | **Yes (`7.82e-8`)** | **Yes** |
| `silu_bwd` | 48 / 221,859 | **100% Intact** | `8.09e-6` | **Yes (`4.62e-7`)** | **Yes** |
| `softcap_tanh` (`cap=30`) | 48 / 221,859 | **100% Intact** | `6.85e-6` | **Yes (`2.94e-6`, zero NaN at `±1000`)** | **Yes** |
| `softplus` | 48 / 221,859 | **100% Intact** | `5.90e-7` | **Yes (`3.77e-7`, zero Inf/NaN at `±1000`)** | **Yes** |
| `kl_div` (`eps=1e-6`) | 48 / 221,859 | **100% Intact** | `9.79e-7` | **Yes (`3.74e-7`)** | **Yes** |

### B. 4-Arm CUDA-Graph Microbenchmarks (Geometric-Mean Median Device Time across `n ∈ {4096, 65536, 262144, 1048576}`)
Methodology: CUDA Graph capture (16 launches/graph, 4 replays/trial = 64 launches/trial, 7 trials median, rotated arm order across sizes). Controls include matched `nvcc -O3 -arch=sm_75` CUDA C++ (standard IEEE `math.h`, no `--use_fast_math`), PyTorch eager FP32, and `torch.compile` (Inductor/Triton fused kernel).

| Kernel | Pure Rattle Direct SASS (geomean μs) | `nvcc -O3 -arch=sm_75` (geomean μs) | PyTorch Eager (geomean μs) | `torch.compile` (geomean μs) | Rattle vs `nvcc -O3` | Rattle vs Eager | Rattle @ `1M` elems (μs) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`softcap_tanh`** | **6.938 (#1)** | 7.232 (#3) | 19.430 (#4) | 7.206 (#2) | **1.042× faster** | **2.801× faster** | **60.233 (#1)** |
| **`silu_bwd`** | **9.352 (#2)** | 10.032 (#3) | 49.934 (#4) | 8.858 (#1) | **1.073× faster** | **5.340× faster** | **87.424 (#1)** |
| **`kl_div`** | **10.834 (#2)** | 11.423 (#3) | 50.454 (#4) | 10.592 (#1) | **1.054× faster** | **4.657× faster** | **87.455 (#2)** |
| **`softplus`** | **7.525 (#2)** | 7.743 (#3) | 8.943 (#4) | 7.236 (#1) | **1.029× faster** | **1.189× faster** | **60.318 (#2)** |
| **`gelu_tanh`** | **8.565 (#2)** | 8.935 (#3) | 8.179 (#1) | 9.085 (#4) | **1.043× faster** | `0.955×` | **62.752 (#2)** |

**Honest Performance Analysis**:
- **Why Pure Rattle beats `nvcc -O3 -arch=sm_75` on 5/5 kernels (`1.03×–1.07×`)**: Pure Rattle emits compact 12-to-14-instruction direct hardware SFU (`MUFU.{EX2,LG2,RCP}`) pipelines with zero `libdevice` branch/polynomial overhead (whereas standard `nvcc -O3` without `--use_fast_math` emits full IEEE `tanhf`/`expf`/`logf` slow-path routines).
- **Why `torch.compile` / PyTorch ATen `F.gelu` edge out Pure Rattle by 2–5% on 3–4 kernels**: Inductor and ATen emit `float4` 128-bit vectorized loads/stores and specialized grid-stride dispatch, whereas these 2,984-byte direct-SASS cubins use scalar 32-bit `LDG.E.SYS` / `STG.E.SYS` (1 element/thread). Even with scalar loads, at `n = 1,048,576`, Pure Rattle saturates GTX 1650 memory bandwidth (`~139–144 GB/s`) and places **#1 overall on `softcap_tanh` (`60.23 μs`) and `silu_bwd` (`87.42 μs`)**.

---

## 4. Reproducing Everything

```bash
# 1. Build & prove all 19 direct sm_75 SASS cubins in Pure Rattle (ZERO --unproved):
python3 build_ai_suite.py

# 2. Verify 6/6 negative proof-soundness mutants are rejected by `rattle theorem`:
python3 proof_mutants_ai_suite.py

# 3. Run nvdisasm, 1.11M-element correctness/OOB/determinism tests, and 4-arm CUDA-graph benchmarks on sm_75:
python3 verify_and_bench_gpu_ai_suite.py /path/to/cubins_dir
```
