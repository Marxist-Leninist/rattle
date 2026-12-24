# Fused Rattle Typed-IR `sm_75` Packed-Sign4 Linear Layers (`Y = X @ W_sign4^T`) & 3-Stage Bottleneck Resolution

This experiment extends `rattle/experiments/gpu-ptx-backend` (building directly on `experiments/gpu-ptx-sign4-hybrid-sm75-20261224`) to **diagnose, formally verify, and resolve all three hardware bottlenecks** on a real packed-sign4 Transformer linear layer (`Y = X @ W_sign4^T`) on Turing `sm_75` silicon (GTX 1660 SUPER, TU116).

Every emitted GPU kernel uses **only typed Rattle PTX IR instructions** (`0` instances of `Inst::Raw` in `src/sign4_fused_gpu.rt`).

## Three-Stage Bottleneck Diagnosis & Resolution

| Stage | Bottleneck | Measured Symptom (`sm_75`) | Rattle Resolution | Formally Proved Contract (`src/sign4_fused_verify.rt`) | Measured Win (GTX 1660 SUPER) |
|---|---|---|---|---|---|
| **Stage 1** | **GDDR6 Memory Bandwidth & Staging VRAM** | Unfused unpack + cuBLAS writes & re-reads unpacked weights (`365.6 MiB` FP32 / `193.6 MiB` BF16 vs `21.6 MiB` packed for `4096x11008`, plus `86-172 MiB` staging VRAM) | Fuse packed-sign4 decoding directly into the dot-product kernel (unpacked weights live only in registers, `0 MiB` staging VRAM) | `fused_traffic_bytes`, `unfused_staging_vram`, `traffic_saved_by_fusion`, `classify_bottleneck`, `bottleneck_floor` | `B=1` `11008x4096`: `1.520 ms` (Triton FP32) / `0.711 ms` (Rattle BF16) → **`0.147 ms`** (`4.85x` vs BF16, `10.37x` vs Triton FP32) |
| **Stage 2** | **L1/LSU Cache-Line Wavefront Replays** | Exposed inside v1 fused kernels: stride-64B `vec8` slowed **1.89x** (`0.147 -> 0.278 ms`), and `B=4` (`8` stride-32B `LDG.E.128`) slowed **3.72x** (`0.147 -> 0.548 ms`, only `41 GB/s`), burying ALU differences | Cooperative coalesced `LDG.E.32` of `X` into **double-bijective shared memory** `xs[b*288 + j*36 + g]` (**0 read AND 0 write bank conflicts**) + `R=2` rows/warp register reuse (**32x fewer L1 `X` wavefronts**) | `smem_transpose_word_index`, `smem_read_bank_conflict_free`, `smem_write_bank_conflict_free`, `l1_wavefront_reduction_factor` (+ negative mutant `mutant_bank` rejecting stride `36 -> 32`) | `B=1` `11008x4096`: `0.1466 ->` **`0.1002 ms`** (**`1.46x` vs v1**, `225.7 GB/s`); `B=4` `11008x4096`: `0.5514 ->` **`0.2185 ms`** (**`2.52x` vs v1**, **`1,651 GFLOP/s`**) |
| **Stage 3** | **ALU Instruction Pipeline Crossover** | Once GDDR6 and L1 bottlenecks are removed, per-weight op count (`XOR`: `1 + 2B` ops vs `FFMA`: `2 + B` ops) becomes visible | Multiply-free IEEE-754 `XOR`-sign (`LOP3` + `FADD`) for `B=1` (`3` ops, 31 regs); `FFMA` for `B>=2` (`6` vs `9` ops at `B=4`, 328 vs 376 SASS) | `sign_xor_f32_bits`, `sign_xor_involutive`, `select_compute_op_crossover` (`B=1 -> XOR`, `B>=2 -> FFMA`) | At `B=1`: `XOR` beats `FMA` on all 4 shapes; at `B=4` (v2 L1-cleared): `smem_r2_fma` beats `smem_r2_xor` on **all 4 shapes** (`1.014x-1.020x`, matching 328 vs 376 SASS) |

## Formal Verification Summary (`prove_sign4_fused_local.sh`)

- **Positive proofs**: `rattle theorem` (`7.72 s`, `447.7 MiB` peak RSS) + `rattle typing` (`2.80 s`, `241.1 MiB` peak RSS) — **16/16 `#[total]` contracts proved**, covering IEEE-754 bit-31 sign flip & involutivity, fused traffic & staging VRAM elimination, 3-way Roofline `classify_bottleneck` & `bottleneck_floor`, double-bijective `b*288 + j*36 + g` zero read & zero write shared-memory bank conflicts, exact `32x` L1 wavefront reduction, `B=1` vs `B>=2` ALU op crossover, and warp/row/batch byte-offset bounds.
- **Negative mutants (4/4 rejected with `RC=1` and zero `.theorem` output)**:
  1. `mutant_roofline`: drops `t_compute >= t_mem` check → rejected at `classify_bottleneck-returns-clause-compute_dom`.
  2. `mutant_xor`: corrupts bit-31 mask (`+2147483649`) → rejected at `sign_xor_f32_bits-returns-clause-bound`.
  3. `mutant_row`: off-by-one row overlap (`g + 1`) → rejected at `row_group_byte_offset-returns-clause-in_row`.
  4. `mutant_bank`: drops conflict-free stride `36 -> 32` → rejected at `smem_write_bank_conflict_free-returns-clause-zero_write_conflicts`.

## Compiled `sm_75` Machine Code (`ptxas 12.8.93 -arch=sm_75 -O3 -v` + `cuobjdump`)

All 8 kernels assemble with **`0` bytes stack frame, `0` spill stores, `0` spill loads**:

| Kernel | Regs | Smem (B) | Total SASS | `LDG` | `LDS` | `STS` | `LOP3` | `FADD` | `FFMA` | `BAR` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `rattle_sign4_gemv_fma` (v1, B=1) | 56 | 0 | 384 | 24 | 0 | 0 | 138 | 5 | 64 | 0 |
| `rattle_sign4_gemv_xor` (v1, B=1) | 56 | 0 | 320 | 24 | 0 | 0 | 74 | 69 | 0 | 0 |
| `rattle_sign4_gemv_vec8_xor_4acc` (v1 diagnostic) | 36 | 0 | 112 | 5 | 0 | 0 | 20 | 24 | 0 | 0 |
| **`rattle_sign4_gemv_smem_r2_xor` (v2, B=1)** | **31** | **1,152** | **152** | **3** | **8** | **1** | **20** | **26** | **0** | **2** |
| `rattle_sign4_gemm_b4_fma` (v1, B=4) | 59 | 0 | 160 | 9 | 0 | 0 | 19 | 20 | 32 | 0 |
| `rattle_sign4_gemm_b4_xor` (v1, B=4) | 58 | 0 | 184 | 9 | 0 | 0 | 42 | 52 | 0 | 0 |
| **`rattle_sign4_gemm_b4_smem_r2_fma` (v2, B=4)** | **44** | **4,608** | **328** | **6** | **32** | **4** | **36** | **40** | **64** | **2** |
| `rattle_sign4_gemm_b4_smem_r2_xor` (v2, B=4) | 45 | 4,608 | 376 | 6 | 32 | 4 | 82 | 104 | 0 | 2 |

## Real Hardware Qualification (`NVIDIA GeForce GTX 1660 SUPER`, `sm_75`, 15 Interleaved Trials)

### Correctness & Safety
- **Host guards**: 6/6 negative cases rejected (`empty_m`, `bad_k_mult_vec4`, `bad_k_mult_vec8`, `wrong_x_len`, `wrong_batch_shape`, `cpu_tensor`).
- **Exact integer parity**: **15/15 bit-identical** against FP64 reference across both aligned all-256-byte patterns (`32x512`, all 8 kernels) and unaligned odd tails (`31x536`, non-multiple-of-16 `M` and non-multiple-of-256 `K`, all 7 applicable kernels).
- **Continuous FP32 parity**: all 8 kernels across all 4 Transformer shapes match FP64 reference with `max_abs_err <= 1.53e-4` and `rel_l2_err <= 3.47e-7`.

### `B = 1` GEMV (Median Latency in ms; lower is better)

| Shape (`M x K`) | Unfused Triton+cuBLAS FP32 | Unfused Rattle+cuBLAS FP32 | Unfused Rattle+cuBLAS BF16 | v1 Fused `gemv_xor` | v1 Diag `vec8_4acc` | **v2 Fused `smem_r2_xor`** | vs Fastest Unfused (BF16) | vs Triton FP32 | vs v1 Fused | Effective BW | Staging VRAM Saved (FP32 / BF16) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `2048x2048` | 0.1470 | 0.1440 | 0.0756 | 0.0215 | 0.0374 | **0.0189** | **4.00x** | **7.77x** | 1.14x | 111.7 GB/s | 16 / 8 MiB |
| `4096x4096` | 0.5664 | 0.5032 | 0.2683 | 0.0571 | 0.1062 | **0.0417** | **6.44x** | **13.59x** | 1.37x | 202.1 GB/s | 64 / 32 MiB |
| `4096x11008` | 1.5936 | 1.4112 | 0.7167 | 0.1469 | 0.2780 | **0.1211** | **5.92x** | **13.16x** | 1.21x | 186.6 GB/s | 172 / 86 MiB |
| `11008x4096` | 1.5204 | 1.3384 | 0.7108 | 0.1466 | 0.2766 | **0.1002** | **7.10x** | **15.18x** | **1.46x** | **225.7 GB/s** | 172 / 86 MiB |

### `B = 4` Small-Batch GEMM (Median Latency in ms; lower is better)

| Shape (`M x K`) | Unfused Rattle+cuBLAS FP32 | Unfused Rattle+cuBLAS BF16 | v1 Fused `b4_fma` | v2 Fused `b4_smem_r2_xor` | **v2 Fused `b4_smem_r2_fma`** | vs Fastest Unfused | vs BF16 Unfused | vs v1 Fused | `FMA` vs `XOR` (v2) | Achieved Compute |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `2048x2048` | 0.1393 | 0.3226 | 0.0566 | 0.0253 | **0.0249** | **5.60x** (FP32) | 12.96x | 2.27x | 1.014x | 1,348 GFLOP/s |
| `4096x4096` | 0.5236 | 0.9221 | 0.2087 | 0.0871 | **0.0857** | **6.11x** (FP32) | 10.77x | 2.44x | 1.017x | 1,567 GFLOP/s |
| `4096x11008` | 1.3900 | 1.0514 | 0.5479 | 0.2288 | **0.2245** | **4.68x** (BF16) | 4.68x | 2.44x | 1.019x | 1,607 GFLOP/s |
| `11008x4096` | 1.3833 | 2.3478 | 0.5514 | 0.2228 | **0.2185** | **6.33x** (FP32) | 10.74x | **2.52x** | 1.020x | **1,651 GFLOP/s** |

*Note on TU116 baselines*: GTX 1660 SUPER (`sm_75` TU116) does not include Tensor Cores, so PyTorch/cuBLAS `BF16` and `FP16` matmul fall back to slower kernels on some `B=4` shapes than `FP32`. Speedups in the "vs Fastest Unfused" column always compare against the fastest unfused baseline for each shape.

## Honest Scope Limits

- **Formal proof boundary**: `rattle theorem` and `rattle typing` verify the pure integer/bit-encoding, shared-memory bank-conflict, Roofline, and indexing contracts in `src/sign4_fused_verify.rt`. They do **not** formally verify PTX lowering, `ptxas`, or the NVIDIA CUDA driver; binary parity is verified empirically via `ptxas`, `cuobjdump`, exact 256-byte + odd-tail integer checks, and FP64 continuous parity.
- **Workload boundary**: Benchmarks measure standalone packed-sign4 linear layers (`B=1` and `B=4`) on GTX 1660 SUPER, not end-to-end training step time (which also includes activations, attention/MLP non-linearities, gradients, and optimizer updates). For large training batches (`B >= 64`) on Tensor-Core GPUs (`RTX 2060` / Ampere+), Tensor-Core MMA tiling (`wmma`/`mma.sync`) is the next stage once arithmetic intensity crosses the FP32 ALU ridge point.

## Verified Artifacts & Checksums

- `artifacts/sign4_fused_sm75.ptx`: `867e8ed3bff121b9a9efefeb9a9bf335681ef5b8c7b447318279fef44e633cda` (`57,064` bytes, 8 typed-IR kernels)
- `artifacts/sign4_fused_sm75.cubin`: `f55475e50eb598f9a8541e5923719c30b985f9be08b228cf78edc1550932d93a` (`46,432` bytes, `sm_75`, 0 spills)
- `artifacts/sign4_fused_ptxas.log`: `1d1b44b7c039190c8cd914eb95fed411b6d552dde0900aa133bd603d3e9ff455` (`2,702` bytes)
- `artifacts/sign4_fused_qualification_receipt.json`: `27c25a0f22bff5e927c90b29053df4db2eccb517368a60491853da9b8d49f407` (`14,284` bytes)
- `artifacts/sign4_fused_proof_receipt.txt`: full `prove_sign4_fused_local.sh` theorem/typing/4-mutant log (`ALL_SIGN4_FUSED_V2_PROOFS_AND_MUTANTS_PASSED`)
