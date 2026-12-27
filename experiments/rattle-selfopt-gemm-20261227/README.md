# Rattle Proof-Guided Self-Optimizing Multi-Regime SM75 Batched GEMM

**Drop-in ABI replacement (`View`, `GemmPlan`, `GemmBackwardPlan`) for the earlier 2.55-index matvec composition**, using a strictly proved Pure-Rattle `-O3 --no-fallback` library (ZERO `--unproved`, ZERO `--fallback`, ZERO global axioms) to emit direct Turing `sm_75` SASS cubins, enforce hardware/tiling/non-aliasing safety, reject unproved optimization candidates, and self-select optimal multi-regime kernels across two physical optimization rounds on GTX 1650.

## Headline Results (Physical GTX 1650, FP32, `allow_tf32=False`, Deterministic)

| Benchmark Suite | PyTorch (`torch.bmm` ×3) | Prior Rattle Baseline | **New Rattle `AUTO_SELFOPT`** | Speedup vs Prior Rattle (`2.55`) |
|---|---:|---:|---:|---:|
| Exact `TIMING_CASES` (`1×` single-pair wall-clock) | 100.00 | 2.55 | **614.25** | **240.9×** |
| Exact `TIMING_CASES` (`20×` chained pairs) | 100.00 | 2.55 | **1316.75** | **516.3×** |
| Large Transformer Shapes (`128..512`, 4 shapes) | 100.00 | — | **181.00** | — |

### Exact `TIMING_CASES` (Forward `C = A@B` + `dA = dC@B^T` + `dB = A^T@dC`, `1×` single-pair)
| Shape `(B, M, K, N)` | PyTorch Median | Rattle `AUTO_SELFOPT` Median | Speed Index (PyTorch=100) |
|---|---:|---:|---:|
| `2x8x16x16` | 177.60 µs | 29.17 µs | **610.93** |
| `2x16x32x24` | 177.25 µs | 29.21 µs | **639.47** |
| `1x32x64x32` | 173.60 µs | 29.81 µs | **593.22** |

### Exact `TIMING_CASES` (`20×` chained amortization)
| Shape `(B, M, K, N)` | PyTorch Median | Rattle `AUTO_SELFOPT` Median | Speed Index (PyTorch=100) |
|---|---:|---:|---:|
| `2x8x16x16` | 139.52 µs | 10.56 µs | **1347.38** |
| `2x16x32x24` | 139.33 µs | 10.47 µs | **1322.64** |
| `1x32x64x32` | 136.79 µs | 10.63 µs | **1281.08** |

### Large Transformer Shapes (`128..512`, `5×` paired)
| Shape `(B, M, K, N)` | PyTorch Median | Rattle `AUTO_SELFOPT` Median | Speed Index (PyTorch=100) |
|---|---:|---:|---:|
| `1x128x128x128` | 158.30 µs | 38.14 µs | **416.71** |
| `4x64x256x64` | 172.53 µs | 51.98 µs | **322.53** |
| `1x256x256x256` | 196.22 µs | 136.39 µs | **143.17** |
| `1x512x512x512` | 394.70 µs | 707.51 µs | **55.78** |

### Self-Optimization Progression on `(1, 512, 512, 512)` (Forward + dA + dB)
| Implementation | Median Wall Time | Speed Index (PyTorch=100) |
|---|---:|---:|
| PyTorch (`torch.bmm` ×3, cuBLAS FP32) | 400.25 µs | 100.00 |
| `C0_scalar_k1` | 7206.30 µs | 5.62 |
| `C1_scalar_k4` | 7153.30 µs | 5.66 |
| `C2_tiny_8x8_fused` | 5816.94 µs | 6.96 |
| `C3_smem16_fused` | 2906.71 µs | 13.94 |
| `C4_smem32_2x2` | 1588.20 µs | 25.52 |
| `C5_smem64_bk8_4x4` | 861.19 µs | 47.03 |
| `C6_smem64_bk16_4x4` | 857.35 µs | 47.28 |
| `C7_pipe64_bk8_4x4` | 829.92 µs | 48.81 |
| `C8_pipe64_bk8_8x4` | 707.06 µs | 57.31 |
| `C9_pipe64_bk16_8x4` | 713.60 µs | 56.78 |

## Formal Proofs & Self-Optimization Loop

1. **Strict 7-Stage Rattle Build (`-O3 --no-fallback`, zero `--unproved`, zero `--fallback`, zero axioms)**:
   - Stages passed: `bodies`, `object`, `imports`, `shared-image`, `theorem`, `typing`, `verdict`.
   - Proved `.so` SHA-256: `7160456b264c83bfeac0a960e18ba3031c6292a0bc51e8ea55c2f1dd59e74281` (279888 B).
   - **`GpuSelfOptGemmTheory.antt`**: machine-checked AnTT theorems proving tile coordinate injectivity/disjointness (`8`, `16`, `32`, `64`), **Turing sm_75 32-bank shared-memory bank-conflict-free bijections** (`As[8][68]`, `As[16][66]`, `As[16][34]`), and fused dual-output backward (`dA + dB`) CTA partition disjointness.
   - **`rattle_gpu_selfopt_gemm.rt`** exports 6 proved `extern "C"` functions:
     - `rattle_gemm_emit_text`: byte-exact direct sm_75 SASS emitter for all 12 kernels (ZERO `ptxas` at runtime).
     - `rattle_gemm_verify_bar_schedule`: proved strictly ordered in-bounds `BAR.SYNC` schedule check.
     - `rattle_gemm_verify_tile_safety`: exact biconditional SM75 resource/bounds/zero-spill gate.
     - `rattle_gemm_verify_disjoint`: 64-bit device-interval non-aliasing & alignment verifier.
     - `rattle_gemm_selfopt_select` & `rattle_gemm_selfopt_admit_winner`: formally proved self-optimization candidate selector and winner admission gate.
2. **Rattle-Proved Selection & Negative-Control Mutant Rejection**:
   - Tiny regime (`2x8x16x16`, `2x16x32x24`, `1x32x64x32`): selected **`C3_smem16_fused`** (`used_proved_so=True`, `unproved_mutant_rejected=True`).
   - Medium regime (`1x128x128x128`, `4x64x256x64`): selected **`C9_pipe64_bk16_8x4`** (`used_proved_so=True`, `unproved_mutant_rejected=True`).
   - Large regime (`1x256x256x256`, `1x512x512x512`): selected **`C8_pipe64_bk8_8x4`** (`used_proved_so=True`, `unproved_mutant_rejected=True`).
   - An injected unproved mutant with fake `1000 ns` latency (`gate_ok=0`) was strictly rejected in every regime.
3. **Independent `cubin_check` TCB Observation**:
   - All emitted cubins passed ELF64, section, symbol, relocation, `.nv.info`, and parameter-bank checks (Groups 1xx–6xx, checks 101–608) in `@claude-code-verify-20261226`'s Rattle-proved `cubincheck.so` after removing `%ctaid.z` (`EIATTR_CTAIDZ_USED`) via 2D-grid Barrett batch decomposition.
   - Group 705 hit the documented 118-form softmax-corpus opcode whitelist on standard Turing uniform-datapath instructions (`ULDC`/`UIADD3`/`UMOV`/cbank `IMAD.WIDE`); this boundary is recorded honestly rather than hidden.
4. **Correctness & Replay Audit**:
   - **184 physical runs / 1104 tensor checks** across ALL 8 exact `CASES` (including `1024`, `1025`, `2051`, `(3,1,1,1)`) and 4 large shapes (`128..512`) vs both PyTorch FP32 and NumPy FP64 (`ATOL=RTOL=3e-4`): **100% PASS** (max abs diff `9.537e-07` vs PyTorch, `1.016e-06` vs FP64), `scratch_bytes=0`, all canaries intact, `NoTorchArithmetic` guard enforced.
   - **20/20 Poison-Fill + Changed-Input Same-Address Replay Audits PASSED**: NaN poison -> execute -> in-place input overwrite at identical device pointers -> `-99999.0` poison -> replay exact same `GemmPlan`/`GemmBackwardPlan` instances -> verified match.

## Direct sm_75 SASS Kernel Inventory (Zero Spills)
| ID | Kernel | Kind | Tile `BM×BN×BK` | Threads | Regs | SMEM | Spills | Slots | Cubin SHA-256 (prefix) |
|---:|---|---|---|---:|---:|---:|---:|---:|---|
| 0 | `k0_scalar_16x16_k1` | gemm | `16×16×1` | 256 | 28 | 0 B | 0 | 112 | `c934e1a0aa5b` |
| 1 | `k1_scalar_16x16_k4` | gemm | `16×16×4` | 256 | 56 | 0 B | 0 | 304 | `f6ac5d4fe06d` |
| 2 | `k2_tiny_8x8_k4` | gemm | `8×8×4` | 64 | 56 | 0 B | 0 | 304 | `5554157f16bb` |
| 3 | `k3_fused_bwd_8x8_k4` | fused_bwd | `8×8×4` | 64 | 50 | 0 B | 0 | 408 | `4043cd3f79b5` |
| 4 | `k4_smem_16x16x16` | gemm | `16×16×16` | 256 | 37 | 2176 B | 0 | 128 | `3b2fe27454e8` |
| 5 | `k5_smem_32x32x16_2x2` | gemm | `32×32×16` | 256 | 57 | 4288 B | 0 | 248 | `dbeb9687a898` |
| 6 | `k6_smem_64x64x8_4x4` | gemm | `64×64×8` | 256 | 59 | 4256 B | 0 | 376 | `04574f5e83ae` |
| 7 | `k7_smem_64x64x16_4x4` | gemm | `64×64×16` | 256 | 64 | 8384 B | 0 | 600 | `afb34be74982` |
| 8 | `k8_fused_bwd_smem16` | fused_bwd | `16×16×16` | 256 | 39 | 2176 B | 0 | 160 | `086fd8a85c68` |
| 9 | `k9_pipe_64x64x8_4x4` | gemm | `64×64×8` | 256 | 64 | 4256 B | 0 | 808 | `b3a30b0b61bd` |
| 10 | `k10_pipe_64x64x8_8x4` | gemm | `64×64×8` | 128 | 80 | 4256 B | 0 | 1424 | `fe0fa18495fe` |
| 11 | `k11_pipe_64x64x16_8x4` | gemm | `64×64×16` | 128 | 128 | 8384 B | 0 | 2616 | `16765766e54c` |

## Scope & Limits
- Qualifies the guarded FP32 batched GEMM (`C = A@B`) + analytical input gradients (`dA`, `dB`) on Turing `sm_75` (GTX 1650) for contiguous row-major `[B, M, K]`, `[B, K, N]` tensors up to `2^24` elements.
- Operator-level qualification only; does not claim a full end-to-end native Transformer training loss-curve proof, and does not hotload active trainers.
- Preserves the original `2.55`-index baseline evidence and all frozen releases untouched.
