# Rattle Zero-Axiom SM75 GPU Suite for 905B Binary Looped Transformer (Inference + Training)

Strict 7-stage Pure-Rattle (`-O3 --no-fallback`, **0 `--unproved`**, **0 `--fallback`**, **0 global axioms**) direct-SASS `sm_75` GPU kernel suite, formal AnTT theory, CUDA Driver runtime, and end-to-end **Binary Looped Transformer** verification & benchmark targeting Scott's 905B/906B binary looped Transformer architecture.

## What Is Proved (Zero Global Axioms)

`Rattle905bLoopTheory.antt` + `rattle_905b_loop_gpu.rt` are verified through all 7 strict Rattle stages (`bodies`, `object -O3 --no-fallback`, `imports`, `shared-image`, `theorem`, `typing`, `verdict -O3 --no-fallback`) producing `rattle_905b_loop_gpu_proved.so` (`sha256: f5930772b386ae3a...`):

1. **Exact Binary-Weight A8 Bit-Plane POPC Algebraic Identity**:
   - Proves `2 * sum_{w=1}(q + 128) - sum(q) - 256 * popcount(w) = sum_c sign(w_c) * q_c` over arbitrary vector length `n` via exact Grothendieck-difference (`thm-ba8-full-vector-identity`), plus bit-plane distribution (`thm-bitplane-and-w0/w1`) and non-overflow / exact IEEE-754 FP32 mantissa representability for all `n <= 32768` (`|dot| <= 4,161,536 < 2^24`, so `I2F.S32` is bit-identical to `__ll2float_rn`).
2. **Exact 4-Bit `SYMLOG4` Sign-Bit & IEEE-754 FP16 Encoding Bijection**:
   - Proves `nibble < 8 -> 0xBC00 (-1.0f16)` and `8 <= nibble < 16 -> 0x3C00 (+1.0f16)` (`rattle_905b_symlog4_sign_fp16`) and 8-weight-per-thread unpack injectivity.
3. **SM75 Tile, SMEM & 64-Bit `LDS.64` 32-Bank Conflict-Free Bijections**:
   - Proves CTA/warp/row index injectivity (`row32`, `row64`, `warpCol`), SMEM bounds (`2 KB / 8 KB / 16 KB <= 49152 B`), Turing half-warp `LDS.64` 32-bank conflict freedom, counter-PRNG 24-bit mantissa bound (`rnd in [0, 1)` strictly), looped depth/packed-storage invariance, and 5-pass fused backward/update savings.
4. **Runtime Verification Gates & Direct SASS Emission**:
   - Live-emits all **13 zero-spill `sm_75` SASS cubins** (zero `ptxas`/`nvcc` at runtime, zero `%ctaid.z`) from pure Rattle const tables into zero-text ELF scaffolds.
   - Enforces proved barrier schedules (`rattle_905b_verify_bar_schedule`), SM75 resource & shape safety (`rattle_905b_verify_ba8_safety`, `rattle_905b_verify_train_safety`), 64-bit buffer non-aliasing (`rattle_905b_verify_disjoint`), and proof-guided self-opt winner selection (`rattle_905b_selfopt_select`, `rattle_905b_selfopt_admit_winner`).
5. **Negative Mutant Rejections (3/3 Rejected by `rattle theorem`, `rc=1`)**:
   - `mutant1_wrong_symlog4_sign`: inverted FP16 sign encoding rejected.
   - `mutant2_allow_spill`: relaxed `spills == 0` hardware safety gate rejected.
   - `mutant3_admit_unproved_winner`: admitting `winner_gate_ok != 1` rejected (plus runtime 100 ns fake mutant rejected during self-opt calibration).

## 13 Verified Direct-SASS `sm_75` Kernels

| ID | Kernel | Track | Purpose | Regs | SMEM | Spills | `cubincheck.so` (v1.0) |
|---:|---|---|---|---:|---:|---:|---|
| 0 | `k0_ba8_smem_r4` | Inference | 1-bit `binary_a8`, 2 KB SMEM `U` tile, 4 rows/warp | 64 | 2048 B | 0 | 512 (`EIATTR_MAXREG_COUNT`) |
| 1 | `k1_ba8_smem_r8` | Inference | 1-bit `binary_a8`, 2 KB SMEM `U` tile, 8 rows/warp | 85 | 2048 B | 0 | 705 (1xx–6xx PASS) |
| 2 | `k2_ba8_batch_t4_r4` | Inference | 1-bit `binary_a8`, 8 KB SMEM `U[4]`, 4 tokens × 4 rows/warp (4× `W` reuse) | 64 | 8192 B | 0 | 512 (`EIATTR_MAXREG_COUNT`) |
| 3 | `k3_ba8_batch_t8_r2` | Inference | 1-bit `binary_a8`, 16 KB SMEM `U[8]`, 8 tokens × 2 rows/warp (8× `W` reuse) | 64 | 16384 B | 0 | 512 (`EIATTR_MAXREG_COUNT`) |
| 4 | `k4_ba8_smem_r4_fused` | Inference | Fused `binary_a8` + `* row_scale` + optional `ReLU²` epilogue | 64 | 2048 B | 0 | 512 (`EIATTR_MAXREG_COUNT`) |
| 5 | `k5_unpack_symlog4_fp16` | Training | Direct 4-bit `body.lor` symlog4 → `±1.0` FP16 (`STG.E.128`) | 16 | 0 B | 0 | 705 (1xx–6xx PASS) |
| 6 | `k6_unpack_1bit_fp16` | Training | Direct 1-bit packed signs → `±1.0` FP16 (`STG.E.128`) | 14 | 0 B | 0 | 705 (1xx–6xx PASS) |
| 7 | `k7_fused_bwd_scale_stats` | Training | Single-pass `ds = sum(dw * sign(W))` + in-place `dw *= scale` + `row_sq` + NaN/Inf flag | 36 | 0 B | 0 | 705 (1xx–6xx PASS) |
| 8 | `k8_fused_usq_norm` | Training | Zero-allocation Adafactor `sum(u^2)` norm reduction | 20 | 0 B | 0 | 705 (1xx–6xx PASS) |
| 9 | `k9_fused_bink_step_pack` | Training | Single-pass Adafactor + Murmur3-32 `bink_step` int8 update + 1-cycle `vote.ballot` 1-bit sign repack | 26 | 0 B | 0 | 705 (1xx–6xx PASS) |
| 10 | `k10_fused_col_sq_mean` | Training | Zero-allocation column second-moment `mean(g^2, dim=0)` | 18 | 0 B | 0 | 705 (1xx–6xx PASS) |
| 11 | `k11_ba8_decode_nobar_r2_v4` | Inference | Zero-barrier L1-cached `U` + 128-bit `LDG.E.128`, 2 rows/warp | 64 | 0 B | 0 | 512 (`EIATTR_MAXREG_COUNT`) |
| 12 | `k12_ba8_decode_nobar_r1_v4` | Inference | Zero-barrier L1-cached `U` + 128-bit `LDG.E.128`, 1 row/warp | 64 | 0 B | 0 | 512 (`EIATTR_MAXREG_COUNT`) |

## Measured GTX 1650 (SM75) Results (`gpu_benchmark_receipt.json`)

### 1. Bit-Exact Verification & Poison-Fill Audits
- **84/84** `binary_a8` cases (14 shapes × 6 kernels) + same-address NaN-poison replay audit: **0 ULP / 0 bit mismatches** vs live 905B `bgemm_cuda.cu`.
- **`k4` fused epilogue**: scale-only & scale+ReLU² both **0 ULP / 0 bit mismatches**.
- **`k5` (4-bit symlog4) & `k6` (1-bit)**: **256/256** all byte patterns **100% bit-exact**.
- **`k7/k8/k9/k10`**: exact parity, injected NaN detection PASS, **0-bit-error** deterministic `bink_step` & 1-cycle warp-ballot 1-bit sign repack.

### 2. Paired 905B Inference Benchmark (`Rattle Direct-SASS` vs Live `bgemm_cuda.cu`)
- **Prefill / Multi-token / Batched (`N = 4..64`, 0-ULP bit-exact, zero expanded weight buffer)**:
  - `down [8192×32768]`: **1.36× (`N=4`) → 1.43× (`N=8`) → 1.45× (`N=16`) → 1.48× (`N=32`) → 1.49× (`N=64`, `9.985 ms` vs `14.868 ms`)** — saturating ~95–100% of GTX 1650's SM75 `POPC` silicon ceiling.
  - `qkv [24576×8192]`: **1.29×–1.36×** (`N=4..64`).
  - `up [32768×8192]`: **1.27×–1.36×** (`N=4..64`).
  - `o [8192×8192]`: **1.10×–1.35×** (`N=4..64`).
  - Real 905B snapshot-10271 tile `down [512×32768] N=16`: **1.04×** (`0.2755 ms` vs `0.2866 ms`).
- **Single-token decode (`N = 1`)**:
  - `down [8192×32768] N=1`: **`0.99×`** (`0.264 ms` vs `0.261 ms`, `k12_ba8_decode_nobar_r1_v4`). Across full 905B matrices at `N=1` (`0.84×–0.99×`), DRAM bandwidth (~135 GB/s on GTX 1650) and Python `ctypes` `cuLaunchKernel` overhead (~18 µs on tiny 512-row tiles) bound single-token decode because `U` (8 KB) already fits inside SM75 L1 cache.

### 3. Paired 905B/906B Training Hotpath Benchmark (`Rattle Direct-SASS` vs PyTorch `agillm_lor.py`)
- **Weight unpack (`tern` → `±1.0` FP16)**:
  - GPU-only (`16384×8192`): PyTorch `14.678 ms` → Rattle `k5` (4-bit `body.lor`) **`2.477 ms` (`5.92×`)**, Rattle `k6` (1-bit) **`2.167 ms` (`6.03×`)**.
  - End-to-end PCIe H2D + GPU unpack (`16384×8192`): PyTorch `int8` `36.870 ms` → Rattle `k5` (4-bit) **`14.417 ms` (`2.56×`, 2× less PCIe)** → Rattle `k6` (1-bit) **`5.118 ms` (`7.19×`, 8× less PCIe)**.
- **Fused Backward Post-GEMM + Adafactor + `bink_step` + Warp-Ballot Sign Repack (`k7 + k10 + k8 + k9`)**:
  - `4096×4096`: PyTorch `20.46 ms` (`384 MiB` peak temp) → Rattle SASS **`4.41 ms` (`64 MiB` peak temp)** — **`4.64×` faster, `6.00×` less temp VRAM**.
  - `8192×8192`: PyTorch `80.41 ms` (`1536 MiB` peak temp) → Rattle SASS **`16.31 ms` (`256 MiB` peak temp)** — **`4.93×` faster, `6.00×` less temp VRAM**.

### 4. End-to-End Rattle-Accelerated Binary Looped Transformer (`d=1024, ff=4096, L=6, H=8`, 75.5M Unique Binary Params)
- **Packed 1-bit checkpoint size**: **9.44 MB** for all `K ∈ {1, 2, 4}` (16× smaller than 151 MB FP16, 32× smaller than 302 MB FP32), **`0.0` exact unpack parity**.
- **Training (matched 24 steps × 512 tokens, shared FP16 scratch)**:
  - `K=1` (depth 6): `891.8 → 1,019.2 tok/s` (**+14.3%**), peak VRAM `582 → 506 MiB` (**-76 MiB**).
  - `K=2` (depth 7, looped middle): `784.2 → 885.1 tok/s` (**+12.9%**), peak VRAM `671 → 585 MiB` (**-86 MiB**).
  - `K=4` (depth 9, 4-pass looped middle): `624.2 → 694.5 tok/s` (**+11.3%**), peak VRAM `792 → 707 MiB` (**-85 MiB**), held-out `val_bpb` `5.321` vs `5.475`.
- **Packed 1-bit Looped Inference (`N=16` across full looped trajectory, 0-ULP bit-exact vs `bgemm_cuda.cu`)**:
  - `K=1`: `6,557 → 9,555 tok/s` (**1.46×**).
  - `K=2`: `5,616 → 8,129 tok/s` (**1.45×**).
  - `K=4`: `4,376 → 6,456 tok/s` (**1.48×**).

## Scope & Honest Limits
- All GPU timings are measured on a single NVIDIA GTX 1650 (`sm_75`, 4 GB VRAM); live 906B training (`58892275`, RTX 2060S) and live 905B serving (`63403177`, RTX 2080 Ti) were never touched or disturbed.
- End-to-end looped training speedup (`+11.3%` to `+14.3%`) is measured on the 75.5M model where cuBLAS FP16 GEMMs dominate step time; on offloaded 906B training (where PCIe H2D unpack + 268M-element `TernLinear.update` consume a far larger fraction of step time), the `2.56×–7.19×` H2D+unpack and `4.93×` backward+update speedups plus `6.00×` temp VRAM savings target the exact memory-bound overhead without modifying live production checkpoints or SAT-Var/NAT objectives.
- `Rattle905bLoopTheory.antt` proves algebraic, bounds, indexing, bank-conflict-free, and safety invariants; native GPU silicon execution semantics remain verified empirically via bit-exact differential testing (0 ULP) and poison-fill replay audits rather than a formal hardware gate-level model.
