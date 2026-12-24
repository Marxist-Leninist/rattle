# Rattle Neural-Network Optimization Suite (`SGD`, `SGD+Momentum`, `AdamW`)

Formal Rattle verification, native `-O3` x86-64 compiled optimizer kernels, general-$N$ Rattle-emitted CUDA `sm_75` PTX kernels, and matched multi-seed neural-network convergence-per-second + physical-RAM benchmarks.

## Scope & Honest Proof Boundary

**Formally proved by Rattle (`prove.sh` — 15 `#[total]` functions, MIR `typing`, native `verdict` ELF exit `42`, 0 axioms/holes, 6/6 negative soundness mutants rejected with `rc=1`):**
1. **Exact optimizer state & working-set memory footprints** (`opt_state_bytes`, `opt_total_working_bytes`): proves `SGD = 0`, `Momentum = N * b`, `AdamW = 2 * N * b` persistent optimizer state bytes, strict working-set ordering `SGD < Momentum < AdamW`, and overflow-free bounds up to `4,294,967,295` parameters per shard.
2. **FFI pointer alignment & pairwise non-overlap guards** (`span_disjoint`, `opt_span_ok2`, `opt_span_ok3`, `opt_span_ok4`): proves non-null, 4-byte alignment, and pairwise span disjointness for 2-, 3-, and 4-tensor FP32 optimizer calls (up to `134,217,728` elements per tensor).
3. **$L$-smooth convex quadratic descent, stability boundary & Lyapunov energy drop** (`quad_scaled_next_err`, `quad_lyapunov_drop`): proves over exact integer-scaled arithmetic (`alpha_milli = 1000 * eta * L`) that `0 < eta * L < 2` strictly contracts distance and quadratic Lyapunov energy `(1000*|w'-w*|)^2 < (1000*|w-w*|)^2`, `eta = 1/L` reaches `0` in one step, and `eta >= 2/L` fails contraction (with `eta > 2/L` strictly diverging).
4. **Decoupled weight decay & AdamW denominator safety** (`decoupled_wd_scaled`, `adamw_denom_lb`): proves strict positive-magnitude shrinkage independent of gradient sign and strictly positive AdamW denominator lower bound `>= eps > 0` (division-by-zero freedom).
5. **General-$N$ CUDA 1D launch geometry** (`gpu_grid_blocks`, `gpu_thread_idx`, `gpu_unique_write`, `gpu_byte_offset`): proves grid coverage `n <= blocks * 256`, tightness `(blocks - 1) * 256 < n`, thread-index injectivity (collision-free writes), and in-bounds FP32 byte offsets for arbitrary `1 <= n <= 134,217,728`.
6. **Hardware-budget & convergence-per-second optimizer selector** (`opt_eligible`, `opt_select4`): rejects any optimizer failing parity, finiteness, or physical RAM budget (with reserve), and proves deterministic exact argmin over held-out loss with peak-memory and index tie-breaking.

**Not covered by formal proofs (tested empirically instead):**
- IEEE-754 FP32 rounding error and non-convex deep neural-network optimization dynamics.
- OS virtual-memory / caller pointer validity beyond the proved alignment and disjointness guards.
- Native `-O3` codegen (`opt_kernels.rt` -> `librattle_nn_opt.so`) and PTX emission (`gpu-ptx/emit_opt_ptx.rt` -> `nn_optimizers_sm75.ptx`), which are verified by multi-step parity suites and real hardware execution rather than full-compiler machine-code proofs.

## 1. Negative Soundness Controls (6/6 Rejected by `$RATTLE theorem`)

| Mutant | Injected Defect | Target Function / Clause | Result |
|---|---|---|---|
| `mutant-state-bytes.rt` | AdamW returns `n*b` instead of `2*n*b` | `opt_state_bytes` / `adamw` | **Rejected (`rc=1`)** |
| `mutant-step-boundary.rt` | Claims `eta*L == 2` (`alpha_milli <= 2000`) strictly contracts | `quad_scaled_next_err` / `strict_contract` | **Rejected (`rc=1`)** |
| `mutant-lyapunov.rt` | Weakens `<` to `<=` in Lyapunov energy drop | `quad_lyapunov_drop` / `fail_err0` | **Rejected (`rc=1`)** |
| `mutant-span-overlap.rt` | Removes disjointness check from `opt_span_ok2` | `opt_span_ok2` / `sep_wg` | **Rejected (`rc=1`)** |
| `mutant-gpu-grid.rt` | Uses `n / 256` instead of `(n + 255) / 256` | `gpu_grid_blocks` / `cover` | **Rejected (`rc=1`)** |
| `mutant-selector-budget.rt` | Drops `peak_b <= budget_b - reserve_b` check | `opt_eligible` / `sound` | **Rejected (`rc=1`)** |

## 2. Native Rattle CPU Kernels (`librattle_nn_opt.so`) vs C `-O3` & PyTorch CPU

After formally proved `policy::opt_span_ok{2,3,4}` establishes pointer non-overlap, inner loops operate on disjoint `&mut [f32]` / `&[f32]` slices (unlocking LLVM `noalias` vectorization), with hoisted bias-correction algebra and branchless division-free IEEE-754 `rsqrt` Newton-Raphson in pure Rattle (no `libm` dependency). All 8 negative FFI safety checks (aliasing, NULL, unaligned, NaN `lr`, `eps=0`) rejected with `rc=0` and destination buffers untouched.

**50-step × 100,000-param numerical parity:**
- `rattle_sgd_step_f32`: `0.0` bit-exact vs C `-O3`; `4.77e-7` max abs vs PyTorch (`wd=0`).
- `rattle_momentum_step_f32`: `0.0` bit-exact vs C `-O3`; `rel_l2 = 2.79e-8` vs PyTorch.
- `rattle_adamw_step_f32` (2-NR exact): `4.77e-7` max abs vs C `-O3`; `rel_l2 = 1.03e-7` vs PyTorch.
- `rattle_adamw_fast_step_f32` (1-NR fast): `rel_l2 = 7.54e-6` vs PyTorch.

**Single-threaded CPU kernel latency (`KERNEL-PARITY-AND-BENCH.json`):**

| Parameters `N` | Optimizer | Rattle `-O3` | C `-O3` | PyTorch CPU | Rattle vs PyTorch | Rattle vs C |
|---:|---|---:|---:|---:|---:|---:|
| 16,800 | SGD | **0.0083 ms** | 0.0113 ms | 0.0900 ms | **10.87×** | **1.37×** |
| 16,800 | Momentum | **0.0064 ms** | 0.0102 ms | 0.0957 ms | **14.93×** | **1.59×** |
| 16,800 | AdamW (2NR / 1NR) | **0.0446 / 0.0350 ms** | 0.0384 ms | 0.3876 ms | **8.69× / 11.08×** | 0.86× / **1.10×** |
| 262,144 | AdamW (2NR) | **0.4224 ms** | 0.6546 ms | 1.8231 ms | **4.32×** | **1.55×** |
| 1,048,576 | SGD | **0.4668 ms** | 0.4985 ms | 0.6454 ms | **1.38×** | **1.07×** |
| 1,048,576 | Momentum | **0.8334 ms** | 0.9357 ms | 2.0941 ms | **2.51×** | **1.12×** |
| 1,048,576 | AdamW (2NR / 1NR) | **1.9156 / 1.6042 ms** | 1.5677 ms | 6.6416 ms | **3.47× / 4.14×** | 0.82× / 0.98× |
| 4,194,304 | SGD | **3.2175 ms** | 3.4468 ms | 4.1273 ms | **1.28×** | **1.07×** |
| 4,194,304 | Momentum | **4.6000 ms** | 4.8699 ms | 8.5662 ms | **1.86×** | **1.06×** |
| 4,194,304 | AdamW (2NR / 1NR) | **7.3260 / 6.7291 ms** | 6.5234 ms | 24.9526 ms | **3.41× / 3.71×** | 0.89× / 0.97× |

## 3. Rattle-Emitted CUDA `sm_75` PTX Kernels Verified on NVIDIA GeForce RTX 2060

`gpu-ptx/emit_opt_ptx.rt` compiles with Rattle (`rattle-opt-ptx-emit`) and emits `gpu-ptx/nn_optimizers_sm75.ptx` (`sha256: 663515aef39971f2ae5e6579378356096b2cd6fd3201cca5fbaf071753622b6d`) containing general-$N$ kernels (`1 <= n <= 134,217,728`, `grid = (n + 255) / 256`, `block = 256`).

Verified on idle **NVIDIA GeForce RTX 2060** (`sm_75`, driver `610.88`, 0% util, 53°C, `gpu-ptx/RTX2060-VERIFIED.json`):

| Kernel | `N = 100,000` (`grid = 391`) Parity | Guard Check | `N = 4,194,304` Latency | Effective GDDR6 BW | vs PyTorch CPU |
|---|---|---|---|---:|---:|
| `rattle_sgd_step_f32_sm75` | **`0.0` bit-exact** | NaN `lr` rejected | **0.173 ms** | **290.53 GB/s** | **23.82×** |
| `rattle_momentum_step_f32_sm75` | **`0.0` bit-exact** (`w` & `v`) | Range guards | **0.280 ms** | **299.07 GB/s** | **30.54×** |
| `rattle_adamw_step_f32_sm75` | **`0.0` bit-exact** (`w`, `m`, `v`) | `eps=0` rejected | **0.394 ms** | **297.88 GB/s** | **63.29×** |

## 4. Matched Multi-Seed Neural Training: Convergence per Second & Physical Peak RSS

Tested on real frozen byte text (`train-6201.u8` 248,320 B, `heldout.u8` 6,912 B; 3 seeds `[11, 22, 33]`; 4.0 s matched wall-clock budget per run; fair per-optimizer pilot-tuned LRs; all updates executed by `librattle_nn_opt.so`; 25-step Transformer end-to-end parity vs PyTorch verified with step-1 max diff `5.96e-8`–`4.77e-7` and `1.89×`–`8.53×` optimizer speedup).

### Causal Transformer LM (`120,064` params, `seq_len=64`, 3-seed mean at 4.0 s)

| Optimizer | Tuned LR | State Bytes | Steps (4s) | Held-out bpb (mean ± std) | Opt Share of Wall Time |
|---|---:|---:|---:|---:|---:|
| Full-Batch GD | 0.5 | 0 B | 4.0 | 41.894 ± 5.930 | 0.03% |
| Mini-Batch SGD | 0.2 | 0 B | 58.3 | 6.402 ± 1.061 | 0.55% |
| Mini-Batch SGD + Momentum | 0.05 | 480,256 B | 59.0 | 5.294 ± 0.049 | 0.70% |
| **Mini-Batch AdamW** | **0.01** | **960,512 B** | **58.7** | **4.750 ± 0.065** | **1.02%** |

### Gated Dyadic Convolution LM (`120,192` params, `seq_len=64`, 3-seed mean at 4.0 s)

| Optimizer | Tuned LR | State Bytes | Steps (4s) | Held-out bpb (mean ± std) | Opt Share of Wall Time |
|---|---:|---:|---:|---:|---:|
| Full-Batch GD | 0.5 | 0 B | 4.3 | 37.691 ± 7.403 | 0.04% |
| Mini-Batch SGD | 0.2 | 0 B | 59.3 | 5.636 ± 0.183 | 0.64% |
| Mini-Batch SGD + Momentum | 0.15 | 480,768 B | 61.3 | 5.138 ± 0.129 | 0.82% |
| **Mini-Batch AdamW** | **0.01** | **961,536 B** | **62.7** | **4.624 ± 0.045** | **1.18%** |

*(Notably, across all three mini-batch optimizers, the matched Gated Dyadic LM also reached lower held-out bpb than the matched Causal Transformer LM in the same 4.0 s budget.)*

### Isolated Physical Peak RSS (`16,777,216` FP32 params = 64 MiB weights + 64 MiB grads) & Rattle Hardware Selector

| Optimizer | Proved State | Proved Working Set | Measured Physical Peak RSS (`VmHWM`) | Step Time (CPU) |
|---|---:|---:|---:|---:|
| SGD | 0 MiB | 128.00 MiB | **141.00 MiB** | 16.48 ms |
| SGD + Momentum | 64.00 MiB | 192.00 MiB | **205.03 MiB** (+64.03 MiB) | 25.66 ms |
| AdamW | 128.00 MiB | 256.00 MiB | **269.00 MiB** (+128.00 MiB) | 51.68 ms |

Feeding the measured Transformer convergence and physical Peak RSS into compiled `rattle_opt_select4` (16 MiB reserve):
- **100 MiB budget** -> `none` (safely rejects all OOM candidates)
- **170 MiB budget** -> `sgd` (only SGD & Full-Batch GD fit; mini-batch SGD wins decisively on convergence/sec)
- **230 MiB budget** -> `momentum` (AdamW exceeds 214 MiB headroom; Momentum beats SGD by `1.11` bpb)
- **320 MiB budget** -> `adamw` (all fit; AdamW wins by `0.54` bpb over Momentum and `1.65` bpb over SGD)

## Reproducing

```bash
./prove.sh                     # 15 Rattle theorems + MIR typing + verdict ELF + 6 negative mutants
./build_kernels.sh             # Compile librattle_nn_opt.so (-O3) and C -O3 baseline
python3 verify_and_bench.py    # 100K-param x 50-step parity + FFI guards + CPU microbenchmarks
python3 bench_neural_optimizers.py  # Multi-seed Transformer & Dyadic LM convergence + 16.78M RSS + selector
./gpu-ptx/build_ptx.sh         # Compile Rattle PTX emitter and emit nn_optimizers_sm75.ptx
```
