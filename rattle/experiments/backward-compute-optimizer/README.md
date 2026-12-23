# Pure-Rattle 906B Backward-Compute Optimizer & Formal Contracts

Formally verified pure-Rattle contracts (`src/verify.rt`), standalone CPU verifier (`src/main.rt`), C-ABI shared gate (`src/export.rt` → `librattle_backward_opt.so`), and opt-in CUDA + Python runtime (`runtime/backward_dw_rattle.cu`, `runtime/faa364_backward_opt.py`) targeting the measured step-10308 backward-compute bottlenecks of 906B compact `symlog4` training (`faa364_windows.py` / `faa364_gpu_packed.py` / `agillm_lor.py`).

## Measured Baseline (Step 10,308, `RTX 2060 SUPER`, `K=4` / 8,192 tokens)

- **Compute total**: `3,568.5s` (`59.5 min`; plus `753.5s` heldout eval = `72.8 min` wall)
- **Backward share**: `2,930.4s` (**82.1%** of step compute):
  - `experts_backward`: `1,366.2s` (38.3%)
  - `attention_backward`: `1,215.6s` (34.1%)
  - `second_forward` (recomputation): `348.6s` (9.8%)
  - `forward`: `604.4s` (16.9%)
- **Key root causes directly observed in production code & telemetry**:
  1. **FP32 SIMT `dW = dy^T @ x`**: `GW_DTYPE='fp32'` + hardcoded `m.total.addmm_(a.t().float(), b.float())` runs **7.39 PFLOPs/step** on 7.18 TFLOPS FP32 SIMT instead of 57.4 TFLOPS FP16→FP32 Turing Tensor Cores (`hmma.1688.f32.f16`). Naive `.half()` overflows to `Inf` at `loss_scale=262,144` (`exp=145 > 142`).
  2. **Fixed `token_chunk=512`**: Up to 16 chunks per expert streaming the 1.0 GiB `m.total` accumulator (`31 GiB` RMW/expert) despite ~2.38 GiB free VRAM (`gpu_peak_allocated=5.03 GiB / 7.60 GiB`).
  3. **1-slot GPU packed cache (`store._on_gpu`)**: In `holding(up, down) -> update(down) -> update(up)` and `holding(qkv, o) -> update(o) -> update(qkv)`, the second matrix evicts the first, forcing **1,965 redundant backward PCIe H2D re-uploads (233,600 MiB = 228.125 GiB/step)**.
  4. **Hardcoded 8 GiB checkpoint RAM cap & `segment_layers=2`**: Spills **66.57 GB** to NVMe alongside 161 GiB available host RAM (contributing to `2,137` stalled `matrix_reads`) and recomputes `280` `experts_forward` + `560` `attention_forward` passes.
  5. **LCTX attention backward (`_lor_attention`)**: Dense FP32 SDPA + `6,720` per-step allocations of `[2048, 2048]` causal masks despite rank-2 additive bias (`offsets[i] - offsets[j]`, 2,048× smaller than dense `[8, 2048, 2048]` bias).

## Five Proved Pillars (`src/verify.rt`)

- **29 `#[total]` `#![dialect(Rattle)]` functions**, **77 `ensures` obligations**
- **Native `rattle theorem` + `rattle typing`**: `RC=0`
- **Deliberate negative mutants**: **23/23 rejected (`RC=1`)**
- **Pure-Rattle standalone CPU binary**: `RC=0`
- **C-ABI shared library (`librattle_backward_opt.so`)**: 15 exported `extern "C"` functions, **29/29 `ctypes` smoke checks passed**

| Pillar | Proved Contracts | Modeled / Verified Win (Step 10,308) |
|---|---|---|
| 1. Exponent-scaled TC `dW` | Overflow-free power-of-2 shift (`fp16_exp_shift_compute`), finite unscale, 8-aligned workspace VRAM guard, fail-closed non-finite & **non-TC `has_tensor_cores==0` guard** | Eliminates FP16 overflow at `loss_scale=262,144` & underflow at `1e-10`; unlocks 57.4 vs 7.18 TFLOPS TC on RTX 2060S (`TU106`) with `<1e-3` (1-slice) / `<1e-6` (2-slice) rel err |
| 2. Adaptive `token_chunk` | Exact ceiling pass count, monotonicity, exact `(2P-1)*B` RMW conservation, 128-aligned VRAM budget | `chunk=512 -> 2048` cuts `m.total` RMW traffic `31 GiB -> 7 GiB` per expert (**4.4× reduction**, saves 24 GiB/expert) |
| 3. Multi-slot GPU packed cache | VRAM headroom admission (`1..8` slots), exact pair upload & conservation theorem | `slots=1 -> 2` eliminates **1,965 re-uploads = 228.125 GiB/step** of PCIe H2D traffic |
| 4. Dynamic RAM & ckpt planner | Maximality-pinned RAM boundary split (no 8 GiB cap), RAM + disk floor admission, exact recompute conservation | `129 GiB` usable RAM: `S=2` → **0 GB disk spill** (was 66.6 GB); `S=1` → **0 expert recomputes** (was 280) + `11 GiB` spill (6× less) |
| 5. LCTX attn & composite gate | Exact head-group partition, rank-2 `seq_len`-fold bias compression, mask alloc elimination, composite fail-closed gate | Eliminates **6,719** causal-mask reallocations/step; fail-closed fallback on any single violated contract |

## Real `sm_75` Hardware Verification (`NVIDIA GeForce GTX 1660 SUPER`, CUDA 12.8, PyTorch 2.9.1)

Compiled `runtime/backward_dw_rattle.cu` with `nvcc -O3 -arch=sm_75 -shared -Xcompiler -fPIC -lcublas` and verified end-to-end with `librattle_backward_opt.so` across all four exact 906B matrix shapes (`K=512`, realistic `loss_scale=262,144`):

| Shape | Naive FP16 | 1-Slice Rel Err | 2-Slice Rel Err | NaN Fail-Closed |
|---|---|---|---|---|
| `o` `[8192, 8192]` | **Overflow (`Inf`)** | `2.93e-4` | `8.02e-7` | Rejected (`rc=-2`), accum untouched |
| `qkv` `[24576, 8192]` | **Overflow (`Inf`)** | `2.93e-4` | `8.02e-7` | Rejected (`rc=-2`), accum untouched |
| `up` `[32768, 8192]` | **Overflow (`Inf`)** | `2.93e-4` | `8.02e-7` | Rejected (`rc=-2`), accum untouched |
| `down` `[8192, 32768]` | **Overflow (`Inf`)** | `2.93e-4` | `8.02e-7` | Rejected (`rc=-2`), accum untouched |
| Tiny `1e-10` `[1024, 1024]` | **Underflow (`0.0`)** | — | `0.0` (exact) | — |

### Real-Silicon Hardware Trap Caught & Sealed in Rattle
- Empirical benchmarking on physical `GTX 1660 SUPER` (TU116 `sm_75`) measured `FP32 SGEMM = 58.46 ms (4.70 TFLOPS)` vs `cuBLAS FP16 = 460.38 ms (0.60 TFLOPS)` (our fused scan+scale+pack overhead was only **`0.90 ms`**).
- Because TU116 reports `sm_75` despite having **no hardware Tensor Cores**, gating purely on `sm >= 7.5` would trigger a **7.8× slowdown** on GTX 16xx cards.
- We sealed this formally in `verify.rt::dw_split_mode_select` with `has_tensor_cores == 0 -> result == 0` (plus negative mutant `allow_non_tc_tu116`) and `RattleBackwardGate.detect_tensor_cores(props)`: TU116 auto-falls back to exact FP32 (`mode=0`), while Tensor-Core silicon (`RTX 2060S TU106`, `RTX 2080 Ti TU102`, Ampere/Ada/Hopper) dispatches to hardware FP16→FP32 Tensor Cores.

## Reproducing

```bash
# 1. Native Rattle proofs + typing + 23 negative mutants
python3 prove.py

# 2. Pure-Rattle CPU binary
./build.sh && ./out/backward-compute-optimizer

# 3. C-ABI shared library + 29 ctypes smoke checks
python3 build_shared.py

# 4. CUDA sm_75 dW kernel + full CPU/GPU verification suite
nvcc -O3 -arch=sm_75 -shared -Xcompiler -fPIC runtime/backward_dw_rattle.cu -lcublas -o runtime/libbackward_dw_rattle_v1.so
python3 runtime/test_backward_opt.py
```

## Safety & Isolation

- Strictly opt-in (`SG_FAA364_BACKWARD_OPT=1`; default `0` preserves exact baseline).
- Built and verified in an isolated directory/branch (`experiments/rattle-backward-compute-optimizer`); live training, live serving, `main`, and prior experimental branches were not modified.
