# Unified Hardware-Aware Self-Calibrating Low-Memory Rattle Optimizer Suite

This experiment upgrades the Rattle neural-network optimization stack in two coupled directions:

1. **Low-Memory & Low-Overhead Optimizers in Rattle** (`lowmem_kernels.rt`, `gpu-ptx/emit_lowmem_ptx.rt`):
   - `AdamW-FP32` (`8.00 B/param` state, baseline)
   - `Lion-FP32` (`4.00 B/param` state — **50.0% less state**, zero `sqrt`, zero divisions)
   - `Block-256 Q8-AdamW` (`2.03125 B/param` state — **74.6% less state** via per-256-element FP32 scales + `i8`/`u8` quantized moments)
   - `2D Row/Col Factored-NoMom` (`4*(rows + cols)` bytes state for 2D weight matrices — **98.8%–99.98% less state** on large layers)
2. **Unifying Fixed Proved Theory with Live Empirical Hardware Self-Calibration** (`policy.rt`, `self_calibrate_unified.py`):
   - Formal Rattle theorems stay **fixed** (exact state-byte and traffic-byte bounds, pointer-span disjointness, conservative RSS prediction, stale-profile rejection, and unified budget-safe selection).
   - Live isolated subprocess runs of the Rattle library itself measure **real Linux `VmHWM` physical Peak RSS**, realized memory-savings efficiency (permille), and realized wall-clock step speed on the actual host hardware.
   - Any hardware fingerprint change, model-size change, or insufficient trial count causes the formally proved freshness gate (`profile_fresh`) to reject stale empirical profiles (`selected_id = 0`) until recalibrated.

---

## 1. Formally Proved Guarantees (`policy.rt`, `prove.sh`)

Verified single-threaded with `rattle theorem`, `rattle typing`, and `rattle verdict` (0 axioms, 0 holes; native verdict ELF exits `42`; **6/6 negative soundness mutants rejected**):

| Verified Property | Function / Theorem (`policy.rt`) | Negative Mutant Rejected (`rc=1`) |
|---|---|---|
| Exact FP32 AdamW, Lion (`1/2`), Q8 (`blk=256`), and 2D Factored state bytes | `adamw_fp32_state`, `lion_fp32_state`, `adamw_q8_state`, `factored_2d_v_state` | `mutant-q8-bound.rt`, `mutant-factored-2x2.rt`, `mutant-lion-half.rt` |
| Strict memory dominance (`Q8 < AdamW` for `n >= 2`; `2D Factored < full v` for `rows, cols >= 3`) | `adamw_q8_state`, `factored_2d_v_state` | `mutant-q8-bound.rt`, `mutant-factored-2x2.rt` |
| Exact theoretical memory traffic per step (`28N`, `20N`, `16N + 16*ceil(N/256)`, `12N`) | `theo_traffic_bytes` | — |
| Calibration efficiency permille & conservative calibrated RSS (`scale >= 1000‰`) | `cal_efficiency_permille`, `predict_calibrated_rss` | `mutant-cal-eff.rt` |
| Stale-profile rejection (`hw_fp`, `model_n`, `trials >= min_trials`) | `profile_fresh` | `mutant-cal-stale.rt` |
| FFI pointer-span disjointness (enables safe `noalias` slice loops) | `span_disjoint`, `span_ok_q8`, `span_ok_factored` | Runtime FFI alias tests (4/4 rejected) |
| Unified hardware-aware 4-way selector (never selects stale, non-finite, or OOM candidate) | `unified_eligible`, `unified_select4` | `mutant-unified-budget.rt` |

**Honest Proof Boundary:** Formal Rattle proofs cover the integer state/traffic algebra, FFI disjointness checks, freshness gate, and selector soundness in `policy.rt`. They do **not** formally prove IEEE-754 floating-point rounding of `-O3` LLVM codegen (`lowmem_kernels.rt`) or NVIDIA PTX-to-SASS JIT compilation (`gpu-ptx/lowmem_optimizers_sm75.ptx`), which are verified empirically below.

---

## 2. Empirical Hardware Self-Calibration (16.78M Params, `4096 × 4096`)

Fresh isolated subprocesses on `geth` (`UNIFIED-CALIBRATION-AND-BENCH.json`, 5 trials/optimizer, `N = 16,777,216` FP32 params = 64 MiB weights + 64 MiB grads):

| Optimizer | Proved State (MiB) | Proved Saved (MiB) | Measured Peak `VmHWM` (MiB) | Measured Saved (MiB) | Rattle RSS Realization | Proved Traffic Speedup | Measured CPU Step (ms) | Measured CPU Speedup | Speedup Realization |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `AdamW-FP32` | 128.000 | 0.000 | 269.96 | 0.00 | 1000‰ | 1.000× | 38.894 | 1.000× | 100.0% |
| `Lion-FP32` | 64.000 | 64.000 | 205.81 | 64.16 | **1002‰** | 1.400× | **24.402** | **1.594×** | **113.9%** |
| `AdamW-Q8` (`blk=256`) | 32.500 | 95.500 | 174.46 | 95.51 | **1000‰** | 1.743× | 301.395 | **0.129×** | **7.4%** |
| `Factored-NoMom` (`2D`) | 0.031 | 127.969 | 141.87 | 128.10 | **1001‰** | 2.333× | 52.360 | 0.743× | 31.8% |

**Why Unifying Theory + Empirical Calibration Matters:**
- **Memory savings realize at 100.0%–100.2%** of the proved theoretical bounds across all three low-memory optimizers.
- **CPU latency diverges sharply from pure traffic theory**: `Lion-FP32` *exceeds* its `1.40×` traffic bound (`1.594×`, `113.9%`) because removing `sqrt`/divisions eliminates compute stalls, whereas `AdamW-Q8` saves `95.51 MiB` physical RAM (`1000‰`) but runs **`0.129×` as fast as FP32 AdamW on CPU** (`7.4%` realization) due to per-block max-abs reduction and quantization/dequantization overhead. Pure theory without hardware self-calibration would mispredict Q8-AdamW as `1.74×` faster on CPU.

---

## 3. Native `-O3` CPU Kernel Parity & Microbenchmark (`1024 × 1024`, 1 Thread)

From `LOWMEM-KERNEL-PARITY-AND-BENCH.json` (`N = 1,048,576` FP32 params):

| Implementation | Parity vs FP32 Reference | Median Step (ms) | Speedup vs PyTorch CPU AdamW |
|---|---|---:|---:|
| PyTorch CPU `AdamW` (baseline) | Reference | 14.6048 | 1.00× |
| Rattle `rattle_lion_fp32_step` | **`0.0` bit-exact** | **1.2523** | **11.66×** |
| Rattle `rattle_adamw_fp32_step` | Matches FP32 AdamW | 1.9665 | 7.43× |
| Rattle `rattle_factored_nomom_2d_step` | `9.54e-7` max abs (`rel_l2 = 1.09e-7`) | 3.4703 | 4.21× |
| Rattle `rattle_adamw_q8_step` (`blk=256`) | `0.999934` update cosine (`rel_l2 = 6.75e-5`) | 16.7577 | 0.87× |

All 4 negative FFI alias guards (`q8_reject_alias`, `factored_reject_alias`, `lion_reject_alias`, `buf_untouched`) passed.

---

## 4. Actual RTX 2060 (`sm_75`) PTX Verification

Rattle-emitted PTX 7.5 (`gpu-ptx/lowmem_optimizers_sm75.ptx`, SHA-256 `0f14605f6cbf59a55a45a3dc82d43394974f0d924008ca0ef7d26a75df8ea242`) JIT-compiled and executed on Scott's idle NVIDIA GeForce RTX 2060 (driver `610.88`, `0%` util, `8 MiB` VRAM, `62°C`; `gpu-ptx/RTX2060-LOWMEM-VERIFIED.json`):

| GPU Kernel (`sm_75`) | Parity Test Size | Bit Mismatches | Max Abs Error | `4096×4096` State (MiB) | `4096×4096` Median (ms) | Effective Bandwidth |
|---|---:|---:|---:|---:|---:|---:|
| `rattle_lion_step_f32_sm75` | `100,000` (200k floats) | **0** | **`0.0`** | 64.000 | **1.2380 ms** | **271.04 GB/s** |
| `rattle_factored_2d_apply_f32_sm75` | `256×256` (`65,536`) | **0** | **`0.0`** | 0.031 | **1.0438 ms** | **192.88 GB/s** |

- Both negative guard suites (`NaN`/`-lr`/`beta1=1.0`, `rows<3`/`eps=0`/`rv<0`) left device sentinel buffers bit-identical.
- Note: `rattle_factored_2d_apply_f32_sm75` benchmarks the elementwise rank-1 apply kernel and excludes the row/col variance reduction pass.

---

## 5. Scaled ~635K-Parameter Multi-Seed Training (Frozen Real Text, 3 Seeds × 4.5s)

Trained on frozen real bytes (`train-6201.u8`, 248,320 B; `heldout.u8`, 6,912 B; `d=128`, 3 layers, `seq_len=64`, GPT-2 `std=0.02` tied-embedding init -> `init_bpb ≈ 8.01–8.07`, best LR per optimizer from 1.5s pilot sweep, all runs finite):

| Architecture (`n_params`) | Optimizer | Best LR | Opt State (% of AdamW) | Held-out `bpb` (mean ± std) | Steps (4.5s) | Opt Share |
|---|---|---:|---:|---:|---:|---:|
| Causal Transformer (`634,496`) | `AdamW-FP32` | `6e-3` | 100.00% (`5.08 MB`) | **4.8981 ± 0.0482** | 42.3 | 1.87% |
| Causal Transformer (`634,496`) | `AdamW-Q8` | `6e-3` | **25.39%** (`1.29 MB`) | 4.9197 ± 0.0169 | 40.0 | 9.95% |
| Causal Transformer (`634,496`) | `Lion-FP32` | `3e-3` | **50.00%** (`2.54 MB`) | 4.9737 ± 0.0471 | 41.7 | **1.33%** |
| Causal Transformer (`634,496`) | `Factored-NoMom` | `6e-3` | **1.11%** (`56.6 KB`) | 5.0168 ± 0.0332 | 42.3 | 2.54% |
| Gated Dyadic LM (`634,880`) | `AdamW-FP32` | `3e-3` | 100.00% (`5.08 MB`) | **4.3004 ± 0.1019** | 40.3 | 1.78% |
| Gated Dyadic LM (`634,880`) | `AdamW-Q8` | `3e-3` | **25.39%** (`1.29 MB`) | 4.3534 ± 0.1013 | 36.0 | 9.78% |
| Gated Dyadic LM (`634,880`) | `Lion-FP32` | `3e-3` | **50.00%** (`2.54 MB`) | 4.4003 ± 0.1013 | 41.0 | **1.31%** |
| Gated Dyadic LM (`634,880`) | `Factored-NoMom` | `3e-3` | **1.23%** (`62.7 KB`) | 4.4796 ± 0.0782 | 37.7 | 2.41% |

---

## 6. Unified Proved Selector (`rattle_unified_select4`) Decisions

Driven by live calibrated 16.78M-param Peak RSS + scaled Transformer held-out `bpb` (`reserve = 16 MiB`):

| Scenario | Budget (MiB) | Profile Fresh? | Eligible Optimizers | Rattle Selected |
|---|---:|:---:|---|---|
| `oom_120MiB` | 120 | Yes | None | `none` (`0`) |
| `ultra_tight_175MiB` | 175 | Yes | `factored_nomom` | `factored_nomom` (`4`) |
| `tight_210MiB` | 210 | Yes | `adamw_q8`, `factored_nomom` | `adamw_q8` (`3`) |
| `medium_245MiB` | 245 | Yes | `lion_fp32`, `adamw_q8`, `factored_nomom` | `adamw_q8` (`3`) |
| `generous_320MiB` | 320 | Yes | All 4 | `adamw_fp32` (`1`) |
| `stale_profile_320MiB` | 320 | **No** | **None (stale rejected)** | `none` (`0`) |

---

## 7. Reproduction

```bash
# 1. Formal proofs + MIR typing + native verdict ELF + 6 negative mutants
./prove.sh

# 2. Build native -O3 Rattle shared library + parity & 1024x1024 microbenchmark
./build_kernels.sh
python3 verify_lowmem.py

# 3. Run 16.78M-param isolated empirical self-calibration + ~635K-param 3-seed LM benchmarks
python3 self_calibrate_unified.py

# 4. Build Rattle PTX emitter and regenerate sm_75 PTX
./gpu-ptx/build_ptx.sh
```
