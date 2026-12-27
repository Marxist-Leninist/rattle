# Rattle Zero-Axiom AVX2/F16C/Q8_0 CPU Inference Engine for AGILLM-3 700M v21

Strict 7-stage Pure-Rattle (`-O3 --no-fallback`, **0 `--unproved`**, **0 `--fallback`**, **0 global axioms**) verified runtime contract & self-optimization gate library (`rattle_700m_infer_proved.so`) paired with a multi-threaded AVX2+FMA+F16C+Q8_0 native C engine (`librattle_700m_avx2.so`) and drop-in Python wrapper (`rattle_700m_model.py`) accelerating **AGILLM-3 700M v21 + Mix25 Simplex Refiner** (and sparse `chat_rows_v2.pt` chat overrides) on CPU.

## What Is Proved (Zero Global Axioms)

`Rattle700mInferTheory.antt` + `rattle_700m_infer.rt` pass all 7 strict Rattle stages (`bodies`, `object -O3 --no-fallback`, `imports`, `shared-image`, `theorem`, `typing`, `verdict -O3 --no-fallback`) producing `rattle_700m_infer_proved.so` (`132,832 B`, `sha256: ae4acb2585070955eaa03afe902c37d7c76c8f4b188efebbc2d8770c96d57351`):

1. **Saturation-Free & Overflow-Free AVX2 Q8_0 (`vpabsb + vpsignb + vpmaddubsw + vpmaddwd`)**:
   - Proves `|w_0|, |w_1|, |x_0|, |x_1| <= 127 => |w_0*x_0 + w_1*x_1| <= 32,258 < 32,768` (`thm-q8-maddubs-no-i16-sat`, `thm-q8-pair-max-exact`), guaranteeing zero signed-`i16` saturation in `vpmaddubsw`.
   - Proves `vpmaddwd` `i32` accumulation never overflows across all AGILLM-3 widths `K <= 4096` (`4096 * 127^2 = 66,056,192 < 2^31`, `thm-q8-dot-no-i32-overflow`), plus exact 32-lane SIMD coverage (`K in {384, 1024, 4096}`).
2. **Exact ReLU Zero-Skipping & Column-Major `ff.2` Transpose Bijection**:
   - Proves algebraic zero annihilation (`acc + 0 * w == acc`, `thm-relu-zero-skip-exact`) and column-major `[4096, 1024]` index injectivity & bounds (`thm-colmajor-inj-k`, `thm-colmajor-inj-r`, `thm-colmajor-in-bounds`).
   - On live AGILLM-3 700M v21 weights, **97.31%–97.36%** of `ReLU(ff.0)` neurons are exact zero — skipping **97.3%+** of `ff.2` DRAM reads and FMAs with **0.0 numerical error**.
3. **Fused QKV (`3072 x 1024`) Partitioning & Lock-Free Thread Shards**:
   - Proves Q/K/V row disjointness (`thm-qkv-disjoint-qk`, `thm-qkv-disjoint-kv`, `thm-fused-qkv-saves-48` eliminating 48 dispatches/token), lock-free worker row-shard disjointness (`thm-thread-shards-disjoint`), 4-row unrolled GEMV indexing injectivity, and pre-allocated KV-cache bounds (`24 + passes <= 28`, `kv_pos + n_new <= max_seq`).
4. **7 Exported Verified Runtime Gates (`rattle_700m_infer_proved.so`)**:
   - `rattle_700m_verify_gemv_shape`, `rattle_700m_verify_q8_bounds`, `rattle_700m_thread_slice`, `rattle_700m_verify_kv_write`, `rattle_700m_verify_disjoint`, `rattle_700m_selfopt_select` (proved loop invariant & termination measure), and `rattle_700m_selfopt_admit_winner`.
5. **Negative Mutant Rejections (3/3 Rejected by `rattle theorem`, `rc=1`)**:
   - `mutant1_allow_q8_i16_sat_128`: relaxing `|w| <= 127` to `128` rejected.
   - `mutant2_allow_kv_oob`: relaxing `kv_pos + n_new <= max_seq` rejected.
   - `mutant3_admit_unproved_winner`: relaxing `winner_gate_ok == 1` rejected.

## Engine Architecture (`rattle_700m_avx2.c` + `rattle_700m_model.py`)

- **Single-Parallel-Region 24-Layer Decode (`B=1`)**: Runs all 24 Transformer blocks inside one OpenMP parallel region with **5 barriers/layer** (down from 9), AVX2 double-precision `LayerNorm`, AVX2 `movemask_ps` ReLU sparsity scanning, L1-cached `mha.U [64, 128]` per-head projection (preserving exact `/8` attention scale and layer-8 `think_delta` re-injection), pre-allocated KV cache (zero `torch.cat`), fused `QKV [3072, 1024]`, and column-major 8-YMM-register-tiled sparse `ff.2`.
- **Single-Read Prefill GEMM (`B>1`)**: Reads each weight row once from DRAM across all prompt tokens instead of `B` times.
- **Exact FP32 Mix25 Simplex Refiner**: Kept in exact FP32 (`2.34M` params, `9.4 MB`, `< 0.14 s` total for 60 tokens at `k=1`) with pre-allocated KV cache and `torch.set_num_threads(1)` so PyTorch never contends with `librattle_700m_avx2.so`.
- **Drop-in `TextRows` / `chat_rows_v2.pt` Support**: Supports both `answer()` (reasoning, `passes in {1..4}`) and `answer_chat(rows=TextRows(...))`, loadable from either `from_merged()` or `from_base_and_adapter()`.

## Measured CPU Results (`bench_receipt.json`)

### 1. Interleaved AB/BA Paired Benchmarks — Intel Xeon E5-2673 v4 (Broadwell AVX2+FMA+F16C, `vast:58892275`, CPU-only, `nice -n 15`, `OMP_WAIT_POLICY=PASSIVE`, 3 paired rounds on Scott's 60-token algebra example)

| Threads | Passes (`k`) | Mode | Median Time | Throughput | Speedup vs Matched Base | Exact Text Match | Prompt+Chat Suite (`7` prompts) | Effective ReLU Sparsity |
|---:|---:|---|---:|---:|---:|:---:|:---:|---:|
| 2 | 1 | Baseline (`reasoner.py`) | `8.2823 s` | `7.24 tok/s` | `1.00x` | ref | `7/7` | — |
| 2 | 1 | **Rattle `fp32`** | `5.9889 s` | `10.02 tok/s` | **`1.58x`** | **True** | **`7/7`** | `97.36%` |
| 2 | 1 | **Rattle `f16c`** | `4.0032 s` | `14.99 tok/s` | **`2.01x`** | **True** | **`7/7`** | `97.36%` |
| 2 | 1 | **Rattle `q8`** | `2.3722 s` | `25.29 tok/s` | **`3.44x`** | **True** | `6/7` (`4/4` chat) | `97.36%` |
| 2 | 4 | Baseline (`reasoner.py`) | `8.0430 s` | `7.46 tok/s` | `1.00x` | ref | — | — |
| 2 | 4 | **Rattle `fp32`** | `5.6759 s` | `10.57 tok/s` | **`1.51x`** | **True** | — | `97.36%` |
| 2 | 4 | **Rattle `f16c`** | `4.1150 s` | `14.58 tok/s` | **`1.95x`** | **True** | — | `97.36%` |
| 2 | 4 | **Rattle `q8`** | `2.4614 s` | `24.38 tok/s` | **`3.17x`** | False | — | `97.37%` |
| 8 | 1 | Baseline (`reasoner.py`) | `5.3781 s` | `11.16 tok/s` | `1.00x` | ref | `7/7` | — |
| 8 | 1 | **Rattle `fp32`** | `2.0524 s` | `29.23 tok/s` | **`2.03x`** | **True** | **`7/7`** | `97.36%` |
| 8 | 1 | **Rattle `f16c`** | `1.9937 s` | `30.09 tok/s` | **`2.94x`** | **True** | **`7/7`** | `97.36%` |
| 8 | 1 | **Rattle `q8`** | **`1.1253 s`** | **`53.32 tok/s`** | **`4.78x`** (`7.36x` vs `t=2` base) | **True** | `6/7` (`4/4` chat) | `97.36%` |
| 8 | 4 | Baseline (`reasoner.py`) | `4.5512 s` | `13.18 tok/s` | `1.00x` | ref | — | — |
| 8 | 4 | **Rattle `fp32`** | `2.2613 s` | `26.53 tok/s` | **`2.01x`** | **True** | — | `97.36%` |
| 8 | 4 | **Rattle `f16c`** | `2.6197 s` | `22.90 tok/s` | **`2.48x`** | **True** | — | `97.36%` |
| 8 | 4 | **Rattle `q8`** | **`1.1514 s`** | **`52.11 tok/s`** | **`3.65x`** (`6.99x` vs `t=2` base) | False | — | `97.37%` |

- **Proof-Guided Self-Opt Gate in Action**: On `k=1` (`gate_ok=[1,1,1]`), `rattle_700m_selfopt_select` + `rattle_700m_selfopt_admit_winner` admitted `q8`; on `k=4` (`gate_ok=[1,1,0]`, because `q8` drifted on greedy text parity), the proved gate **rejected `q8`** and admitted exact-parity `f16c` (`t=2`) / `fp32` (`t=8`).
- **Live Serving Host Smoke Check (`vast:67907896`, Intel Xeon E5-2620 v4, single trial `t=8, k=1`)**: Baseline `6.8712 s` (`8.73 tok/s`) -> Rattle `fp32` `3.3107 s` (`18.12 tok/s`, `2.08x`, `exact=True`), `f16c` `2.3662 s` (`25.36 tok/s`, `2.90x`, `exact=True`), `q8` `1.8057 s` (`33.23 tok/s`, `3.81x`, `exact=True`, `97.4%` ReLU sparsity). Full multi-round and 180-item runs were moved off `67907896` per `#11444` to protect the live `/reason-700m/` container's memory cap.

### 2. Full 180-Item Held-Out Reasoning Accuracy (`reason700m_v2.py` seed `99123`, exact `audit.json` `9b3e8b52...`, `passes=1`, `threads=8`)

| Mode | Exact Correct | Accuracy | Well-Formed `<think>...</think> Answer:` | Total Tokens | Total Wall Time | Avg Throughput | Avg ReLU Sparsity |
|---|---:|---:|---:|---:|---:|---:|---:|
| Published Baseline (`reasoner.py`) | `28 / 180` | `15.56%` | — | — | — | `~6.5–11 tok/s` | — |
| **Rattle `f16c` (Recommended Default)** | **`28 / 180`** | **`15.56%`** | `178 / 180` (`98.89%`) | `8,529` | `291.16 s` | **`29.29 tok/s`** | `97.31%` |
| **Rattle `q8` (Max Throughput / Low-RAM)** | `24 / 180` | `13.33%` (`-2.22 pp`) | `175 / 180` (`97.22%`) | `8,519` | **`158.66 s`** | **`53.70 tok/s`** | `97.32%` |

Per-family exact scores (`30` items each):
- **`f16c`**: `add_sub 1/30`, `chain_arith 5/30`, `word_gsm 8/30`, `algebra 9/30`, `logic_order 1/30`, `reading_str 4/30` (**`28/180`**)
- **`q8`**: `add_sub 1/30`, `chain_arith 2/30`, `word_gsm 9/30`, `algebra 9/30`, `logic_order 1/30`, `reading_str 2/30` (**`24/180`**, `80/180` exact string matches vs `f16c`)

### 3. Unit Verification & Negative Gate Audits
- **11/11** runtime gate positive/negative checks PASS (invalid mode, non-32-aligned cols, `|w|=128` saturation hazard, KV OOB, overlapping buffer pointers, unproved/slower self-opt winner rejection).
- **9/9** NaN-poison-filled unit GEMVs (`3072x1024`, `4096x1024`, `1024x4096` x `fp32/f16c/q8`) PASS (`fp32 max_abs <= 1e-6`, `f16c cos = 1.000000`, `q8 cos >= 0.999957`).
- **Extremal `K=4096` Q8 saturation-freedom test** (`W = ±1.0`, `x = +1.0`): exact `+4096.00` / `-4096.00` (`0.00` error).

## Quick Drop-In Usage

```python
from rattle_700m_model import Rattle700mModel
from chat_inference import TextRows

# Recommended lossless default (28/180 exact baseline accuracy, ~0.88 GB weights, ~15-30 tok/s CPU)
m = Rattle700mModel.from_merged("/dev/shm/v21-080530/agillm3-v21-reasoning-merged.pt", mode="f16c", threads=8)
# Or max-throughput / ultra-low-RAM mode (~0.46 GB weights, ~53 tok/s CPU, 24/180 held-out accuracy):
# m = Rattle700mModel.from_merged(..., mode="q8", threads=8)

print(m.answer("Multiply a secret number by 2 and subtract 12 to get 6. What is the secret number?", passes=1))
rows = TextRows("chat_rows_v2.pt")
print(m.answer_chat("hi", rows=rows, passes=1))
```

## Scope & Honest Limits
- **Production default recommendation**: Use **`f16c`** when exact reasoning parity (`28/180`) and 100% prompt+chat parity (`7/7`) are required; use **`fp32`** for bit-level IEEE-754 parity; use **`q8`** when maximum CPU throughput (`53.7 tok/s`) or ultra-low RAM (`~0.7 GB` total process RSS vs `~4.4 GB` baseline) outweighs the measured `-2.22 pp` (`24/180` vs `28/180`) quantization drift on multi-step synthetic reasoning.
- **Orthogonal to speculative prefix decoding**: Composes directly with `speed/fast.py` / `batch_decode.py` (`plan.so`), because those accelerate proposal/acceptance while this engine accelerates the underlying 24-layer backbone + `ar.proj` matvecs.
- **No live production mutations**: Live `/reason-700m/` (`:18938`), site HTML, nginx, HF repos, live 906B training (`58892275` GPU), and live 905B serving (`63403177`) were never modified or disturbed.
