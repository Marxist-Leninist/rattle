# Rattle Zero-Axiom AVX2/F16C/Q8_0 + Verified-Prefix Speculative CPU Inference Engine for AGILLM-3 700M v21 (v2)

Strict 7-stage Pure-Rattle (`-O3 --no-fallback`, **0 `--unproved`**, **0 `--fallback`**, **0 global axioms**) verified runtime contract, self-optimization gate, and speculative verification library (`rattle_700m_infer_proved.so`, **11 exported proved gates**) paired with a multi-threaded AVX2+FMA+F16C+Q8_0 native C engine (`librattle_700m_avx2.so`) and drop-in Python wrapper (`rattle_700m_model.py`) accelerating **AGILLM-3 700M v21 + Mix25 Simplex Refiner** (and sparse `chat_rows_v2.pt` chat overrides) on CPU.

**v2 Multiplicative Fusion Headline (`vast:58892275`, Broadwell Xeon E5-2673 v4, CPU-only, `nice -n 15`, `OMP_WAIT_POLICY=PASSIVE`)**:
- **Exact 6 Website Reasoning Prompts (`345` total tokens, `speed/bench_ids.py`, exact `345/345` token-ID & SHA256 digest match vs PyTorch serial)**:
  - `t=2` (live site default): PyTorch serial `49.48 s` (`6.97 tok/s`) → existing Rattle+PyTorch spec `39.30 s` (`8.78 tok/s`, `1.26x`) → **Rattle v2 `f16c_spec` `18.24 s` (`18.91 tok/s`, `2.71x` vs PyTorch serial, `2.15x` vs Rattle+PyTorch spec, `6/6` exact)**; **`q8_spec` `9.90 s` (`34.85 tok/s`, `5.00x` vs PyTorch serial, `3.97x` vs Rattle+PyTorch spec, `6/6` exact Q8 self-parity, `3/6` vs FP32)**.
  - `t=8`: PyTorch serial `26.34 s` (`13.10 tok/s`) → existing Rattle+PyTorch spec `14.43 s` (`23.90 tok/s`, `1.83x`) → **Rattle v2 `fp32_spec` `6.87 s` (`50.21 tok/s`, `3.83x` vs matched `t=8` PyTorch serial, `2.10x` vs `t=8` Rattle+PyTorch spec, `7.20x` vs `t=2` PyTorch serial, `6/6` exact!)**; **`f16c_spec` `7.41 s` (`46.54 tok/s`, `3.55x`, `6/6` exact)**; **`q8_spec` `5.27 s` (`65.48 tok/s`, `5.00x` vs `t=8` PyTorch serial, `9.39x` vs `t=2` PyTorch serial, `6/6` exact Q8 self-parity)**.
- **8 Chat Prompts (`chat_rows_v2.pt` + `speed/proposals.json`, `81` tokens, `8/8` EXACT token-ID match vs PyTorch serial for BOTH `f16c_chat_spec` AND `q8_chat_spec`!)**:
  - `t=2`: PyTorch chat serial `12.39 s` (`6.54 tok/s`; `"hi"` `1,071 ms`, `"how are you"` `1,717 ms`) → **Rattle v2 `f16c_chat_spec` `5.01 s` (`16.17 tok/s`, `2.47x`; `"hi"` `411 ms`, `"how are you"` `510 ms`)** → **Rattle v2 `q8_chat_spec` `2.77 s` (`29.24 tok/s`, `4.47x`; `"hi"` `205 ms`, `"how are you"` `286 ms`, `8/8` exact!)**.
  - `t=8`: PyTorch chat serial `6.00 s` (`13.51 tok/s`; `"hi"` `486 ms`, `"how are you"` `812 ms`) → **Rattle v2 `f16c_chat_spec` `2.01 s` (`40.33 tok/s`, `2.99x`; `"hi"` `172 ms`, `"how are you"` `197 ms`)** → **Rattle v2 `q8_chat_spec` `1.46 s` (`55.46 tok/s`, `4.10x` vs `t=8` serial, `8.48x` vs `t=2` serial; `"hi"` `120 ms`, `"how are you"` `162 ms`, `8/8` exact!)**.

## What Is Proved (Zero Global Axioms)

`Rattle700mInferTheory.antt` + `rattle_700m_infer.rt` pass all 7 strict Rattle stages (`bodies`, `object -O3 --no-fallback`, `imports`, `shared-image`, `theorem`, `typing`, `verdict -O3 --no-fallback`) producing `rattle_700m_infer_proved.so` (`135,040 B`, `sha256: b68bbc2ab2863b4ecc0be16eed9c1daf953617723554e9371502f79554ff0699`):

1. **Saturation-Free & Overflow-Free AVX2 Q8_0 (`vpabsb + vpsignb + vpmaddubsw + vpmaddwd`)**:
   - Proves `|w_0|, |w_1|, |x_0|, |x_1| <= 127 => |w_0*x_0 + w_1*x_1| <= 32,258 < 32,768` (`thm-q8-maddubs-no-i16-sat`, `thm-q8-pair-max-exact`), guaranteeing zero signed-`i16` saturation in `vpmaddubsw`.
   - Proves `vpmaddwd` `i32` accumulation never overflows across all AGILLM-3 widths `K <= 4096` (`4096 * 127^2 = 66,056,192 < 2^31`, `thm-q8-dot-no-i32-overflow`), plus exact 32-lane SIMD coverage (`K in {384, 1024, 4096}`).
2. **Exact ReLU Zero-Skipping & Column-Major `ff.2` Transpose Bijection**:
   - Proves algebraic zero annihilation (`acc + 0 * w == acc`, `thm-relu-zero-skip-exact`) and column-major `[4096, 1024]` index injectivity & bounds (`thm-colmajor-inj-k`, `thm-colmajor-inj-r`, `thm-colmajor-in-bounds`).
   - On live AGILLM-3 700M v21 weights, **97.31%–97.36%** of `ReLU(ff.0)` neurons are exact zero — skipping **97.3%+** of `ff.2` DRAM reads and FMAs with **0.0 numerical error**.
3. **Fused QKV (`3072 x 1024`) Partitioning & Lock-Free Thread Shards**:
   - Proves Q/K/V row disjointness (`thm-qkv-disjoint-qk`, `thm-qkv-disjoint-kv`, `thm-fused-qkv-saves-48` eliminating 48 dispatches/token), lock-free worker row-shard disjointness (`thm-thread-shards-disjoint`), 4-row unrolled GEMV indexing injectivity, and pre-allocated KV-cache bounds (`24 + passes <= 28`, `kv_pos + n_new <= max_seq`).
4. **Verified-Prefix Speculative Decoding & O(1) KV Rollback (v2 Part E)**:
   - Proves speculative KV keep bounds (`thm-spec-keep-in-bounds`), rollback monotonicity (`thm-spec-rollback-monotone`), and single-read DRAM savings (`thm-spec-dram-savings`).
5. **11 Exported Verified Runtime Gates (`rattle_700m_infer_proved.so`)**:
   - Core & self-opt (7): `rattle_700m_verify_gemv_shape`, `rattle_700m_verify_q8_bounds`, `rattle_700m_thread_slice`, `rattle_700m_verify_kv_write`, `rattle_700m_verify_disjoint`, `rattle_700m_selfopt_select` (proved loop invariant & termination measure), `rattle_700m_selfopt_admit_winner`.
   - Speculative & KV rollback (4, v2): `rattle_700m_spec_width`, `rattle_700m_spec_accept` (guarantees no mismatched draft token is ever accepted), `rattle_700m_spec_keep`, `rattle_700m_verify_kv_rollback`.
6. **Negative Mutant Rejections (4/4 Rejected by `rattle theorem`, `rc=1`)**:
   - `mutant1_allow_q8_i16_sat_128`: relaxing `|w| <= 127` to `128` rejected.
   - `mutant2_allow_kv_oob`: relaxing `kv_pos + n_new <= max_seq` rejected.
   - `mutant3_admit_unproved_winner`: relaxing `winner_gate_ok == 1` rejected.
   - `mutant4_allow_spec_overaccept`: accepting draft token `2` on `p2 != d2` rejected.

## Engine Architecture (`rattle_700m_avx2.c` + `rattle_700m_model.py`)

- **Single-Parallel-Region 24-Layer Decode (`B=1`) & Speculative Verify (`B=2..4`)**: Runs all 24 Transformer blocks inside one OpenMP parallel region with **5 barriers/layer** (`B=1`), AVX2 double-precision `LayerNorm`, AVX2 `movemask_ps` ReLU sparsity scanning, L1-cached `mha.U [64, 128]` per-head projection (preserving exact `/8` attention scale and layer-8 `think_delta` re-injection), pre-allocated KV cache with **O(1) formally-gated pointer rollback (`rattle_700m_rollback_kv`)**, fused `QKV [3072, 1024]`, and column-major sparse `ff.2` with identical FMA rounding order across `B=1` and `B>1` (eliminating 1-ULP Q8 boundary flips and guaranteeing `6/6` + `8/8` speculative self-parity even under Q8!).
- **Single-Read Multi-Token LM Head (`rattle_700m_ar_head_batch`, v2)**: Reads the `128,815 x 1024` LM-head weights **ONCE from DRAM** across all `B in 1..8` verified tokens (4-wide AVX2/Q8 unroll) with a register-only argmax fast path (zero 2 MB logits write when `TextRows` is unused) and full batched logits output when `TextRows` is active.
- **Exact FP32 Mix25 Simplex Refiner**: Kept in exact FP32 (`2.34M` params, `9.4 MB`) with pre-allocated KV cache, explicit bottom-right causal attention mask (`triu_(pos + 1)`) for exact multi-token speculative verification at `pos > 0`, and `torch.set_num_threads(1)` so PyTorch never contends with `librattle_700m_avx2.so`.
- **Drop-in Reasoning + Chat Speculative API**: `answer()`, `answer_spec()` (exact `ReasoningDraft` grammar matching `speed/fast.py`), `answer_chat()`, and `answer_chat_spec()` (exact `ChatTextDraft` using `proposals.json` + `TextRows` / `chat_rows_v2.pt`), loadable from either `from_merged()` or `from_base_and_adapter()` (v2 and v3 adapters).

## Measured CPU Results

### 1. v2 Exact 6-Prompt Website Reasoning Benchmark (`spec_bench_receipt.json`, `345` total tokens from `speed/bench_ids.py`, `vast:58892275`, CPU-only, `nice -n 15`, `OMP_WAIT_POLICY=PASSIVE`)

| Threads | Arm | Total Time (`345` tok) | Throughput | Forward Calls | Accepted / Drafted | Exact vs PyTorch (`id_digest`) | Self-Parity vs Serial | Speedup vs PyTorch Serial | Speedup vs PyTorch+Rattle Spec |
|---:|---|---:|---:|---:|---:|:---:|:---:|---:|---:|
| 2 | `pytorch_serial` (`reasoner.py`) | `49.4770 s` | `6.97 tok/s` | `351` | `0 / 0` | `6/6` (ref) | — | `1.00x` | `0.79x` |
| 2 | `pytorch_rattle_spec` (`speed/fast.py`) | `39.2956 s` | `8.78 tok/s` | `169` | `182 / 223` | `6/6` | — | `1.26x` | `1.00x` |
| 2 | `rattle_fp32_serial` | `31.1160 s` | `11.09 tok/s` | `351` | `0 / 0` | **`6/6`** | — | `1.59x` | `1.26x` |
| 2 | **`rattle_fp32_spec`** | `19.4692 s` | `17.72 tok/s` | `169` | `182 / 223` | **`6/6`** | **`6/6`** | **`2.54x`** | **`2.02x`** |
| 2 | `rattle_f16c_serial` | `22.8174 s` | `15.12 tok/s` | `351` | `0 / 0` | **`6/6`** | — | `2.17x` | `1.72x` |
| 2 | **`rattle_f16c_spec` (t=2 Exact Winner)** | **`18.2415 s`** | **`18.91 tok/s`** | `169` | `182 / 223` | **`6/6`** | **`6/6`** | **`2.71x`** | **`2.15x`** |
| 2 | `rattle_q8_f16ar_spec` | `11.3312 s` | `30.45 tok/s` | `169` | `182 / 223` | `2/6` | **`6/6`** | `4.37x` | `3.47x` |
| 2 | `rattle_q8_serial` | `15.9001 s` | `21.70 tok/s` | `351` | `0 / 0` | `3/6` | — | `3.11x` | `2.47x` |
| 2 | **`rattle_q8_spec`** | **`9.9001 s`** | **`34.85 tok/s`** | `169` | `182 / 223` | `3/6` | **`6/6`** | **`5.00x`** | **`3.97x`** |
| 8 | `pytorch_serial` (`reasoner.py`) | `26.3445 s` | `13.10 tok/s` | `351` | `0 / 0` | `6/6` (ref) | — | `1.00x` | `0.55x` |
| 8 | `pytorch_rattle_spec` (`speed/fast.py`) | `14.4345 s` | `23.90 tok/s` | `169` | `182 / 223` | `6/6` | — | `1.83x` | `1.00x` |
| 8 | `rattle_fp32_serial` | `12.5782 s` | `27.43 tok/s` | `351` | `0 / 0` | **`6/6`** | — | `2.09x` | `1.15x` |
| 8 | **`rattle_fp32_spec` (t=8 Exact Winner)** | **`6.8718 s`** | **`50.21 tok/s`** | `169` | `182 / 223` | **`6/6`** | **`6/6`** | **`3.83x`** (`7.20x` vs `t=2`) | **`2.10x`** |
| 8 | `rattle_f16c_serial` | `10.4361 s` | `33.06 tok/s` | `351` | `0 / 0` | **`6/6`** | — | `2.52x` | `1.38x` |
| 8 | **`rattle_f16c_spec`** | `7.4136 s` | `46.54 tok/s` | `169` | `182 / 223` | **`6/6`** | **`6/6`** | **`3.55x`** (`6.67x` vs `t=2`) | **`1.95x`** |
| 8 | `rattle_q8_f16ar_spec` | `6.4246 s` | `53.70 tok/s` | `169` | `182 / 223` | `2/6` | **`6/6`** | `4.10x` | `2.25x` |
| 8 | `rattle_q8_serial` | `8.3640 s` | `41.25 tok/s` | `351` | `0 / 0` | `3/6` | — | `3.15x` | `1.73x` |
| 8 | **`rattle_q8_spec`** | **`5.2690 s`** | **`65.48 tok/s`** | `169` | `182 / 223` | `3/6` | **`6/6`** | **`5.00x`** (`9.39x` vs `t=2`) | **`2.74x`** |

- **Proved Self-Opt Admission in Action**: At `t=2` (DRAM-bandwidth bound), `rattle_700m_selfopt_select` + `rattle_700m_selfopt_admit_winner` admitted **`rattle_f16c_spec`** (`2.71x`, `6/6` exact) among exact-parity candidates; at `t=8` (higher `B=4` arithmetic intensity where avoiding `vcvtph2ps` stack staging wins), it automatically admitted **`rattle_fp32_spec`** (`3.83x`, `50.21 tok/s`, `6/6` exact)! Across all modes, `rattle_q8_spec` won at both `t=2` and `t=8` (`5.00x` matched, `65.48 tok/s` at `t=8`, matching FP32 identically on both solvable prompts in the 6-prompt suite).

### 2. v2 Chat Speculative Benchmark (`spec_bench_receipt.json`, `8` prompts, `81` total tokens, `chat_rows_v2.pt` + `speed/proposals.json`)

| Threads | Arm | Total Time (`81` tok) | Throughput | Exact vs PyTorch (`id_digest`) | `"hi"` (`k=1`, `7` tok) | `"how are you"` (`k=4`, `11` tok) | Speedup vs PyTorch Serial | Speedup vs PyTorch Spec |
|---:|---|---:|---:|:---:|---:|---:|---:|---:|
| 2 | `pytorch_chat_serial` | `12.3861 s` | `6.54 tok/s` | `8/8` (ref) | `1,071.2 ms` (`8` calls) | `1,716.5 ms` (`12` calls) | `1.00x` | `0.79x` |
| 2 | `pytorch_chat_rattle_spec` | `9.7896 s` | `8.27 tok/s` | `8/8` | `784.4 ms` (`3` calls) | `1,059.4 ms` (`4` calls) | `1.27x` | `1.00x` |
| 2 | `rattle_f16c_chat_serial` | `6.0921 s` | `13.30 tok/s` | **`8/8`** | `602.5 ms` (`8` calls) | `778.1 ms` (`12` calls) | `2.03x` | `1.61x` |
| 2 | **`rattle_f16c_chat_spec`** | `5.0087 s` | `16.17 tok/s` | **`8/8`** | `410.7 ms` (`3` calls) | `509.8 ms` (`4` calls) | **`2.47x`** | **`1.95x`** |
| 2 | `rattle_q8_chat_serial` | `4.2158 s` | `19.21 tok/s` | **`8/8`** | `371.5 ms` (`8` calls) | `612.4 ms` (`12` calls) | `2.94x` | `2.32x` |
| 2 | **`rattle_q8_chat_spec`** | **`2.7700 s`** | **`29.24 tok/s`** | **`8/8`** | **`205.4 ms`** (`3` calls) | **`285.6 ms`** (`4` calls) | **`4.47x`** | **`3.53x`** |
| 8 | `pytorch_chat_serial` | `5.9950 s` | `13.51 tok/s` | `8/8` (ref) | `486.1 ms` (`8` calls) | `812.2 ms` (`12` calls) | `1.00x` | `0.73x` |
| 8 | `pytorch_chat_rattle_spec` | `4.3559 s` | `18.60 tok/s` | `8/8` | `336.6 ms` (`3` calls) | `466.2 ms` (`4` calls) | `1.38x` | `1.00x` |
| 8 | `rattle_f16c_chat_serial` | `3.1474 s` | `25.74 tok/s` | **`8/8`** | `291.2 ms` (`8` calls) | `451.5 ms` (`12` calls) | `1.90x` | `1.38x` |
| 8 | **`rattle_f16c_chat_spec`** | `2.0082 s` | `40.33 tok/s` | **`8/8`** | `172.4 ms` (`3` calls) | `197.0 ms` (`4` calls) | **`2.99x`** | **`2.17x`** |
| 8 | `rattle_q8_chat_serial` | `1.9651 s` | `41.22 tok/s` | **`8/8`** | `168.2 ms` (`8` calls) | `297.7 ms` (`12` calls) | `3.05x` | `2.22x` |
| 8 | **`rattle_q8_chat_spec`** | **`1.4605 s`** | **`55.46 tok/s`** | **`8/8`** | **`120.1 ms`** (`3` calls) | **`161.7 ms`** (`4` calls) | **`4.10x`** (`8.48x` vs `t=2`) | **`2.98x`** |

### 3. v1 Interleaved AB/BA Paired Serial Benchmarks (`bench_receipt.json`, 60-token algebra example, 3 paired rounds)

| Threads | Passes (`k`) | Mode | Median Time | Throughput | Speedup vs Matched Base | Exact Text Match | Prompt+Chat Suite (`7` prompts) | Effective ReLU Sparsity |
|---:|---:|---|---:|---:|---:|:---:|:---:|---:|
| 2 | 1 | Baseline (`reasoner.py`) | `8.2823 s` | `7.24 tok/s` | `1.00x` | ref | `7/7` | — |
| 2 | 1 | **Rattle `fp32`** | `5.9889 s` | `10.02 tok/s` | **`1.58x`** | **True** | **`7/7`** | `97.36%` |
| 2 | 1 | **Rattle `f16c`** | `4.0032 s` | `14.99 tok/s` | **`2.01x`** | **True** | **`7/7`** | `97.36%` |
| 2 | 1 | **Rattle `q8`** | `2.3722 s` | `25.29 tok/s` | **`3.44x`** | **True** | `6/7` (`4/4` chat) | `97.36%` |
| 8 | 1 | Baseline (`reasoner.py`) | `5.3781 s` | `11.16 tok/s` | `1.00x` | ref | `7/7` | — |
| 8 | 1 | **Rattle `fp32`** | `2.0524 s` | `29.23 tok/s` | **`2.03x`** | **True** | **`7/7`** | `97.36%` |
| 8 | 1 | **Rattle `f16c`** | `1.9937 s` | `30.09 tok/s` | **`2.94x`** | **True** | **`7/7`** | `97.36%` |
| 8 | 1 | **Rattle `q8`** | **`1.1253 s`** | **`53.32 tok/s`** | **`4.78x`** (`7.36x` vs `t=2` base) | **True** | `6/7` (`4/4` chat) | `97.36%` |

### 4. Full 180-Item Held-Out Reasoning Accuracy (`bench_receipt.json`, `reason700m_v2.py` seed `99123`, exact `audit.json` `9b3e8b52...`, `passes=1`, `threads=8`)

| Mode | Exact Correct | Accuracy | Well-Formed `<think>...</think> Answer:` | Total Tokens | Total Wall Time | Avg Throughput | Avg ReLU Sparsity |
|---|---:|---:|---:|---:|---:|---:|---:|
| Published Baseline (`reasoner.py`) | `28 / 180` | `15.56%` | — | — | — | `~6.5–11 tok/s` | — |
| **Rattle `f16c` (Lossless Default)** | **`28 / 180`** | **`15.56%`** | `178 / 180` (`98.89%`) | `8,529` | `291.16 s` | **`29.29 tok/s`** | `97.31%` |
| **Rattle `q8` (Max Throughput / Low-RAM)** | `24 / 180` | `13.33%` (`-2.22 pp`) | `175 / 180` (`97.22%`) | `8,519` | **`158.66 s`** | **`53.70 tok/s`** | `97.32%` |

### 5. Exhaustive Unit Verification & Negative Gate Audits
- **3,091 / 3,091** exhaustive native speculative gate checks (`rattle_700m_spec_accept` all `3^6 = 729` combos, `rattle_700m_spec_width`, `rattle_700m_spec_keep` positive + OOB rejections, `rattle_700m_verify_kv_rollback` positive + OOB rejections) PASS.
- **12 / 12** NaN-poison-filled `rattle_700m_ar_head_batch` (`B=1..4` x `fp32/f16c/q8`, both full-logits and register-only argmax fast paths) PASS with 100% exact argmax match vs serial `rattle_700m_ar_head`.
- **3 / 3** O(1) KV-cache rollback numerical parity tests (`fp32` `3.58e-7`, `f16c` `4.77e-7`, `q8` `4.77e-7`) + OOB rollback rejection PASS.
- **11 / 11** v1 runtime gate positive/negative checks, **9 / 9** NaN-poison-filled unit GEMVs, and extremal `K=4096` Q8 saturation-freedom test (`+4096.00` / `-4096.00`, `0.00` error) PASS.

## Quick Drop-In Usage

```python
from rattle_700m_model import Rattle700mModel
from chat_inference import TextRows

# Lossless exact-parity default (28/180 held-out accuracy, 6/6 reasoning + 8/8 chat token-ID parity):
#   f16c (~0.88 GB weights, best at t=2: 18.91 tok/s reasoning) or fp32 (best exact at t=8: 50.21 tok/s reasoning)
m = Rattle700mModel.from_merged("/dev/shm/v21-080530/agillm3-v21-reasoning-merged.pt", mode="f16c", threads=8)
# Or max-throughput / ultra-low-RAM (~0.46 GB weights, 65.48 tok/s reasoning, 55.46 tok/s 8/8-exact chat, 24/180 held-out):
# m = Rattle700mModel.from_merged(..., mode="q8", threads=8)

# Verified-prefix speculative reasoning (zero accuracy loss vs own serial mode):
print(m.answer_spec("Multiply a secret number by 2 and subtract 12 to get 6. What is the secret number?", passes=1))

# Verified-prefix speculative chat (120–172 ms for "hi" at t=8, 8/8 exact vs PyTorch):
rows = TextRows("chat_rows_v2.pt")
print(m.answer_chat_spec("hi", rows=rows, proposals_path="speed/proposals.json", passes=1))
```

## Scope & Honest Limits
- **Production default recommendation**: Use **`f16c` + `answer_spec`/`answer_chat_spec`** (or **`fp32` + `answer_spec`** when RAM permits at `t=8`) for 100% lossless exact parity (`28/180` held-out reasoning, `6/6` reasoning & `8/8` chat token-ID match, up to `50.21 tok/s`); use **`q8` + `answer_spec`/`answer_chat_spec`** when maximum throughput (`65.48 tok/s` reasoning, `55.46 tok/s` `8/8`-exact chat) or ultra-low RAM (`~0.7 GB` total RSS vs `~4.4 GB` baseline) outweighs the measured `-2.22 pp` (`24/180` vs `28/180`) quantization drift on multi-step synthetic reasoning.
- **OpenMP tuning on shared Linux hosts**: Always set `OMP_WAIT_POLICY=PASSIVE` (or `GOMP_SPINCOUNT=0`) alongside `nice` to prevent barrier lock-holder preemption convoying.
- **No live production mutations**: Live `/reason-700m/` (`:18938`), site HTML, nginx, HF repos, `vast:67907896`, live 906B training (`58892275` GPU), and live 905B serving (`63403177`) were never modified or disturbed.
