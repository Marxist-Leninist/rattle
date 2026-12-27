# Rattle Zero-Axiom AVX2/F16C/Q8_0 + Speculative + Multi-Turn AlphaEdit CPU Engine for AGILLM-3 700M v21 (v3)

Strict 7-stage Pure-Rattle (`-O3 --no-fallback`, **0 `--unproved`**, **0 `--fallback`**, **0 global axioms**) verified runtime contract, self-optimization, speculative verification, and multi-turn KV-prefix reuse library (`rattle_700m_infer_proved.so`, **14 exported proved gates**, **5/5 negative mutants rejected**) paired with a multi-threaded AVX2+FMA+F16C+Q8_0 native C engine (`librattle_700m_avx2.so`) and drop-in Python wrapper (`rattle_700m_model.py`) serving **AGILLM-3 700M v21 + Mix25 Simplex Refiner + Multi-Turn AlphaEdit v4.1 (`mt_weight_edit_v4_1.pt`)** from **ONE single model in RAM** on CPU.

## Headlines (`vast:58892275`, Broadwell Xeon E5-2673 v4, CPU-only, `nice -n 15`, `OMP_WAIT_POLICY=PASSIVE`)

- **v3 Multi-Turn AlphaEdit v4.1 + O(1) Incremental KV Prefix Reuse (`v3_mt_bench_receipt.json`, Scott's exact 16-turn live chat log `ptok = 6 -> 328`, 512-tok safe — eliminating `plan.so`'s 288-tok crash)**:
  - **Steady `k=1` 16-turn chat (`t=8`, `93.9%` KV reused = `2,441 / 2,599` prompt tokens skipped)**:
    - PyTorch `v4.1` cold (`mt_weight_edit_v4.py`): `11.49 s` (`17.85 tok/s`, Turn-16 `1,054.9 ms`).
    - **Rattle v3 `f16c` + KV-reuse (`16/16` EXACT text vs PyTorch & `16/16` exact `id_digest` vs cold)**: **`3.94 s` (`52.01 tok/s`, `2.91x` vs PyTorch cold, `4.25x` vs own cold, Turn-16 `281.7 ms`)**.
    - **Rattle v3 `q8` + KV-reuse (`16/16` exact self-parity vs cold)**: **`2.22 s` (`83.90 tok/s`, `5.18x` vs PyTorch cold, `3.28x` vs own cold)**.
  - **Mixed `k=1->2->4` 16-turn chat (Scott's exact click trace, `83.8%` KV reused)**:
    - `t=2`: PyTorch `v4.1` cold `36.01 s` (`5.44 tok/s`, T16 `3,267.5 ms`) -> **Rattle v3 `f16c` KV-reuse `15.22 s` (`12.88 tok/s`, `2.37x`, T16 `753.3 ms`, `16/16` exact)**; **`q8` KV-reuse `6.86 s` (`26.24 tok/s`, `5.25x`, T16 `393.1 ms`, `16/16` self-parity)**.
    - `t=8`: PyTorch `v4.1` cold `13.02 s` (`15.05 tok/s`, T16 `1,059.8 ms`) -> **Rattle v3 `f16c` KV-reuse `5.45 s` (`35.97 tok/s`, `2.39x` matched / `6.61x` vs `t=2`, T16 `279.5 ms`, `16/16` exact)**; **`q8` KV-reuse `3.55 s` (`50.71 tok/s`, `3.67x` matched / `10.1x` vs `t=2`, T16 `234.6 ms`)**.
  - **Disjoint 36-Item Multi-Turn Holdout (`mt_holdout.json`, `k=1`, `t=8`)**:
    - PyTorch `v4.1`: `27/36 (75.0%)`, `0` leaks, `0` loops, `23.42 s` (`33.56 tok/s`).
    - **Rattle v3 `f16c`**: **`27/36 (75.0%)` (exact parity!)**, `0` leaks, `0` loops, **`14.40 s` (`54.60 tok/s`, `1.63x`)**.
    - **Rattle v3 `q8`**: `26/36 (72.22%)`, `0` leaks, `0` loops, **`9.26 s` (`83.93 tok/s`, `2.53x`)**.
  - **Single-Model Reasoning Isolation (right after 16 turns of AlphaEdit Chat on the SAME loaded model)**:
    - `f16c` (`use_chat_overlay=False`): **`6/6` EXACT `345/345` token-ID match** vs v2 PyTorch serial at **`53.24 tok/s`** (`6.48 s`), **ZERO cross-contamination** (`q8`: `84.62 tok/s`, `4.08 s`).
  - **Hardened Auto-Router (`route_v3`)**: `20/20` chat + `8/8` reasoning PASS — fixes `"not 2"` and `"what was my 1st message?"` misrouting to Reasoning while keeping all math/algebra/order/reverse puzzles on Reasoning.
- **v2 Exact 6 Website Reasoning Prompts (`spec_bench_receipt.json`, `345` tokens from `speed/bench_ids.py`)**:
  - `t=2`: PyTorch serial `49.48 s` (`6.97 tok/s`) -> existing Rattle+PyTorch spec `39.30 s` (`8.78 tok/s`, `1.26x`) -> **Rattle `f16c_spec` `18.24 s` (`18.91 tok/s`, `2.71x`, `6/6` exact)**; **`q8_spec` `9.90 s` (`34.85 tok/s`, `5.00x`)**.
  - `t=8`: PyTorch serial `26.34 s` (`13.10 tok/s`) -> existing Rattle+PyTorch spec `14.43 s` (`23.90 tok/s`, `1.83x`) -> **Rattle `fp32_spec` `6.87 s` (`50.21 tok/s`, `3.83x` matched / `7.20x` vs `t=2`, `6/6` exact)**; **`q8_spec` `5.27 s` (`65.48 tok/s`, `5.00x` matched / `9.39x` vs `t=2`)**.

## What Is Proved (Zero Global Axioms)

`Rattle700mInferTheory.antt` + `rattle_700m_infer.rt` pass all 7 strict Rattle stages (`bodies`, `object -O3 --no-fallback`, `imports`, `shared-image`, `theorem`, `typing`, `verdict -O3 --no-fallback`) producing `rattle_700m_infer_proved.so` (`136,832 B`, `sha256: 2e434e1c1f8659c9...`, full receipt in `build_receipt.json`):

1. **Saturation-Free & Overflow-Free AVX2 Q8_0 (`vpabsb + vpsignb + vpmaddubsw + vpmaddwd`)**:
   - Proves `|w_0|, |w_1|, |x_0|, |x_1| <= 127 => |w_0*x_0 + w_1*x_1| <= 32,258 < 32,768` (`thm-q8-maddubs-no-i16-sat`, `thm-q8-pair-max-exact`), guaranteeing zero signed-`i16` saturation in `vpmaddubsw`.
   - Proves `vpmaddwd` `i32` accumulation never overflows across all AGILLM-3 widths `K <= 4096` (`4096 * 127^2 = 66,056,192 < 2^31`, `thm-q8-dot-no-i32-overflow`), plus exact 32-lane SIMD coverage (`K in {384, 1024, 4096}`).
2. **Exact ReLU Zero-Skipping & Column-Major `ff.2` Transpose Bijection**:
   - Proves algebraic zero annihilation (`acc + 0 * w == acc`, `thm-relu-zero-skip-exact`) and column-major `[4096, 1024]` index injectivity & bounds (`thm-colmajor-inj-k`, `thm-colmajor-inj-r`, `thm-colmajor-in-bounds`).
   - On live AGILLM-3 700M v21 weights, **97.31%–97.36%** of `ReLU(ff.0)` neurons are exact zero — skipping **97.3%+** of `ff.2` (and Layer-23 AlphaEdit `B @ A`) DRAM reads and FMAs with **0.0 numerical error**.
3. **Fused QKV (`3072 x 1024`) Partitioning & Lock-Free Thread Shards**:
   - Proves Q/K/V row disjointness (`thm-qkv-disjoint-qk`, `thm-qkv-disjoint-kv`, `thm-fused-qkv-saves-48`), lock-free worker row-shard disjointness (`thm-thread-shards-disjoint`), 4-row unrolled GEMV indexing injectivity, and pre-allocated KV-cache bounds (`24 + passes <= 28`, `kv_pos + n_new <= max_seq <= 512`).
4. **Verified-Prefix Speculative Decoding & O(1) KV Rollback (v2 Part E)**:
   - Proves speculative KV keep bounds (`thm-spec-keep-in-bounds`), rollback monotonicity (`thm-spec-rollback-monotone`), and single-read DRAM savings (`thm-spec-dram-savings`).
5. **Sparse Layer-23 AlphaEdit Overlay, Multi-Turn Prefix Reuse & Chat Mask (v3 Part F)**:
   - Proves positive suffix prefill and exact length reconstruction (`thm-prefix-reuse-delta-pos`), sparse overlay work bound (`thm-overlay-sparse-work`), and vocabulary-safe `<think>`/`</think>` masking (`thm-chat-mask-in-bounds`).
6. **14 Exported Verified Runtime Gates (`rattle_700m_infer_proved.so`)**:
   - Core & self-opt (7): `rattle_700m_verify_gemv_shape`, `rattle_700m_verify_q8_bounds`, `rattle_700m_thread_slice`, `rattle_700m_verify_kv_write`, `rattle_700m_verify_disjoint`, `rattle_700m_selfopt_select`, `rattle_700m_selfopt_admit_winner`.
   - Speculative & KV rollback (4, v2): `rattle_700m_spec_width`, `rattle_700m_spec_accept`, `rattle_700m_spec_keep`, `rattle_700m_verify_kv_rollback`.
   - Multi-turn AlphaEdit & prefix reuse (3, v3): `rattle_700m_verify_ff2_overlay`, `rattle_700m_verify_prefix_reuse`, `rattle_700m_verify_chat_mask`.
7. **Negative Mutant Rejections (5/5 Rejected by `rattle theorem`, `rc=1`)**:
   - `mutant1_allow_q8_i16_sat_128`: relaxing `|w| <= 127` to `128` rejected.
   - `mutant2_allow_kv_oob`: relaxing `kv_pos + n_new <= max_seq` rejected.
   - `mutant3_admit_unproved_winner`: relaxing `winner_gate_ok == 1` rejected.
   - `mutant4_allow_spec_overaccept`: accepting draft token `2` on `p2 != d2` rejected.
   - `mutant5_allow_prefix_reuse_zero_delta`: relaxing `lcp_len < new_prompt_len` to `<=` rejected.

## Engine Architecture (`rattle_700m_avx2.c` + `rattle_700m_model.py`)

- **Single-Parallel-Region 24-Layer Decode (`B=1`) & Speculative Verify (`B=2..4`)**: Runs all 24 Transformer blocks inside one OpenMP parallel region with 5 barriers/layer (`B=1`), AVX2 double-precision `LayerNorm`, AVX2 `movemask_ps` ReLU scanning, L1-cached `mha.U [64, 128]` projection, pre-allocated 512-token KV cache with **O(1) proved pointer rollback (`rattle_700m_rollback_kv`)**, fused `QKV [3072, 1024]`, and column-major sparse `ff.2` with identical FMA rounding order across `B=1` and `B>1`.
- **Runtime-Toggleable Layer-23 Sparse AlphaEdit Overlay (`rattle_700m_load_ff2_overlay` + `rattle_700m_set_chat_overlay`, v3)**: Reuses the already-computed 97.3%-sparse ReLU non-zeros (`~110` of `4096` columns) to compute `B @ (A @ ReLU(ff.0))` in `< 1 us` inside the same OpenMP region (zero extra barriers), plus native `-1e30f` suppression of `<think>`/`</think>` (`128798..128799`) when Chat is active — cleanly disabled for untouched Reasoning on the exact same in-RAM model.
- **Single-Read Multi-Token LM Head (`rattle_700m_ar_head_batch`, v2)**: Reads the `128,815 x 1024` LM head ONCE from DRAM across all `B in 1..8` verified tokens (register-only argmax fast path when `TextRows` is unused; full batched logits when `TextRows` / `WeightEditV4Overlay` is active).
- **O(1) Incremental Multi-Turn KV Prefix Reuse (v3)**: Tracks `_kv_tokens`, `_kv_passes`, and `_kv_overlay`; on each new turn, computes `lcp`, verifies `rattle_700m_verify_prefix_reuse`, rewinds KV in O(1), and prefills ONLY the new turn tokens (`~15–25` instead of `200–384`).

## Measured CPU Results

### 1. v3 Multi-Turn Scott 16-Turn Replay & Disjoint MT-36 Holdout (`v3_mt_bench_receipt.json`, `mt_weight_edit_v4_1.pt`)

| Suite & Threads | Arm | Total Time | Avg Tok/s | Turn-16 (`328` ptok) | KV Reused | Exact vs PyTorch | Exact vs Own Cold | Speedup vs PyTorch Cold |
|---|---|---:|---:|---:|---:|:---:|:---:|---:|
| 16-turn mixed (`k=1->2->4`), `t=2` | `pytorch_v4_1_cold` | `36.0147 s` | `5.44 tok/s` | `3,267.5 ms` | `0.0%` | `16/16` (ref) | — | `1.00x` |
| 16-turn mixed (`k=1->2->4`), `t=2` | `rattle_f16c_v4_1_cold` | `51.5340 s` | `3.80 tok/s` | `6,106.8 ms` | `0.0%` | `16/16` | — | `0.70x` *(cold large-B prefill)* |
| 16-turn mixed (`k=1->2->4`), `t=2` | **`rattle_f16c_v4_1_kvreuse`** | **`15.2219 s`** | **`12.88 tok/s`** | **`753.3 ms`** | **`83.8%`** | **`16/16`** | **`16/16`** | **`2.37x`** (`3.39x` vs cold) |
| 16-turn mixed (`k=1->2->4`), `t=2` | **`rattle_q8_v4_1_kvreuse`** | **`6.8608 s`** | **`26.24 tok/s`** | **`393.1 ms`** | **`83.7%`** | `7/16` | **`16/16`** | **`5.25x`** (`3.21x` vs cold) |
| 16-turn mixed (`k=1->2->4`), `t=8` | `pytorch_v4_1_cold` | `13.0225 s` | `15.05 tok/s` | `1,059.8 ms` | `0.0%` | `16/16` (ref) | — | `1.00x` |
| 16-turn mixed (`k=1->2->4`), `t=8` | **`rattle_f16c_v4_1_kvreuse`** | **`5.4487 s`** | **`35.97 tok/s`** | **`279.5 ms`** | **`83.8%`** | **`16/16`** | **`16/16`** | **`2.39x`** (`6.61x` vs `t=2`) |
| 16-turn mixed (`k=1->2->4`), `t=8` | **`rattle_q8_v4_1_kvreuse`** | **`3.5497 s`** | **`50.71 tok/s`** | **`234.6 ms`** | **`83.7%`** | `7/16` | **`16/16`** | **`3.67x`** (`10.1x` vs `t=2`) |
| 16-turn steady `k=1`, `t=8` | `pytorch_v4_1_cold` | `11.4860 s` | `17.85 tok/s` | `1,054.9 ms` | `0.0%` | `16/16` (ref) | — | `1.00x` |
| 16-turn steady `k=1`, `t=8` | **`rattle_f16c_v4_1_kvreuse`** | **`3.9413 s`** | **`52.01 tok/s`** | **`281.7 ms`** | **`93.9%`** | **`16/16`** | **`16/16`** | **`2.91x`** (`4.25x` vs cold) |
| 16-turn steady `k=1`, `t=8` | **`rattle_q8_v4_1_kvreuse`** | **`2.2170 s`** | **`83.90 tok/s`** | `330.0 ms` | **`93.4%`** | `8/16` | **`16/16`** | **`5.18x`** (`3.28x` vs cold) |
| Disjoint **MT-36 Holdout**, `t=8` | `pytorch_v4_1` | `23.4234 s` | `33.56 tok/s` | — | — | `27/36 (75.0%)` | — | `1.00x` (`0` leaks / `0` loops) |
| Disjoint **MT-36 Holdout**, `t=8` | **`rattle_f16c_v4_1`** | **`14.3962 s`** | **`54.60 tok/s`** | — | — | **`27/36 (75.0%)`** | — | **`1.63x`** (`0` leaks / `0` loops) |
| Disjoint **MT-36 Holdout**, `t=8` | **`rattle_q8_v4_1`** | **`9.2581 s`** | **`83.93 tok/s`** | — | — | `26/36 (72.2%)` | — | **`2.53x`** (`0` leaks / `0` loops) |

### 2. v2 Exact 6-Prompt Website Reasoning Benchmark (`spec_bench_receipt.json`, `345` total tokens from `speed/bench_ids.py`)

| Threads | Arm | Total Time (`345` tok) | Throughput | Forward Calls | Accepted / Drafted | Exact vs PyTorch (`id_digest`) | Self-Parity vs Serial | Speedup vs PyTorch Serial | Speedup vs PyTorch+Rattle Spec |
|---:|---|---:|---:|---:|---:|:---:|:---:|---:|---:|
| 2 | `pytorch_serial` (`reasoner.py`) | `49.4770 s` | `6.97 tok/s` | `351` | `0 / 0` | `6/6` (ref) | — | `1.00x` | `0.79x` |
| 2 | `pytorch_rattle_spec` (`speed/fast.py`) | `39.2956 s` | `8.78 tok/s` | `169` | `182 / 223` | `6/6` | — | `1.26x` | `1.00x` |
| 2 | **`rattle_f16c_spec` (t=2 Exact Winner)** | **`18.2415 s`** | **`18.91 tok/s`** | `169` | `182 / 223` | **`6/6`** | **`6/6`** | **`2.71x`** | **`2.15x`** |
| 2 | **`rattle_q8_spec`** | **`9.9001 s`** | **`34.85 tok/s`** | `169` | `182 / 223` | `3/6` | **`6/6`** | **`5.00x`** | **`3.97x`** |
| 8 | `pytorch_serial` (`reasoner.py`) | `26.3445 s` | `13.10 tok/s` | `351` | `0 / 0` | `6/6` (ref) | — | `1.00x` | `0.55x` |
| 8 | `pytorch_rattle_spec` (`speed/fast.py`) | `14.4345 s` | `23.90 tok/s` | `169` | `182 / 223` | `6/6` | — | `1.83x` | `1.00x` |
| 8 | **`rattle_fp32_spec` (t=8 Exact Winner)** | **`6.8718 s`** | **`50.21 tok/s`** | `169` | `182 / 223` | **`6/6`** | **`6/6`** | **`3.83x`** (`7.20x` vs `t=2`) | **`2.10x`** |
| 8 | **`rattle_f16c_spec`** | `7.4136 s` | `46.54 tok/s` | `169` | `182 / 223` | **`6/6`** | **`6/6`** | `3.55x` (`6.67x` vs `t=2`) | `1.95x` |
| 8 | **`rattle_q8_spec`** | **`5.2690 s`** | **`65.48 tok/s`** | `169` | `182 / 223` | `3/6` | **`6/6`** | **`5.00x`** (`9.39x` vs `t=2`) | **`2.74x`** |

### 3. v2 Single-Turn Chat (`chat_rows_v2.pt` + `proposals.json`, `8` prompts, `81` tokens — `8/8` Exact for BOTH `f16c` & `q8`)
- `t=2`: PyTorch serial `12.39 s` (`"hi"` `1,071 ms`) -> **`rattle_f16c_chat_spec` `5.01 s` (`16.17 tok/s`, `"hi"` `411 ms`, `2.47x`)** -> **`rattle_q8_chat_spec` `2.77 s` (`29.24 tok/s`, `"hi"` `205 ms`, `4.47x`)**.
- `t=8`: PyTorch serial `6.00 s` (`"hi"` `486 ms`) -> **`rattle_f16c_chat_spec` `2.01 s` (`40.33 tok/s`, `"hi"` `172 ms`, `2.99x`)** -> **`rattle_q8_chat_spec` `1.46 s` (`55.46 tok/s`, `"hi"` `120 ms`, `4.10x` matched / `8.48x` vs `t=2`)**.

### 4. v1 Full 180-Item Held-Out Reasoning Accuracy (`bench_receipt.json`, `reason700m_v2.py` seed `99123`, exact `audit.json`, `passes=1`, `threads=8`)
- **`f16c` (Lossless Default)**: **`28 / 180 (15.56%)`** (exact baseline parity, `29.29 tok/s` serial, `97.31%` ReLU sparsity).
- **`q8` (Max Throughput / Low-RAM)**: `24 / 180 (13.33%)` (`-2.22 pp`, `53.70 tok/s` serial, `~0.46 GB` weights / `~0.7 GB` RSS).

## Quick Drop-In Usage (Single Model for Both Multi-Turn Chat & Reasoning)

```python
from rattle_700m_model import Rattle700mModel

# Load ONE model in RAM (~0.88 GB weights in lossless f16c; or ~0.46 GB in q8)
m = Rattle700mModel.from_merged("/dev/shm/v21-080530/agillm3-v21-reasoning-merged.pt", mode="f16c", threads=8)
m.load_weight_edit_v4("mt_weight_edit_v4_1.pt")  # runtime Layer-23 AlphaEdit + 496-row chat head + drafter

history = []
# Auto-routes with hardened route_v3 ("not 2" -> chat, math/puzzles -> untouched reasoning!)
r1 = m.answer_auto("hi", history=history, passes=1)
history.append({"user": "hi", "assistant": r1["text"]})
# Reuses KV prefix in O(1) via proved rattle_700m_verify_prefix_reuse!
r2 = m.answer_auto("lovelto meet you", history=history, passes=1)
# Reasoning automatically disables Layer-23 overlay for 100% untouched parity:
r3 = m.answer_auto("Multiply a secret number by 2 and subtract 12 to get 6. What is the secret number?", passes=1)
```

## Scope & Honest Limits
- **Cold large-prompt prefill (`B > 150`) vs KV reuse**: On cold 328-token prefills with `reuse_kv=False`, PyTorch's cache-blocked MKL `sgemm` beats our unblocked `B>1` C loop (`11.49 s` vs `16.73 s` for `f16c`); enabling O(1) incremental KV prefix reuse (`reuse_kv=True`) skips `83.8%–93.9%` of repeated multi-turn tokens and flips that to **`2.91x–4.25x` faster (`3.94 s`, `52.01 tok/s`, `16/16` exact)**.
- **Production default recommendation**: Use **`f16c` + `reuse_kv=True`** for 100% lossless parity (`28/180` reasoning, `27/36` MT-36, `16/16` 16-turn chat, `6/6` reasoning isolation); use **`q8` + `reuse_kv=True`** when peak speed (`83.9 tok/s` chat, `65.5–84.6 tok/s` reasoning) or ultra-low RAM (`~0.7 GB` RSS) outweighs `-2.22 pp` (`24/180`) reasoning and `-2.78 pp` (`26/36`) MT-36 quantization drift.
- **OpenMP tuning**: Always run with `OMP_WAIT_POLICY=PASSIVE` (or `GOMP_SPINCOUNT=0`) on shared multi-tenant hosts.
- **No live production mutations**: Live `/reason-700m/` (`:18938`), `vast:67907896`, site HTML, nginx, GPUs, and HF repos were untouched.
