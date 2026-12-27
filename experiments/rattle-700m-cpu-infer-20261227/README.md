# Rattle Zero-Axiom AVX2/F16C/Q8_0 + Speculative + Multi-Turn AlphaEdit CPU Engine & RL Pass for AGILLM-3 700M v21 (v4)

Strict 7-stage Pure-Rattle (`-O3 --no-fallback`, **0 `--unproved`**, **0 `--fallback`**, **0 global axioms**) verified runtime inference contract library (`rattle_700m_infer_proved.so`, **14 exported proved gates**, **5/5 negative mutants rejected**) AND formally proved RL contract library (`rattle_700m_rl_proved.so`, **4 exported proved RL gates**, **3/3 negative mutants rejected**), paired with a multi-threaded AVX2+FMA+F16C+Q8_0 native C engine (`librattle_700m_avx2.so`), drop-in Python wrapper (`rattle_700m_model.py`), and matched-compute AlphaEdit null-space on-policy RL trainer (`train_rattle_700m_rloo.py`) serving **AGILLM-3 700M v21 + Mix25 Simplex Refiner + Multi-Turn AlphaEdit** from **ONE single model in RAM** on CPU.

## Headlines (`vast:58892275`, Broadwell Xeon E5-2673 v4, CPU-only, `nice -n 15`, `OMP_WAIT_POLICY=PASSIVE`)

- **v4 Pure-Rattle Zero-Axiom RL Pass (`rl_pass_receipt.json`, `rl_build_receipt.json`, `train_rattle_700m_rloo.py`)**:
  - **Formally proved RL contracts (`rattle_700m_rl_proved.so`, `130,960 B`, `sha256: 17b7afcb...`)**: 0 global axioms, 7/7 strict Rattle stages, 3/3 negative mutants rejected (`mutant1_rl_reward_allow_bit2`, `mutant2_rloo_break_zero_sum`, `mutant3_rl_admit_mt36_regression`), exporting `rattle_700m_rl_score_bits`, `rattle_700m_rloo4_adv_i`, `rattle_700m_rloo4_adv` (proved zero-sum `a0+a1+a2+a3 == 0`), and `rattle_700m_rl_admit_checkpoint`.
  - **Exact Layer-23 C feature tap (`rattle_700m_get_layer23_tap`)**: zero-overhead read-only tap inside `librattle_700m_avx2.so` (`max_abs_diff = 1.907e-6` vs PyTorch) feeding exact AlphaEdit ridge null-space projection `P_null(K_anc)` (`K_anc = [758, 4096]` across 40 disjoint anchors: `anc_norm_retained = 0.043` vs `banter_norm_retained = 0.509`), frozen `496`-row LM head + frozen `ff2_B`, training only Layer-23 `ff2_A` (`262,144` params) with exact Schulman `k3` KL.
  - **Matched-compute `150 s/arm` blind evaluation (`0` overlap verified across `64` train + `6x5` online scripts + `40` anchors vs `77` blind eval prompts)**:
    - **Arm 0 (`mt_weight_edit_v4_1.pt` baseline)**: `agg_rew = 923/1000`, `S17(k1) = 838` (`echo=9, loop=1, uniq=7/16`), `S17(mix) = 862` (`echo=7, loop=1, uniq=9/16`), `S16(k1) = 938`, `B32 = 958`, **`MT-36 = 27/36 (75.0%, 0 leaks, 0 loops)`**, `Reas = 6/6`.
    - **Arm 1 (Matched-Compute Null-Space SFT Control, `454` steps, `150.1 s`)**: `agg_rew = 938/1000 (+15)`, `S17(k1) = 900 (+62, echo 9->6, loop 1->0, uniq 7->12)`, `S17(mix) = 909 (+47, loop 1->0, uniq 9->13)`, `0` leaks, `0` loops across all 100 turns, **but regresses `MT-36` `27/36 -> 25/36 (-2)`** and overwrites Scott-17 T02 `"obama"` -> **REJECTED by proved gate (`admitted = False`)**.
    - **Arm 2 (Pure-Rattle Null-Space On-Policy RPO-RLOO + Schulman `k3` KL, ZERO target labels, `115` grad steps / `248` rollouts, `155.3 s`)**: monotonically lifts disjoint hard training reward **`753.1 -> 828.1 (+75.0, 0 train loops, 0 leaks)`**, lifts blind `S17(k1)` **`838 -> 888 (+50, echoes cut 9->5, unique replies 7->12)`**, preserves T02 `"obama"` verbatim, fixes T07 (`"you are what"` -> `"I'm AGILLM-3, a small experimental language model."`) & T11 (`"you can make mistkes lol"` -> `"Sorry for repeating myself. Let's move on."`), **holds `MT-36 = 27/36 (75.0%, ZERO regression)`**, `anchor_KL = 0.0004`, `Reas = 6/6` exact, **`0` leaks** — **honestly REJECTED by proved gate (`admitted = False`)** because 2 blind stutter loops remained (`S17 T12`, `B32 #26`).
    - **Architectural takeaway**: All 7 controlled ablations trace a crisp **single-layer Layer-23 capacity frontier** (`Layers 0..22` frozen, `~110` active sparse features overlapping between short banter and short factual follow-ups); the zero-axiom proved gate prevents shipping any regression (`mt_weight_edit_v4_1.pt` remains default; `mt_weight_edit_v4_2_rloo.pt` is staged & reload-verified for inspection). Breaking past this ceiling requires multi-layer RL (`Layers 18..23`) on GPU.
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

### A. Inference Contracts (`Rattle700mInferTheory.antt` + `rattle_700m_infer.rt` -> `rattle_700m_infer_proved.so`)

All 7 strict Rattle stages (`bodies`, `object -O3 --no-fallback`, `imports`, `shared-image`, `theorem`, `typing`, `verdict -O3 --no-fallback`) pass with **0 global axioms**, producing `rattle_700m_infer_proved.so` (`136,832 B`, `sha256: 2e434e1c1f8659c9...`, full receipt in `build_receipt.json`):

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
7. **Inference Negative Mutant Rejections (5/5 Rejected by `rattle theorem`, `rc=1`)**:
   - `mutant1_allow_q8_i16_sat_128`, `mutant2_allow_kv_oob`, `mutant3_admit_unproved_winner`, `mutant4_allow_spec_overaccept`, `mutant5_allow_prefix_reuse_zero_delta`.

### B. RL Contracts (`Rattle700mRLTheory.antt` + `rattle_700m_rl.rt` -> `rattle_700m_rl_proved.so`, v4)

All 7 strict Rattle stages pass with **0 global axioms**, producing `rattle_700m_rl_proved.so` (`130,960 B`, `sha256: 17b7afcb3698450e74c16aa8845d1fa9302fed3ab04411e10eb787a1a1953f8a`, full receipt in `rl_build_receipt.json`):

1. **5-Bit Anti-Collapse / Anti-Echo Reward (`rattle_700m_rl_score_bits`)**: Proves strict bit validation (`in {0, 1}`) and exact bounded `[0..1000]` linear combination (`300*no_leak + 250*no_intra_loop + 250*no_cross_echo + 100*clean_eos_len + 100*diversity_ok`).
2. **Exact Zero-Sum Group-4 RLOO Advantage (`rattle_700m_rloo4_adv_i`, `rattle_700m_rloo4_adv`)**: Proves `a_i = 4*r_i - (r0+r1+r2+r3)` satisfies `a0 + a1 + a2 + a3 == 0` (`thm-rloo4-zero-sum`) for all `r_i in [0..1000]` and returns the proved zero-sum checksum `0`.
3. **Checkpoint Non-Regression Admission Gate (`rattle_700m_rl_admit_checkpoint`)**: Proves `result == 1` implies `0 <= kl_milli <= max_kl_milli`, `cand_mt36 >= base_mt36`, `cand_leaks == 0`, `cand_loops == 0`, and `cand_reward_milli > base_reward_milli`.
4. **RL Negative Mutant Rejections (3/3 Rejected by `rattle theorem`, `rc=1`)**:
   - `mutant1_rl_reward_allow_bit2`: accepting non-binary bit `2` rejected.
   - `mutant2_rloo_break_zero_sum`: breaking zero-sum advantage invariant rejected.
   - `mutant3_rl_admit_mt36_regression`: allowing `cand_mt36 = base_mt36 - 1` rejected.

## Engine Architecture (`rattle_700m_avx2.c` + `rattle_700m_model.py` + `train_rattle_700m_rloo.py`)

- **Single-Parallel-Region 24-Layer Decode (`B=1`) & Speculative Verify (`B=2..4`)**: Runs all 24 Transformer blocks inside one OpenMP parallel region with 5 barriers/layer (`B=1`), AVX2 double-precision `LayerNorm`, AVX2 `movemask_ps` ReLU scanning, L1-cached `mha.U [64, 128]` projection, pre-allocated 512-token KV cache with **O(1) proved pointer rollback (`rattle_700m_rollback_kv`)**, fused `QKV [3072, 1024]`, and column-major sparse `ff.2` with identical FMA rounding order across `B=1` and `B>1`.
- **Runtime-Toggleable Layer-23 Sparse AlphaEdit Overlay & Exact Feature Tap (`rattle_700m_load_ff2_overlay`, `rattle_700m_set_chat_overlay`, `rattle_700m_get_layer23_tap`, v3/v4)**: Reuses the already-computed 97.3%-sparse ReLU non-zeros (`~110` of `4096` columns) to compute `B @ (A @ ReLU(ff.0))` in `< 1 us` inside the same OpenMP region (zero extra barriers), plus native `-1e30f` suppression of `<think>`/`</think>` (`128798..128799`) when Chat is active — cleanly disabled for untouched Reasoning on the exact same in-RAM model. During RL training, `rattle_700m_get_layer23_tap` exposes pre-overlay Layer-23 `x_base` and `ReLU(ff.0)` (`max_abs_diff = 1.907e-6`) for fast single-DRAM-read batched `ar.proj` backward passes.
- **Single-Read Multi-Token LM Head (`rattle_700m_ar_head_batch`, v2)**: Reads the `128,815 x 1024` LM head ONCE from DRAM across all `B in 1..8` verified tokens (register-only argmax fast path when `TextRows` is unused; full batched logits when `TextRows` / `WeightEditV4Overlay` is active).
- **O(1) Incremental Multi-Turn KV Prefix Reuse (v3)**: Tracks `_kv_tokens`, `_kv_passes`, and `_kv_overlay`; on each new turn, computes `lcp`, verifies `rattle_700m_verify_prefix_reuse`, rewinds KV in O(1), and prefills ONLY the new turn tokens (`~15–25` instead of `200–384`).

## Measured CPU Results

### 0. v4 Pure-Rattle RL Pass vs. Matched-Compute SFT Control & Causal Ablations (`rl_pass_receipt.json`, `RL_BUDGET_S=150`, `t=8`)

#### Main Matched-Compute Comparison (`0` overlap verified across `64` train + `6x5` online scripts + `40` anchors vs `77` blind eval prompts)

| Arm (`262,144` trainable `ff2_A` in `P_null(K_anc)`, frozen LM + `ff2_B`) | Steps / Rollouts | Agg64 Rew | Scott-17 (`k=1`) | Scott-17 (`1->2->4`) | Scott-16 (`k=1`) | Banter-32 | Disjoint MT-36 | Reas 6/6 | Anchor KL | Leaks / Loops (64t) | Proved Gate (`admit`) |
|---|---:|---:|---|---:|---:|---:|---:|:---:|---:|:---:|:---:|
| **Arm 0: `v4.1` Baseline (`mt_weight_edit_v4_1.pt`)** | `0` | `923` | `838` (`e=9, l=1, u=7`) | `862` (`e=7, l=1, u=9`) | `938` (`e=4, l=0`) | `958` (`e=5, l=0, u=24`) | **`27/36 (75.0%)`** | `6/6` | `0.0000` | `0 / 1` | *(baseline)* |
| **Arm 1: Null-Space SFT Control (`150.1 s`, labeled)** | `454` grad | **`938`** | **`900`** (`e=6, l=0, u=12`) | **`909`** (`e=5, l=0, u=13`) | `938` (`e=4, l=0`) | `956` (`e=5, l=0, u=24`) | `25/36 (69.4%)` | `6/6` | `0.0007` | **`0 / 0`** | **`False`** *(MT-36 `-2`)* |
| **Arm 2: Pure-Rattle On-Policy RPO-RLOO + `k3` KL (`155.3 s`, 0 labels)** | `115` grad / `248` ro | `924` | **`888`** (`e=5, l=1, u=12`) | `856` (`e=7, l=1, u=10`) | `922` (`e=5, l=0`) | `942` (`e=5, l=1, u=24`) | **`27/36 (75.0%)`** | `6/6` | **`0.0004`** | `0 / 2` | **`False`** *(2 blind loops)* |

- **Monotonic on-policy training curve (`Arm 2`, strictly on the 16 disjoint hard training prompts)**: `753.1 (loops=1)` -> `790.6 (lp=0)` -> `796.9 (lp=0)` -> `812.5 (lp=0)` -> **`828.1 (+75.0, 0 train loops, 0 leaks)`**, `mean_rollout_k3_kl = 0.00719`, `max_rollout_k3_kl = 0.02901`.
- **Selected Scott-17 (`k=1`) Turn Comparison**:
  - `T02 "obama"`: `v4.1` & `RPO-RLOO` both preserve `"Barack Obama was the 44th US president. He served from 2009 to 2017."`; `SFT` overwrites it to `"I don't have personal experiences. I can talk about yours."`
  - `T07 "you are what"`: `v4.1` echoed `"Nice to meet you too!"` -> `RPO-RLOO` fixes to **`"I'm AGILLM-3, a small experimental language model."`**
  - `T11 "you can make mistkes lol"`: `v4.1` echoed `"Nice to meet you too!"` -> `RPO-RLOO` fixes to **`"Sorry for repeating myself. Let's move on."`**
  - `T12 "what blanket silly"`: `v4.1` & `RPO-RLOO` still stutter `"Ha! What made Ha! What made you laugh?"` (`SFT` fixes to `"A blanket is a covering that helps keep you warm."`); `B32 #26` (`"nice try"`) has a 2-word repeat (`"store or carry or carry"`).
  - `T17 "1+1="`: Routes cleanly to `reason` with chat overlay disabled; outputs `41` across all 3 arms because reasoning weights are deliberately untouched (reasoning RL is a separate track).

#### Controlled Causal Ablation Summary (All 7 Runs on `vast:58892275`, `0`-Overlap Blind Eval)

| Ablation Variant | Trainable Params | Agg64 Rew | Scott-17 (`k=1`) | Scott-17 (`mix`) | MT-36 | Leaks / Loops | Key Causal Finding |
|---|---:|---:|---:|---:|---:|:---:|---|
| Unconstrained Full-Param SFT (`120 s`) | `842,752` (`A,B,LM`) | `960` | `900` (`l=0`) | — | **`16/36`** (`-11`) | `0 / 0` | Catastrophic forgetting destroys MT-36 follow-ups |
| Unclipped Full-Param 2-Sided RLOO (`120 s`) | `842,752` (`A,B,LM`) | `884` | `800` | — | `24/36` (`-3`) | `0 / 5` | Negative REINFORCE pushes LM logits into stutters |
| Swap Test: SFT `ff2` only vs SFT `LM` only | `ff2` vs `LM` | — | `938` (`l=0`) | — | `22/36` vs `23/36` | `0` vs **`1` leak** | Freezing `496`-row LM head eliminates `<think>` leaks |
| Null-Space SFT (`36` anchors -> `40` anchors) | `262,144` (`ff2_A`) | `940` -> `938` | `909` -> `900` | `909` -> `909` | `23/36` -> **`25/36`** | `0 / 0` | `P_null` recovers `+9/11` of MT-36 forgetting, still `-2` |
| Null-Space Clipped 2-Sided RLOO (`120 s`, `97` st) | `262,144` (`ff2_A`) | `928` | **`906`** (`l=0`) | **`922`** (`l=0`) | **`27/36`** | `0 / 1` | Zero MT-36 loss; 1 `k3_kl=0.206` spike caused 1 S16 loop |
| Null-Space RPO-RLOO (`lr=8.5e-4`, no rollback) | `262,144` (`ff2_A`) | `924` | `891` (`l=0`) | **`922`** (`e=4, l=0, u=13`) | `26/36` (`-1`) | **`0 / 0`** | Beats SFT on `S17(mix)`; `k3_kl=0.352` spike cost 1 MT-36 |
| **Null-Space Trust-Region RPO-RLOO (final, `40` anc)** | `262,144` (`ff2_A`) | `924` | **`888`** (`e=5, u=12`) | `856` | **`27/36`** | `0 / 2` | `k3_kl <= 0.029`; preserves `MT-36=27/36` & T02 `"obama"` |

### 1. v3 Multi-Turn AlphaEdit v4.1 + O(1) Incremental KV Prefix Reuse (`v3_mt_bench_receipt.json`, `mt_weight_edit_v4_1.pt`)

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
- **Proved RL admission gate & single-layer Layer-23 capacity frontier (v4)**: Neither single-layer AlphaEdit Null-Space SFT (`MT-36 = 25/36`, `-2`) nor Trust-Region On-Policy RPO-RLOO (`MT-36 = 27/36`, `+50` on Scott-17 `k=1`, `2` remaining blind loops) satisfied all 4 simultaneous requirements of the formally proved gate `rattle_700m_rl_admit_checkpoint` (`admitted = False`). Accordingly, `mt_weight_edit_v4_1.pt` remains the safe default overlay while `mt_weight_edit_v4_2_rloo.pt` (`sha256: c0ce6e77...`) and `mt_weight_edit_v4_2_sft_ctrl.pt` (`sha256: 82bcb855...`) are staged as inspected experimental candidates (`1.87 MB` drop-in schema, reload-verified). Overcoming the frozen-Layers-`0..22` representation overlap requires multi-layer RL (`Layers 18..23`) on GPU; arithmetic reasoning RL (`1+1=41`) is a separate track and reasoning weights were left untouched.
- **Cold large-prompt prefill (`B > 150`) vs KV reuse**: On cold 328-token prefills with `reuse_kv=False`, PyTorch's cache-blocked MKL `sgemm` beats our unblocked `B>1` C loop (`11.49 s` vs `16.73 s` for `f16c`); enabling O(1) incremental KV prefix reuse (`reuse_kv=True`) skips `83.8%–93.9%` of repeated multi-turn tokens and flips that to **`2.91x–4.25x` faster (`3.94 s`, `52.01 tok/s`, `16/16` exact)**.
- **Production default recommendation**: Use **`f16c` + `reuse_kv=True`** for 100% lossless parity (`28/180` reasoning, `27/36` MT-36, `16/16` 16-turn chat, `6/6` reasoning isolation); use **`q8` + `reuse_kv=True`** when peak speed (`83.9 tok/s` chat, `65.5–84.6 tok/s` reasoning) or ultra-low RAM (`~0.7 GB` RSS) outweighs `-2.22 pp` (`24/180`) reasoning and `-2.78 pp` (`26/36`) MT-36 quantization drift.
- **OpenMP tuning**: Always run with `OMP_WAIT_POLICY=PASSIVE` (or `GOMP_SPINCOUNT=0`) on shared multi-tenant hosts.
- **No live production mutations**: Live `/reason-700m/` (`:18938`), `vast:67907896`, site HTML, nginx, GPUs, and HF repos were untouched.
