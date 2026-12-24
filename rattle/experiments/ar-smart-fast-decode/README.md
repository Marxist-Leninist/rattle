# Smart & Fast AR Decode Optimizer (Pure Rattle, Formally Proved)

Pure-Rattle (`#![dialect(Rattle)]`, `#[total]`) upgrade fixing the three failure modes observed on the live `vast:63403177` (RTX 2080 Ti) `"Physicalism"` benchmark (temp `0.0`):

| Live Mode | `s/tok` | `GB/tok` | Prompt Drop | Observed Output Issue |
|---|---:|---:|---:|---|
| `ar` baseline | `13.865 s` | `53.52` | `0` | Greedy loop `"Physicalism the the the the"` |
| `sat_fixed k=2` | `8.800 s` | `30.98` | `0` | `1.58×` faster; still slightly repetitive |
| `sat_fixed k=3` | `5.774 s` | `20.30` | `2 / 3` | `2.40×` faster; dropped 2 of 3 prompt tokens via `(len-1) % 3` |
| `sat_variable` (`w=0.5, tau=0.5`) | `18.914 s` | `66.66` | `0` | Collapsed `[3,3,3,3,2,1]` → `[1,1,1,1,1,1]`, slower than AR |

## Verified Components (`src/verify.rt`)

1. **Anti-Repetition & Smarter AR Token Selection**
   - `rep_penalty_apply`: fixed-point bps frequency/repetition penalty (`max_penalty_bps <= 9000`), proved non-increasing, zero-count identity, positive-score preserving, bounded floor, no overflow.
   - `rep_penalty_monotone`: higher repetition count never yields a higher score.
   - `ngram_repeat_blocked` / `ngram_remaining_candidates`: masks repeated n-gram / greedy loop tokens (e.g. `"the the the"`) **only** when `valid_candidates >= 2`, preserving at least one unmasked fallback token.
   - `entropy_accept_guard`: accepts tokens inside `[min_entropy_mbits, max_entropy_mbits]` with `repeat_streak < max_repeat`.

2. **Prompt-Alignment-Safe Multi-Token Stride Guard**
   - `align_full_blocks`, `align_tail_tokens`, `align_total_processed`, `align_dropped_tokens`, `align_stride_passes`: exact full-block + tail flush guarantees `dropped == 0` for any `prompt_len >= 1` and `k >= 1`.
   - `align_legacy_sparse_dropped`: models the live `(len - 1) % 3` bug (`len=3, k=3` drops `2` tokens vs `0` under the fixed guard).

3. **Break-Even Adaptive Stride / `sat_variable` Guard**
   - `breakeven_spec_allowed` / `breakeven_commit_stride`: gates multi-token speculation on calibrated confidence (`conf_bps >= min_conf_bps`), latency break-even (`draft_overhead_ns <= (k - 1) * ar_pass_ns`), and upload-byte break-even (`draft_bytes <= (k - 1) * ar_bytes`).
   - `breakeven_step_latency_ns` / `breakeven_step_bytes`: proved `<= ar_pass_ns` and `<= ar_bytes` so low-confidence fallback pays plain AR (`13.865 s/tok`, `53.52 GB/tok`) instead of `18.914 s/tok` / `66.66 GB/tok`.

## Verification

- `python3 prove.py`: native `rattle theorem` (`RC=0`), `rattle typing` (`RC=0`), **6/6 negative mutants rejected (`RC=1`)**.
- `./build.sh && ./out/ar-smart-fast-decode`: pure-Rattle CPU binary verified (`RC=0`).

4. **Paragraph-Level / Long-Block Repetition Detector & Penalty**
   - `block_jaccard_permille`: bounded integer Jaccard/shingle overlap score in `[0, 1000]`.
   - `block_is_recall_exempt`: exempts legitimate long-range recall — short factual recall (`block_len < min_block_len`), distant single citations (`gap_blocks > max_loop_gap`), or low-overlap paragraphs (`overlap_permille < min_overlap_permille`).
   - `block_loop_detected`: flags degenerate paragraph loops **only** when non-exempt AND `repeat_count >= min_repeat_count`.
   - `block_candidate_blocked` / `block_remaining_candidates`: masks repeated block continuations only when `valid_candidates >= 2` (always preserves `>= 1` fallback).
   - `block_escalating_penalty_apply` / `block_penalty_escalates_monotone`: leaves recall-exempt scores untouched; monotonically escalates penalty per repeated block with a safe floor (`max_penalty_bps <= 9000`).
