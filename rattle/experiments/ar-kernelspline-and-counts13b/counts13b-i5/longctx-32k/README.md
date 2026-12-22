# AGI Counts 13B — Rattle-Proved 32K Long-Context Engine

Formally proved Rattle core (`counts13b_longctx_core.rt`, 17 `#[total]` theorems) and Ivy-Bridge-safe native C+Rattle engine (`counts13b_longctx_engine.c`) extending the 13B CNTFLAT1 language model's effective context window from 8 tokens (native n-gram order) / 16 tokens (v1 wrapper) up to **32,768 tokens** (configurable 16..32,768) with up to **2,048 generated tokens**.

## Scope & Honest Architecture Note

The underlying 78.3 GB `CNTFLAT1` checkpoint remains an exact 8-gram count table (`max_order = 8`); no weights are retrained or mutated. This module composes cleanly on top of any `CNTFLAT1` backbone by maintaining a request-local, bounded 32,768-token context index using O(1) incremental 2-gram and 4-gram anchor hash chains (`65,536` buckets, strictly decreasing acyclic chain traversal capped at `64` probes, match lengths `2..256` tokens), a hyperbolic recency-weighted suffix kernel, an agreement-scaled adaptive mixture weight (`lambda_bp` in `[0, 9850]`), and exact convex PPB probability blending with the native 13B distribution. When no suffix match (`L >= 2`) exists, `lambda_bp == 0` and the engine falls back bit-identically to the 13B CNTFLAT1 distribution.

## Formal Verification (`counts13b_longctx_core.rt`)

All **17 `#[total]` theorems** and MIR typing checks pass (`theorem` + `typing` exit 0), and **5/5** body-only negative mutants are rejected (`rc=1`):

1. `validate_longctx_config` — bounds `16 <= max_ctx <= 32768`, `2 <= max_match <= 256`, `1 <= max_probes <= 64`, `hash_buckets == 65536`
2. `ctx_window_slice_start` — underflow-free tail-window truncation offset
3. `hash2_bucket_safe` — 2-gram anchor bucket strictly `< 65536`
4. `hash4_bucket_safe` — 4-gram phrase anchor bucket strictly `< 65536` without `u64` overflow
5. `probe_step_valid` — bounded `< max_probes` and strictly decreasing `prev_pos < cur_pos < ctx_len` (guaranteed acyclic termination)
6. `match_bounds_safe` — non-overlapping continuation `cand_pos + 1 < cur_len` and backward match window bounds
7. `suffix_depth_base_weight` — exact depth scaling in `[100, 50400000]` for `L in 2..256`
8. `suffix_recency_q10` — hyperbolic recency multiplier in `[279, 1024]` (`dist=0 -> 1024`, `dist=32768 -> 279`)
9. `suffix_kernel_weight` — combined match+recency weight strictly in `[100, 201600000]` (zero `u64` overflow across 128 probes)
10. `recency_cache_weight` — bounded document cache weight in `[64, 1024]`
11. `depth_base_lambda_bp` — piecewise-linear mixture ceiling (`L<2 -> 0`, `<= 9850` bp)
12. `agreement_scale_q14` — power-of-two Q14 consensus scaling in `[4096, 16384]` (zero BMI2 magic divisors)
13. `adaptive_ctx_lambda_bp` — exact `0` fallback when unmatched and `<= 9850` bp always (`>= 1.5%` 13B prior floor)
14. `norm_prob_ppb` — normalized PPB probability in `[0, 1000000000]`
15. `convex_blend_ppb` — convex mixture bounded in `[pmin, pmax]` with exact `lam=0` / `lam=10000` identities
16. `cand_strictly_better_lc` — deterministic strict total order over vocabulary `< 201000`
17. `context_budget_clamp` — guarantees `prompt_len + new_tokens <= max_total <= 32768`

### Negative Mutants (5/5 Rejected)
- `m1_bad_config`: `max_ctx <= 65536` -> rejected (`rc=1`)
- `m2_bad_hash`: `h % 65537` -> rejected (`rc=1`)
- `m3_bad_recency`: `255 + 786432 / (1024 + dist)` -> rejected (`rc=1`)
- `m4_bad_lambda`: `else { 9950 }` -> rejected (`rc=1`)
- `m5_bad_blend`: `(num + 10000) / den` -> rejected (`rc=1`)

### Ivy-Bridge ISA & Differential Verification
- Disassembly audit (`objdump -d`): **0** non-Ivy-Bridge instructions (AVX2/FMA/BMI1/BMI2/AVX-512) across all 13 exported `rattle_lc_*` symbols and the entire `libcounts13b_longctx_engine.so` (compiled `-march=ivybridge -mno-avx2 -mno-fma -mno-bmi -mno-bmi2`).
- Live hardware verification on Intel Core i5-3330 (Ivy Bridge): all 13 exported C-ABI symbols executed with zero `SIGILL`.
- Differential test: **100,000 / 100,000** exact matches against Python big-integer reference.

## Live 78.3 GB CNTFLAT1 13B Benchmark (Intel Core i5-3330)

Evaluated head-to-head on genuine held-out long documents (`o200k_base`) and long-range needle probes against (1) Baseline 8-gram CNTFLAT1 13B and (2) 4K exact-copy `prompt_memory.py` (`MIN_MATCH=9`, unanimous-only):

| Evaluation | Context | Baseline 13B (8 tok) | Exact-Copy 4K (L>=9) | **Rattle 32K Hybrid** |
|---|---:|---:|---:|---:|
| Prose (`git RelNotes 2.20 + dpkg triggers`, 100 held-out tok) | 15,835 tok | 14.0% top-1 / 14.68 bpt | 14.0% top-1 / 14.68 bpt (0 hits) | **18.0% top-1 / 28.0% top-5 / 13.60 bpt** (44 hits, 11 >4K, max dist 15,777) |
| Code (`python-chess/__init__.py`, 100 held-out tok) | 25,900 tok | 6.0% top-1 / 16.66 bpt | 34.0% top-1 / 11.69 bpt (35 hits) | **56.0% top-1 / 64.0% top-5 / 6.95 bpt** (82 hits, max L=28, max dist 12,942) |
| Needle-in-a-Haystack (200 to 23,506 tok + recency update) | up to 23,823 tok | 1/7 (14%) | 2/7 (29%) | **7/7 (100%)** |
| Index / Per-Token CPU Overhead (i5-3330) | 15.8K-25.9K tok | — | 2.7 ms / 0.017 ms/tok | **3.1-6.2 ms / 0.037-0.042 ms/tok** |

## Building & Reproducing

```bash
cp env.sh.example env.sh
./prove.sh
./build.sh
python3 verify_longctx.py
```
