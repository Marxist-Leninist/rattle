# Streamed-Decode Optimizer (Pure Rattle, Formally Proved)

Pure-Rattle (`#![dialect(Rattle)]`, `#[total]`) streamed-decode optimizer for the live `906B` `bin8` top-1 MoE serving regime on RTX 2080 Ti (`560 layers`, `d = 8192`, `2–3 experts/layer`, `113,892,092,928` streamed bytes, `8,412,528,640`-byte GPU cache, `206,466,048` resident bytes, `19.04%` MRU hit rate, `14.0 s/token` baseline).

## Components (`src/verify.rt`)

1. **Single-Pass Speculative Draft-and-Verify Amortizer**
   - Exact accept/reject token conservation (`accepted + rejected == draft_k`).
   - Strict progress guarantee (`emitted >= 1` per weight-stream pass, `emitted <= draft_k + 1` including bonus/correction token).
   - Non-regression (`>= 1×` speedup when `draft_overhead_ns <= accepted * pass_ns`), monotone speedup as accepted tokens grow, and resident drafter budget safety (`drafter_bytes <= resident_bytes`).

2. **Double-Buffered Layer-Pipelined DMA/Compute Scheduler**
   - Ping-pong buffer alternation (`1 - active_buf`, `(layer_idx + 1) % 2` vs `layer_idx % 2`) with proved race-freedom (`¬ (dma_buf ≡ active_buf)`).
   - Strict cache budget safety (`2 * max_layer_bytes + resident_bytes <= cache_budget_bytes`; leaves `7,799,305,116` bytes headroom for MRU/KV cache).
   - Overlap latency bound (`max(compute_ns, dma_ns) <= compute_ns + dma_ns`) and full-pipeline bound (`dma_ns + (N - 1) * max(compute_ns, dma_ns) + compute_ns <= N * (compute_ns + dma_ns)`).

3. **Router-Guided Single-Expert Prefetch Bound (top-1 MoE)**
   - Exact top-1 selection (`fetched_experts == 1 <= total_experts`) and bounds check (`selected_expert < total_experts`).
   - Byte conservation (`single_expert_bytes + saved_bytes == single_expert_bytes * total_experts`), saving `1/2` of expert bytes for 2-expert layers and `2/3` for 3-expert layers.

## Verification

- `python3 prove.py`: runs native `rattle theorem` (`RC=0`) + `rattle typing` (`RC=0`) and rejects all 5 negative mutants (`RC=1`).
- `./build.sh && ./out/streamed-decode-opt`: compiles and runs the pure-Rattle CPU verification binary (`RC=0`).

## Modeled `s/token` on Live `14.0 s/tok` RTX 2080 Ti Baseline

Assumptions: serial layer baseline `25.0 ms/layer` = `20.0 ms` DMA (80%) + `5.0 ms` compute (20%); resident speculative drafter `16 MiB` (`<= 206 MB` resident) with `50 ms` draft overhead per pass.

| Configuration | Pass Time | Effective `s/tok` | Speedup vs `14.0 s/tok` |
|---|---:|---:|---:|
| Baseline serial single-token | `14.000 s` | `14.000 s/tok` | `1.00×` |
| Double-buffered DMA/compute overlap | `11.205 s` | `11.205 s/tok` | `1.25×` |
| Router-guided top-1 (2-expert layer, overlapped upper bound) | `5.605 s` | `5.605 s/tok` | `2.50×` |
| Router-guided top-1 (3-expert layer, overlapped upper bound) | `3.738 s` | `3.738 s/tok` | `3.75×` |
| Speculative single-pass (`k=4`, `E[acc]=1`) | `14.050 s` | `7.025 s/tok` | `1.99×` |
| Speculative single-pass (`k=4`, `E[acc]=2`) | `14.050 s` | `4.683 s/tok` | `2.99×` |
| Speculative single-pass (`k=4`, `E[acc]=3`) | `14.050 s` | `3.513 s/tok` | `3.99×` |
| Speculative single-pass (`k=4`, `E[acc]=4`) | `14.050 s` | `2.810 s/tok` | `4.98×` |
| Speculative single-pass (`k=8`, `E[acc]=6`) | `14.050 s` | `2.007 s/tok` | `6.98×` |
| Combined pipelined + speculative (`k=4`, `E[acc]=1`) | `11.255 s` | `5.628 s/tok` | `2.49×` |
| Combined pipelined + speculative (`k=4`, `E[acc]=2`) | `11.255 s` | `3.752 s/tok` | `3.73×` |
| Combined pipelined + speculative (`k=4`, `E[acc]=3`) | `11.255 s` | `2.814 s/tok` | `4.98×` |
| Combined pipelined + speculative (`k=4`, `E[acc]=4`) | `11.255 s` | `2.251 s/tok` | `6.22×` |
| Combined pipelined + speculative (`k=8`, `E[acc]=6`) | `11.255 s` | `1.608 s/tok` | `8.71×` |
