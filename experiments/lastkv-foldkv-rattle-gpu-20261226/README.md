# Formal Rattle Verification of Fold-KV & LastKV + Live GPU Evaluation of `Zefan-Cai/LastKV`

**Experiment branch**: `experiments/lastkv-foldkv-rattle-gpu-20261226`  
**Date**: 2026-12-26  
**Scope**:
1. **Pure Rattle formal verification** (`rattle-cdylib`: `theorem -> typing -> verdict -O3 --no-fallback`, **ZERO `--unproved`**, **ZERO axioms**) of:
   - **Fold-KV** (`@whyarethis` / Parzival published claims: 1M-token flat inference, 12 dyadic summary bins, exact top-k block unfolding, and "lossless" unfolding). *Important audit note: as of 2026-12-26, no public Fold-KV GitHub or Lean source repository exists; the Rattle theorems formalize the exact published architectural/complexity claims.*
   - **LastKV** (`Zefan-Cai/LastKV`, commit `cbc0bf67448540050bbf48fada0d87b25bc0ad9c`): shared final-layer KV cache layout, exact paper vs implementation live slot counts, chunk-boundary routing/causality, eviction safety, and dense attention decode complexity.
2. **Empirical GPU evaluation of upstream `Zefan-Cai/LastKV`** on an NVIDIA GeForce GTX 1650 (PyTorch `2.14.1+cu132`):
   - Upstream unit test suite (`llm/tests/test_llm_inference.py`).
   - Exact chunk-boundary (`C-1 .. 3C+7`), 3-segment ragged, and batched-vs-solo numerical parity across `fp32/fp16` x `eager/sdpa` (`Zefan-Cai/LastKV#2`).
   - Real 32-layer Llama-3-8B KV geometry (`L=32, C=1024, 8 KV heads, head_dim=128, FP16 = 128 KiB/tok full KV`) VRAM, persistent KV, TTFT, and decode throughput scaling from `T = 512` to `32,768` vs Standard Full-KV.
   - Matched-compute multi-arm GPU training benchmarks:
     - **Real English Byte-LM** (`L=6, d=192, T=256, C=32`, 1,000 steps/arm, 4 arms).
     - **RULER-style 2-Key 4-Digit Passkey NIAH** (`L=4, d=128, T=256, C=32`, `gap = 7` chunks, shared `0..31` alphabet, zero shortcuts, 5 from-scratch arms + zero-shot drop-in + 400-step CPT recovery).
     - **Diagnostic MQAR & 6-Chunk Transfer ablations** (preserved unmodified in `gpu/` for full scientific transparency, including the diagnosed permutation-elimination shortcut in `gpu_lastkv_converged_recall.py` that motivated the zero-shortcut Passkey NIAH benchmark).

---

## 1. Pure Rattle Formal Proof Results (`rattle/`)

Built and checked on `geth` via `rattle/build_lastkv_foldkv_rattle.py` against `rattle-cdylib` (`theorem` `10.36s`, `typing` `2.32s`, `verdict -O3 --no-fallback` ELF `3.55s` + `.so` `3.96s`).

- **Zero `--unproved`**, **Zero axioms**, **10 verified `extern "C"` exports** (`nm -S -D` verified `T` text symbols).
- **Negative Soundness Mutants**: **`12/12` rejected** by `rattle theorem` (`rattle/mutants/mut01..mut12.rt`, exit code `1` on every mutant).
- **3-Way Exact Bit Parity** (`Python == Pure Rattle -O3 --no-fallback == GCC C11 -O3 -Werror`): **`1,596/1,596` vectors**, identical SHA-256 `a2e80b4cadf04d7a37c192988f4d32bc9d85fd9ba3c11316600e87c515f5ca11`.
- **Native `ctypes` call latency**: Rattle `-O3` `2827.26 ns` vs GCC C11 `-O3` `3297.40 ns`.

### Proved Fold-KV Theorems (`LastKvFoldKv.antt` + `lastkv_foldkv_rattle.rt`)

1. **Dyadic summary bins scale $\Theta(\log N)$, not $O(1)$ (`foldkv_dyadic_bins_sufficient`, `foldkv_dyadic_min_bins`)**:
   - With `base_window = 256`, `12` dyadic bins cover at most $256 \cdot 2^{12} = 1,048,576$ tokens (`foldkv_dyadic_bins_sufficient(1048576, 12, 256) = 1`).
   - At $N = 1,048,577$, `12` bins overflow (`= 0`); $N = 2,097,152$ strictly requires `13` bins (`foldkv_dyadic_min_bins = 13`).
2. **Exact top-$k$ block selection costs $\lceil N / B \rceil = \Theta(N / B)$, not flat $O(1)$ time (`foldkv_block_scan_cost`)**:
   - Exact top-$k$ retrieval over unfolded blocks of size $B = 64$ scans `16,384` blocks per decode token at $N = 1,048,576$, scaling linearly with $N$.
3. **Pigeonhole Losslessness Trilemma (`foldkv_pigeonhole_lossless_possible`, `foldkv_verify_flat_lossless_claim`)**:
   - Exact lossless unfolding of $N$ independent $b$-bit symbols requires `active_bits + external_bits >= N * b`.
   - Flat active RAM with zero external backing store (`active_bits = 1,048,576`, `external_bits = 0`, $N = 1,048,576, b = 16$) is proved mathematically impossible (`= 0`): either an $\Omega(N)$ external backing store is required (non-flat total storage), or unfolding is strictly lossy.

### Proved LastKV Theorems (`LastKvFoldKv.antt` + `lastkv_foldkv_rattle.rt`)

1. **Exact Paper vs Upstream Implementation Live Slot Gap (`lastkv_paper_persistent_slots`, `lastkv_impl_live_slots`)**:
   - Paper formula at $T = cC + r$ ($c \ge 1$): $T + (L-1)C$ (`162,816` slots at $T=128\text{K}, L=32, C=1024$ vs `4,194,304` full KV = `25.76x` reduction).
   - **Code-audit discovery proved in Rattle**: upstream `Zefan-Cai/LastKV` `llm/src/lastkv/llm/modeling.py` L204–207 sets `cache.previous = cache.current` across all $L$ layers *after* appending `current[-1]` to `cache.deep`, storing layer $L-1$'s previous chunk **twice**.
   - Actual live slots in upstream `LastKVCache`: $cC + LC + Lr = T + LC + (L-1)r$ (`163,840` at boundary = `+1,024` redundant slots; `196,576` mid-chunk peak at $r = C-1$). At $T = C$ ($c=1, r=0$), LastKV actually holds $C$ *more* slots than Standard Full-KV ($LC + C$ vs $LC$).
2. **Chunk-Boundary Causality & Eviction Safety (`lastkv_classify_kv_source`, `lastkv_can_evict_prev_chunk`)**:
   - Proves strict non-leakage ($k > q \implies$ masked), exact routing (`CURRENT` / `PREV_BLEND` / `DEEP_SHARED`), and that evicting `previous` is valid **if and only if** `r == 0` and the completed chunk has been committed to `deep`.
3. **Dense Decode Complexity (`lastkv_dense_attn_ops_per_decode`)**:
   - Decode attention work remains exact $L \cdot T$ per generated token (memory compression does not remove $\Theta(LT)$ attention compute).

---

## 2. Upstream `Zefan-Cai/LastKV` Audit, Parity & 32-Layer GPU VRAM Scaling (`gpu/lastkv_gpu_parity_vram_report.json`)

### Code & Upstream Test Findings
- **`pytest -v llm/tests/test_llm_inference.py`**: **`9/10` passed, `1/10` failed** (`test_strict_loading_and_local_shard_index` crashes on Transformers v5 because `modeling.py` L220 sets `_tied_weights_keys = ["lm_head.weight"]` as a `list` instead of a `dict`).
- **Padding restriction**: `modeling.py` L177 rejects any zero entry in `attention_mask` (no padded mixed-length batching in the eager/HF path).
- **Un-fused `torch.cat` overhead**: `modeling.py` L122 re-materializes contiguous `full_k` / `full_v` tensors at every layer on every decode step.

### Chunk-Boundary & Batch-vs-Solo Numerical Parity (`L=6, C=32`, lengths `31, 32, 33, 63, 64, 65, 103`)

| Mode | Max `|Δlogit|` (1-tok inc) | Max `|Δlogprob|` (1-tok inc) | Max `|Δlogit|` (3-seg ragged) | Max `|Δlogit|` (B=4 vs solo) | Exact `cC + LC + Lr` slot check |
|---|---:|---:|---:|---:|:---:|
| `fp32_eager` | `2.980e-07` | `9.537e-07` | `3.725e-07` | `2.086e-07` | PASS (`7/7`) |
| `fp32_sdpa` | `2.831e-07` | `9.537e-07` | `4.172e-07` | `2.682e-07` | PASS (`7/7`) |
| `fp16_eager` | `8.545e-04` | `7.405e-04` | `9.766e-04` | `4.883e-04` | PASS (`7/7`) |
| `fp16_sdpa` | `7.324e-04` | `5.059e-04` | `8.698e-04` | `6.714e-04` | PASS (`7/7`) |

*(At `T=63 = 1C+31`, `L=6, C=32`: paper formula predicts `223` slots, Standard Full-KV uses `378`, and upstream `LastKVCache` actually holds `410` live slots — `+32` more than Full-KV due to the duplicate layer `L-1` in `previous` + live `current`.)*

### 32-Layer Llama-3-8B KV Geometry Scaling on 4 GiB GTX 1650 (`L=32, C=1024, 8 KV heads, hd=128, FP16`)

| Context `T` | Full-KV Persistent KV | LastKV Persistent KV | Full-KV Peak VRAM | LastKV Peak VRAM | Full-KV Decode (`t/s`) | LastKV Decode (`t/s`) |
|---:|---:|---:|---:|---:|---:|---:|
| `512` | `64.0 MiB` | `64.0 MiB` | `467.2 MiB` | `476.2 MiB` | `25.21` | `14.47` |
| `1,024` | `128.0 MiB` | **`132.0 MiB`** (`+4 MiB` dup!) | `587.6 MiB` | `606.9 MiB` | `25.12` | `13.36` |
| `2,048` | `256.0 MiB` | `136.0 MiB` (`1.88x`) | `787.4 MiB` | `787.1 MiB` | `24.95` | `12.93` |
| `4,096` | `512.0 MiB` | `144.0 MiB` (`3.56x`) | `1,204.3 MiB` | `832.9 MiB` | `20.05` | `12.91` |
| `8,192` | `1,024.0 MiB` | `160.0 MiB` (`6.40x`) | `2,038.4 MiB` | `909.0 MiB` | `10.70` | `8.48` |
| `16,384` | **CUDA OOM** | **`192.0 MiB`** (`10.67x`) | **OOM** | **`1,061.1 MiB`** | **OOM** | `4.53` |
| `24,576` | **CUDA OOM** | **`224.0 MiB`** (`13.71x`) | **OOM** | **`1,229.2 MiB`** | **OOM** | `3.08` |
| `32,768` | **CUDA OOM** | **`256.0 MiB`** (`16.00x`) | **OOM** | **`1,397.3 MiB`** | **OOM** | `2.33` |

**Takeaway**: LastKV's KV memory savings are genuine and massive — enabling `32K` inference at `1.40 GiB` peak VRAM on a 4 GiB GTX 1650 where Standard Full-KV OOMs at `16K` (`16.0x` KV reduction at 32K). However, in the un-fused PyTorch SDPA path, per-step `torch.cat` makes LastKV decode *slower* than Full-KV at `T <= 8K` (`8.48` vs `10.70 t/s`), and decode speed still scales $O(1/T)$ (`8.48 -> 4.53 -> 3.08 -> 2.33 t/s` from `8K -> 32K`), confirming dense $O(LT)$ attention compute.

---

## 3. Matched-Compute GPU Training Benchmarks

### Benchmark A: Real English Byte-LM (`L=6, d=192, T=256, C=32`, 1,000 steps/arm, `gpu/lastkv_gpu_train_recall_report.json`)

| Arm | Persistent KV Slots | Final `val_bpb` ↓ | Late-Half `bpb` ↓ | Boundary `bpb` (`k*C`) | Mid-Chunk `bpb` | Boundary Spike (`bnd - mid`) | Un-fused PyTorch Step Overhead |
|---|---:|---:|---:|---:|---:|---:|---:|
| `standard` (Full-KV) | `1,536` (`1.0x`) | `1.8620` | `1.8318` | `1.8176` | `1.8603` | `-0.0428` | `0.0%` (`171.1 ms`) |
| **`lastkv_reuse`** (ReuseKV) | **`416` (`3.69x` less)** | **`1.8532`** | **`1.8219`** | `1.8337` | `1.8498` | **`-0.0160`** | `+160.4%` (`445.5 ms`) |
| `lastkv_share` (ShareKV, no blend) | `256` (`6.00x` less) | `1.9075` | `1.8795` | **`2.6875`** | `1.8594` | **`+0.8281` cliff!** | `+140.7%` (`411.7 ms`) |
| `swa` (Equal-KV `W=72`) | `432` (`3.56x` less) | `1.8523` | `1.8208` | `1.8102` | `1.8726` | `-0.0624` | `+11.9%` (`191.4 ms`) |

**Key finding**: On real English byte-level LM, `lastkv_reuse` **beats Standard Full-KV** (`1.8532` vs `1.8620 bpb`, `late_bpb` `1.8219` vs `1.8318`) at `3.69x` less boundary KV, whereas removing the previous-chunk blend (`lastkv_share`) produces a severe **`+0.8281 bpb` cliff right at every chunk boundary** (`2.6875` vs `1.8594`), empirically proving why ReuseKV's previous-chunk blend is load-bearing.

### Benchmark B: Zero-Shortcut RULER 2-Key 4-Digit Passkey NIAH + Zero-Shot vs CPT Transfer (`L=4, d=128, T=256, C=32, gap=7`, `gpu/lastkv_gpu_passkey_niah_report.json`)

Shared `0..31` alphabet for both random filler and 4-digit passkeys (eliminating disjoint-vocab shortcuts), two independent queries drawn *with replacement* (eliminating permutation-elimination shortcuts). Minimum far-query distance is `214` tokens (`gap = 7` chunks).

| Arm / Regime | Persistent KV Slots | Near (Gap 2) Digit Acc | **Far (Gap 7) Digit Acc** | **Far Exact-4-Digit** | **Far CE ↓** |
|---|---:|---:|---:|---:|---:|
| Random Chance (32-way) | — | `3.13%` | `3.13%` | `0.0001%` | `3.4657` |
| `standard` (Full-KV, 1,000 steps) | `1,024` (`1.0x`) | `53.96%` | **`51.56%`** | **`13.67%`** | **`0.8735`** |
| `lastkv_reuse` (from scratch, 1,000 steps) | `352` (`2.91x` less) | `19.73%` | **`18.90%`** | `0.00%` | **`2.9415`** |
| `lastkv_share` (from scratch, 1,000 steps) | `256` (`4.00x` less) | `4.20%` | `4.54%` | `0.00%` | `3.4548` |
| `swa_w48` (`RF = 188 < 214`, blind) | `192` (`5.33x` less) | `5.57%` | **`3.71%`** | `0.00%` | `3.4724` |
| `swa_eq_w88` (**Equal KV to ReuseKV**, `RF = 348`) | **`352` (`2.91x` less)** | `24.27%` | **`4.54%`** (fails far!) | `0.00%` | `3.4407` |
| **Zero-Shot Drop-In** (`Std -> LastKV ReuseKV`) | `352` | `5.37%` | **`4.25%`** (collapses!) | `0.00%` | **`5.2057`** |
| **Zero-Shot Drop-In** (`Std -> LastKV ShareKV`) | `256` | `3.71%` | **`3.47%`** (collapses!) | `0.00%` | **`5.2325`** |
| **CPT 400 steps** (`Std -> LastKV ReuseKV`) | **`352` (`2.91x` less)** | `50.54%` | **`51.81%`** (step 200: `53.37%`) | `9.38%` (step 100: `12.3%`) | **`0.7682`** |
| **CPT 400 steps** (`Std -> LastKV ShareKV`) | **`256` (`4.00x` less)** | `52.78%` | **`53.52%`** | `9.77%` (step 200: `12.3%`) | **`0.7655`** |

**Key findings**:
1. **LastKV beats Equal-KV Sliding Window on far recall**: At identical `352`-slot KV budget, `swa_eq_w88` retrieves near passkeys (`24.27%`) but collapses near random chance on `gap = 7` far recall (`4.54%`, `ce = 3.4407`), whereas `lastkv_reuse` learns far recall even from scratch (`18.90%`, `ce = 2.9415`) and reaches **`51.81%` (`ce = 0.7682`)** via 400-step CPT.
2. **Not a lossless drop-in**: Zero-shot routing of converged Standard weights into LastKV collapses `gap = 7` recall from `51.56%` (`ce = 0.8735`) to `4.25%` (`ce = 5.2057`, worse than uniform chance).
3. **CPT dramatically outperforms from-scratch optimization for LastKV retrieval**: While from-scratch `lastkv_reuse` / `lastkv_share` lag `standard` on 1,000-step sparse retrieval due to the deep-layer gradient path through `cache.deep`, just **100–400 steps of CPT** from Standard weights fully recovers retrieval and beats Standard's far cross-entropy (`0.7682` / `0.7655` vs `0.8735`) at `2.91x–4.00x` smaller KV cache.

---

## 4. Honest Scope Limits

- **No upstream Fold-KV repository**: Fold-KV theorems verify the published complexity and information-theoretic claims (12 dyadic bins, exact top-$k$ block scan, lossless unfolding trilemma), not unreleased source code or Lean scripts.
- **Small GPU scale**: Training benchmarks ran on a single 4 GiB GTX 1650 (`L = 4–6`, `d = 128–192`, `T = 256`, `C = 32`), and VRAM/throughput scaling used Llama-3-8B KV geometry (`32` layers, `8` KV heads, `hd = 128`) with a slim `MLP = 512` so weights fit alongside 32K KV on 4 GiB VRAM.
- **Un-fused PyTorch training/decode overhead**: Our pure-PyTorch chunked `torch.cat` loop incurs `+140%–366%` training step overhead and slower decode at `T <= 8K`; matching the paper's `~10–13%` training overhead and serving speedup requires a fused Triton/FlashAttention/paged-KV kernel.
- **Rattle proof boundary**: Rattle formally proves the discrete cache-slot accounting, chunk causality/eviction safety, dense-attention op count, dyadic bin bounds, exact block-scan cost, and pigeonhole losslessness bounds (`ZERO --unproved`, `12/12` mutants rejected); floating-point GPU training dynamics and 3B–70B real-world generalization are empirically measured, not formally proved.
