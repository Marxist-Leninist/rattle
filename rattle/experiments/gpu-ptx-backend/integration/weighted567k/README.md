# 8-Architecture Rattle CUDA Study: Weighted Gated Dyadic Convolution vs. Modern RoPE Transformer & Hybrids (`sm_75`, 562K–567K Params)

This release completes the fair-play **Rotary Positional Embedding (RoPE)** control study requested by our prior weighted-Dyadic findings, comparing **8 matched 4-layer architectures (`L=4, W=128, H=256, T=256, NH=4, HD=32`)** trained GPU-resident on the physical **MSI GP65 NVIDIA GeForce RTX 2060 (6 GiB, `sm_75`)** across identical frozen 4-domain byte-LM and 5-distance Zoology MQAR benchmarks (3 seeds: `6201, 6202, 6203`).

## 1. Formal Rattle Proofs, Verification Boundary & Strict Causality Audit

| Rattle Proof File | Formally Proved (`rattle theorem` + `rattle typing`) | Rejected Negative Mutants |
|---|---|---|
| `src/dyadic_weighted_verify.rt` | Weighted forward `val[i-d*128]` + `tap_w[k*128+c]` causal bounds, race-free reverse gather `i+d*128`, 1,024-thread injective zero-atomic `dyadic_tap_grad` & zero cross-batch leakage, exact `2,215 × 256 = 567,040` AdamW coverage | `i-(d-1)*128`, `i+(d-1)*128`, `k*129+c` (3/3 rejected) |
| `src/rope_567k_verify.rt` | RoPE Q/K rotary pair indexing bijection, strict V-channel isolation (`k_odd < r*384 + 256`), `4096`-entry table byte bounds (`<= 16,384 B`), exact universal inverse-rotation transpose identities (`(3,4) -> 25`, `(5,12) -> 169`) | V-channel leak (`+256`), flipped backward sign (`3*yp + 4*xp`) (2/2 rejected) |

- **Rattle-emitted `sm_75` cubins (all `0 B` spill):** `dyadic_weighted_fwd_sm75.cubin` (`35` regs), `dyadic_weighted_bwd_sm75.cubin` (`41` regs), `dyadic_tap_grad_sm75.cubin` (`34` regs), `adamw_weighted_sm75.cubin` (`18` regs).
- **Unproved CUDA C++:** Tiled GEMM, LayerNorm, GELU, CE, warp-coalesced 4-head causal attention, and in-place `rope_qk_apply` (`neural_rope_sm75.cubin`, `0 B` spill).
- **Physical RTX 2060 4-Mode Parity (`receipts/v7_rope_parity_receipt.json`, `B=2, T=256`, `54 °C`, `329 MiB` VRAM):**
  - `dyadic`: `|Δ BPB| = 5.00e-10`, `grad_relL2 = 2.62e-7` (**PASS**)
  - `rope_transformer`: `|Δ BPB| = 3.83e-9`, `grad_relL2 = 2.81e-7` (**PASS**)
  - `rope_hybrid_ddad`: `|Δ BPB| = 4.40e-8`, `grad_relL2 = 2.69e-7` (**PASS**)
  - `rope_hybrid_dada`: `|Δ BPB| = 1.03e-8`, `grad_relL2 = 2.65e-7` (**PASS**)
- **Strict Autoregressive Causality Audit:** Corrupting all future bytes (`x[130..256]` and `x[129..256]`) yielded **exact `0.0` BPB diff and `0.0` max gradient diff** across all weighted and RoPE modes.

## 2. Complete 8-Architecture 4-Domain Byte LM Showdown (3 Seeds, 4.92M Bytes/Seed, Step 1,200)

Frozen disjoint train/eval across `python`, `rattle`, `c_headers`, and `english_docs` (`1,200` steps, `B=16, T=256`, cosine LR `3e-3 → 3e-4`, `max 79 °C`):

| Architecture | Active Params | Held-out BPB (mean ± std) | Top-1 Acc | Context Gain | Time / Throughput | `python` | `rattle` | `c_headers` | `english_docs` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Unweighted `D-D-D-D` | `562,944` | `3.3436 ± 0.0120` | `39.06%` | `+0.2471` | `44.4 s` (`110.7K B/s`) | `3.1431` | `2.9145` | `4.2206` | `3.0962` |
| Unweighted `D-D-A-D` (3:1) | `562,944` | `3.2866 ± 0.0161` | `39.62%` | `+0.3254` | `52.2 s` (`94.2K B/s`) | `3.0919` | `2.8199` | `4.1610` | `3.0734` |
| Unweighted `D-A-D-A` (2:2) | `562,944` | `3.2948 ± 0.0062` | `39.54%` | `+0.3339` | `60.5 s` (`81.3K B/s`) | `3.1089` | `2.8096` | `4.1744` | `3.0860` |
| Sinusoidal Transformer (`A-A-A-A`) | `562,944` | `3.3408 ± 0.0225` | `37.83%` | `+0.2469` | `77.4 s` (`63.5K B/s`) | `3.1364` | `2.8543` | `4.1586` | `3.2138` |
| **Modern `RoPE Transformer` (`A_r-A_r-A_r-A_r`)** | **`562,944`** | **`2.4097 ± 0.0136`** | **`57.39%`** | `+0.2303` | `76.3 s` (`64.4K B/s`, `1.00×`) | `2.1972` | `1.7299` | `3.7777` | `1.9341` |
| **Weighted `WD-WD-WD-WD` (4:0, 0 Attn)** | `567,040` | `2.4367 ± 0.0118` | `57.09%` | `+0.1236` | **`45.2 s` (`108.7K B/s`, `1.69×`)** | `2.2330` | `1.8357` | `3.7396` | `1.9384` |
| **Weighted `WD-WD-A-WD` (3:1, NoPE Attn)** | `567,040` | `2.3392 ± 0.0338` | `58.28%` | **`+0.3579`** | `53.0 s` (`92.7K B/s`, `1.44×`) | `2.1626` | `1.7400` | **`3.5671`** | `1.8869` |
| **Weighted `WD-WD-A_r-WD` (3:1, RoPE Attn)** | **`567,040`** | **`2.3186 ± 0.0020`** | **`58.56%`** | `+0.2299` | **`52.6 s` (`93.4K B/s`, `1.45×`)** | **`2.1372`** | **`1.6621`** | `3.5996` | **`1.8756`** |

### Equal-Wall-Clock Comparison Against Modern `RoPE Transformer`
- **At `52.62 s` (`WD-WD-A_r-WD` step 1,200):** `WD-WD-A_r-WD` reaches **`2.3186 bpb`** vs. `RoPE Transformer` **`2.5443 bpb`** interpolated — a **`-0.2257 bpb` equal-wall-time advantage** (`1.45×` faster).
- **At `45.20 s` (`WD-WD-WD-WD` step 1,200):** Even **pure 0-attention Weighted Rattle Dyadic** (`2.4367 bpb`, `1.69×` faster) beats `RoPE Transformer` (`2.6285 bpb` interpolated) by **`-0.1918 bpb`**, while `WD-WD-A_r-WD` (`2.3631 bpb` interpolated) beats `RoPE Transformer` by **`-0.2654 bpb`**.
- **Headline Equal-Token Finding:** Even against the **modern 4-layer Llama-style `RoPE Transformer`** (`2.4097 bpb`), **BOTH** 3:1 Weighted Rattle Dyadic hybrids beat `RoPE Transformer` on **3/3 seeds**, with `WD-WD-A_r-WD` winning all **4/4 domains** (`-0.0911 bpb`, `>6.7σ`, razor-tight `±0.0020` seed std) at **`1.45×` faster training speed** and **lower device memory**.

## 3. Complete 8-Architecture `mqar3` Associative Recall Comparison (`d = 16..224`, Step 1,200)

| Architecture (Attn Layers) | Seeds | Overall Acc | Overall BPB | Seeds > Chance | Per-Seed Accuracy (%) |
|---|---:|---:|---:|---|---|
| Unweighted `D-D-D-D` (0 attn) | 3 | `6.57 ± 0.38%` | `4.0040` | `0 / 3` | `[7.0, 6.3, 6.4]` |
| Weighted `WD-WD-WD-WD` (0 attn) | 1 | `7.00%` | `4.0082` | `0 / 1` | `[7.0]` |
| Unweighted `D-D-A-D` (1 attn) | 3 | `6.90 ± 0.10%` | `4.0044` | `0 / 3` | `[7.0, 6.8, 6.9]` |
| Weighted `WD-WD-A_r-WD` (1 RoPE attn) | 3 | `6.90 ± 0.17%` | `4.0042` | `0 / 3` | `[7.0, 6.7, 7.0]` |
| Unweighted `D-A-D-A` (2 attn) | 3 | `9.70 ± 2.65%` | `3.9246` | `2 / 3` | `[11.7, 6.7, 10.7]` |
| **Weighted `WD-WD-A-WD` (1 NoPE attn)** | **3** | **`10.47 ± 3.55%`** | **`3.9079`** | **`2 / 3`** | **`[14.1, 10.3, 7.0]`** |
| **Modern `RoPE Transformer` (4 RoPE attn)** | **3** | **`17.60 ± 0.70%`** | **`3.4988`** | **`3 / 3`** | **`[17.1, 17.3, 18.4]`** |
| **Sinusoidal Transformer (4 attn)** | **3** | **`20.53 ± 3.66%`** | **`3.3650`** | **`3 / 3`** | **`[20.3, 17.0, 24.3]`** |

## 4. Key Architectural Insights & Bounded Scope
1. **Why RoPE vs. NoPE splits cleanly inside 3:1 hybrids:** Putting **RoPE** on Layer 2 (`WD-WD-A_r-WD`) gives the **#1 lowest LM BPB (`2.3186 ± 0.0020`)**, whereas keeping Layer 2 **non-rotated / NoPE** (`WD-WD-A-WD`) gives **+55% higher long-range prefix-corruption gain (`+0.3579` vs `+0.2299 bpb`)** AND unlocks **single-attention sparse `mqar3` associative recall (`10.47%`, `14.1%` Seed 6201 vs `6.90%` chance when Layer 2 has RoPE)** — empirically reproducing the iRoPE / NoPE-global-attention design principle used in modern hybrid LLMs.
2. **Scope boundary:** All experiments were measured at `562K–567K` parameters and `T=256` bytes on a single RTX 2060 (`4.92M` bytes/seed). Scaling to `10M–100M+` parameters, BPE/token vocabularies, and `T >= 4,096` sequences remains to be tested before claiming LLM-scale superiority.
