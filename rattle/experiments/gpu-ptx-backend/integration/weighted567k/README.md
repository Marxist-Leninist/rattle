# Learned Per-Channel Weighted Gated Dyadic Convolution & 3:1 Hybrid in Rattle CUDA (`sm_75`)

This release upgrades our Rattle `sm_75` PTX/cubin backend from uniform `1/8`-averaged dyadic mixing (`562,944` params) to **learned per-channel 8-tap Weighted Gated Dyadic Convolution (`567,040` params = `2,215 × 256`, `+0.73%` params)**, driven by a falsifiable mechanistic prediction from our prior 4-way hybrid study:

> **Prior observation:** In `experiments/gpu-ptx-dyadic-hybrid-562k-sm75-20261224`, unweighted 3:1 `D-D-A-D` beat both Pure Dyadic and Pure Transformer on 4-domain LM (`3.2866` vs `3.3436 / 3.3408 bpb`), **yet** stayed flat at chance (`6.90%`, `0/3` seeds) on sparse Zoology `mqar3` associative recall — because uniform `1/8` tap averaging diluted `delay = 1` `(k, V)` bindings 8:1 with blank `.` tokens.
>
> **Hypothesis tested here:** Replacing uniform `1/8` averaging with formally proved, race-free, shift-invariant **per-channel learned tap weights `tap_w[8, 128]`** (`far[b,t,c] = sum_{k: t >= d_k} tap_w[k,c] * val[b,t-d_k,c]`, unbiased uniform `0.125` init, zero `/ cnt(t)` scale distortion) should: (1) unlock single-attention `mqar3` associative recall in 3:1 `WD-WD-A-WD` (while pure 0-attention `WD-WD-WD-WD` remains at chance), and (2) dramatically improve multi-domain byte LM.

Both predictions were **confirmed on physical MSI GP65 RTX 2060 (6 GiB, `sm_75`) silicon**.

## 1. New Formally Proved Rattle CUDA `sm_75` Kernels

All four new kernels are emitted natively by Rattle (`rattle/experiments/gpu-ptx-backend/src/`), assemble via `ptxas -v --gpu-name=sm_75` with **zero stack frame and zero register spills**, and are backed by `src/dyadic_weighted_verify.rt` (`rattle theorem` + `rattle typing` **PASS**, **3/3 negative mutants rejected**: `i-(d-1)*128`, `i+(d-1)*128`, and `k*129+c`):

| Rattle Source | Kernel Entry (`sm_75`) | Regs / Spill | Cubin SHA-256 | Proved Scope |
|---|---|---|---|---|
| `src/dyadic_weighted.rt` | `dyadic_weighted_fwd_f32_t256_w128` | `35` / `0 B` | `2dc79748...` | Causal non-OOB `val[i-d*128]` + `tap_w[k*128+c] < 1024`, same batch & channel |
| `src/dyadic_weighted_backward.rt` | `dyadic_weighted_bwd_f32_t256_w128` | `41` / `0 B` | `ac07b0e6...` | Race-free reverse gather `i+d*128` + exact forward/backward index duality |
| `src/dyadic_tap_grad.rt` | `dyadic_tap_grad_f32_t256_w128` | `34` / `0 B` | `f7b69f58...` | 1,024-thread (`4 × 256`) injective zero-atomic writes, zero cross-batch leakage |
| `src/adamw_weighted.rt` | `adamw_step_f32_n567040` | `18` / `0 B` | `1ae636c1...` | Exact `2,215 × 256 = 567,040` coverage, injective writes, finite-output guard |

> **Honest Scope:** The Rattle proofs cover the 4 Rattle-emitted CUDA kernels (`dyadic_weighted_fwd`, `dyadic_weighted_bwd`, `dyadic_tap_grad`, `adamw_step_f32_n567040`). Remaining neural ops (16×16 GEMM, LayerNorm, GELU, CE, warp-coalesced 4-head causal attention) run via unproved CUDA C++ (`neural_scaled_sm75.cubin`), validated empirically via 4-mode CPU–GPU parity and an explicit causality audit.

## 2. RTX 2060 4-Mode CPU–GPU Parity & Strict Causality Audit

- **Physical RTX 2060 Parity (`receipts/v6_weighted_parity_receipt.json`, `B=2, T=256`, `329 MiB` VRAM, `54 °C`):**
  - `dyadic` (`WD-WD-WD-WD`, `4/4/4/1` Rattle calls): `|Δ BPB| = 4.75e-8`, `grad_relL2 = 2.81e-7`, `param_relL2 = 4.86e-7` (**PASS**)
  - `hybrid_ddad` (`WD-WD-A-WD`, `3/3/3/1` Rattle calls): `|Δ BPB| = 1.38e-8`, `grad_relL2 = 2.53e-7`, `param_relL2 = 4.16e-7` (**PASS**)
  - `hybrid_dada` (`WD-A-WD-A`, `2/2/2/1` Rattle calls): `|Δ BPB| = 3.85e-8`, `grad_relL2 = 2.48e-7`, `param_relL2 = 1.41e-6` (**PASS**)
  - `transformer` (`A-A-A-A`, `0/0/0/1` Rattle calls): `|Δ BPB| = 1.10e-8`, `grad_relL2 = 2.48e-7`, `param_relL2 = 1.02e-6` (**PASS**)
- **Strict Autoregressive Future-Leakage Audit:** Mutating all future bytes `x[130..256]` (for prefix mask `0..128`) and `x[129..256]` (for prefix mask `0..127`) with randomized signed tap weights produced **`future_130_bpb_diff = 0`, `future_129_bpb_diff = 0`, `max_grad_diff = 0`** (exact bit-for-bit zero across all 4 modes and all `567,040` gradients).

## 3. Complete 6-Architecture 4-Domain Byte LM Comparison (3 Seeds, 4.92M Bytes/Seed, Step 1,200)

Identical frozen disjoint train/eval across `python`, `rattle`, `c_headers`, and `english_docs` (`1,200` steps, `B=16, T=256`, `lr = 3e-3 → 3e-4`, seeds `6201, 6202, 6203`, `max 79 °C`):

| Architecture | Params | Held-out BPB (mean ± std) | Top-1 Acc | Context Gain | Time / Speed | `python` | `rattle` | `c_headers` | `english_docs` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Unweighted `D-D-D-D` | `562,944` | `3.3436 ± 0.0120` | `39.06%` | `+0.2471` | `44.4 s` (`110.7K B/s`) | `3.1431` | `2.9145` | `4.2206` | `3.0962` |
| Unweighted `D-D-A-D` (3:1) | `562,944` | `3.2866 ± 0.0161` | `39.62%` | `+0.3254` | `52.2 s` (`94.2K B/s`) | `3.0919` | `2.8199` | `4.1610` | `3.0734` |
| Unweighted `D-A-D-A` (2:2) | `562,944` | `3.2948 ± 0.0062` | `39.54%` | `+0.3339` | `60.5 s` (`81.3K B/s`) | `3.1089` | `2.8096` | `4.1744` | `3.0860` |
| Matched Transformer (`A-A-A-A`) | `562,944` | `3.3408 ± 0.0225` | `37.83%` | `+0.2469` | `77.4 s` (`63.5K B/s`) | `3.1364` | `2.8543` | `4.1586` | `3.2138` |
| **Weighted `WD-WD-WD-WD` (4:0)** | `567,040` | **`2.4367 ± 0.0118`** | **`57.09%`** | `+0.1236` | **`45.2 s` (`108.7K B/s`, `1.71×`)** | `2.2330` | `1.8357` | `3.7396` | `1.9384` |
| **Weighted `WD-WD-A-WD` (3:1)** | `567,040` | **`2.3392 ± 0.0338`** | **`58.28%`** | **`+0.3579`** | **`53.0 s` (`92.7K B/s`, `1.46×`)** | **`2.1626`** | **`1.7400`** | **`3.5671`** | **`1.8869`** |

- **Learned Layer-0 Tap Profile (3-seed mean `|tap_w[k]|`, `d = 1, 2, 4, 8, 16, 32, 64, 128`):**
  - `WD-WD-A-WD`: `[0.3061, 0.2349, 0.1122, 0.0415, 0.0194, 0.0124, 0.0085, 0.0088]` (all 3 seeds independently converged to the same smooth power-law decay from unbiased `0.125` init!).
  - `WD-WD-WD-WD`: `[0.3166, 0.2351, 0.1144, 0.0467, 0.0252, 0.0167, 0.0123, 0.0111]`.
- **Key LM Finding:** Adding just `+0.73%` per-channel tap weights drops 4-domain byte-LM BPB by **`-0.904 bpb`** for pure Dyadic (`2.4367` at `1.71×` Transformer speed) and by a full **`-1.0016 bpb`** (>2× perplexity reduction!) for 3:1 `WD-WD-A-WD` (`2.3392 bpb`, `58.28%` acc, `1.46×` faster than Transformer), while Layer 2's single Attention layer **nearly triples real long-context utilization** (`+0.1236 → +0.3579 bpb`).
- **Critical Baseline Caveat (Honest Framing):** Our matched Transformer baseline uses **additive sinusoidal positional encoding (`pos_scale = 0.025`, no RoPE, no local short convolution)**, inherited from the 16.8K baseline. A RoPE Transformer with relative positional bias would capture local byte offsets far more efficiently than additive sinusoidal attention; benchmarking `WD-WD-A-WD` against a matched **RoPE Transformer** (and at 10M+ scale / `T >= 2048`) is the essential next control.

## 4. `mqar3` Arbitrary Long-Distance Associative Recall (`d = 16, 45, 128, 175, 224`, Step 1,200)

| Architecture (Attn Layers) | Seeds | Overall Acc | Overall BPB | Seeds > Chance | `d(16, 45, 128, 175, 224)` |
|---|---:|---:|---:|---|---|
| Unweighted `D-D-D-D` (0 attn) | 3 | `6.57 ± 0.38%` | `4.0040` | `0 / 3` | `[5.5, 6.8, 6.0, 8.5, 6.0]%` |
| Weighted `WD-WD-WD-WD` (0 attn) | 1 | `7.00%` | `4.0082` | `0 / 1` | `[7.0, 6.5, 7.0, 7.5, 7.0]%` |
| Unweighted `D-D-A-D` (1 attn) | 3 | `6.90 ± 0.10%` | `4.0044` | `0 / 3` | `[5.7, 6.7, 6.0, 9.3, 6.8]%` |
| Unweighted `D-A-D-A` (2 attn) | 3 | `9.70 ± 2.65%` | `3.9246` | `2 / 3` | `[8.7, 10.3, 8.7, 10.8, 10.0]%` |
| **Weighted `WD-WD-A-WD` (1 attn)** | **3** | **`10.47 ± 3.55%`** | **`3.9079`** | **`2 / 3`** | **`[10.5, 11.8, 8.3, 12.7, 9.0]%`** *(Seed 6201: `14.1% / 3.833 bpb`)* |
| Matched Transformer `A-A-A-A` (4 attn) | 3 | `20.53 ± 3.66%` | `3.3650` | `3 / 3` | `[17.3, 16.5, 20.7, 21.7, 26.5]%` |

- **Mechanistic Confirmation:** Learning per-channel tap weights unlocked single-attention associative recall in 3:1 `WD-WD-A-WD` (`6.90% / 0-of-3` → **`10.47% / 2-of-3`**, peaking at **`14.1% / 3.833 bpb`** on Seed `6201` — outperforming even 2-attention unweighted `D-A-D-A` while running `15%` faster), while pure 0-attention `WD-WD-WD-WD` stayed flat at `7.00%` chance. Pure 4-layer Attention (`20.53%`) still leads on sparse synthetic MQAR, confirming that Attention depth directly governs sparse associative recall capacity.
