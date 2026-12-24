# Scaled 562,944-Parameter Gated Dyadic Convolution vs. Matched Causal Transformer (Rattle CUDA sm_75)

This integration package scales the matched Gated Dyadic Convolution vs. Causal Transformer comparison **33.5×** from the initial 16,800-parameter single-layer test (`W=32, T=96`) up to an exact **562,944-parameter**, 4-layer architecture (`L=4, W=128, H=256, T=256, NH=4, HD=32`) trained GPU-resident on a physical **MSI GP65 NVIDIA GeForce RTX 2060 (6 GiB, sm_75)** using Rattle-generated CUDA PTX/cubin kernels.

## 1. Architecture & Formal Verification Boundary

Both models share the exact parameter layout (`P = 562,944`, divisible by 256) and identical token embeddings, sinusoidal positional encodings, LayerNorm, residual projections, GELU MLPs, cross-entropy loss, gradient clipping, and optimizer:

| Component | Parameter / Shape | Implementation | Formal Rattle Proof Scope |
|---|---|---|---|
| Dyadic Mixer Forward | `T=256, W=128`, 8 causal delays `{1,2,4,8,16,32,64,128}` | `src/dyadic_scaled.rt` → `dyadic_mixer_f32_t256_w128` (`21` regs, `0` spill) | `rattle theorem` + `rattle typing` passed (`src/dyadic_scaled_verify.rt`); mutant `{i-(d-1)*128}` rejected |
| Dyadic Mixer Backward | `T=256, W=128`, race-free reverse gather `128..1` | `src/dyadic_scaled_backward.rt` → `dyadic_backward_f32_t256_w128` (`22` regs, `0` spill) | `rattle theorem` + `rattle typing` passed (`src/dyadic_scaled_backward_verify.rt`); mutant `{i+(d-1)*128}` rejected |
| Shared AdamW Optimizer | `n = 562,944`, `1 <= step <= 10,000`, `2,199` blocks of 256 | `src/adamw_scaled.rt` → `adamw_step_f32_n562944` (`18` regs, `0` spill) | `rattle theorem` + `rattle typing` passed (`src/adamw_scaled_verify.rt`); mutant `step<=10001` rejected |
| Remaining Neural Graph & Attention | 16×16 tiled GEMM, LayerNorm, GELU, CE, warp-coalesced 4-head causal attention | `integration/scaled562k/src/neural_scaled.cu` → `neural_scaled_sm75.cubin` | **Unproved CUDA C++** (verified empirically via CPU–GPU parity) |

> **Honest Scope:** The Rattle proofs establish bounded index safety, causality, no-OOB memory access, and step-range invariants for the three Rattle-emitted CUDA kernels (`dyadic_mixer_f32_t256_w128`, `dyadic_backward_f32_t256_w128`, `adamw_step_f32_n562944`). They do **not** prove the CUDA C++ neural kernels (`neural_scaled.cu`), NVIDIA's `ptxas` assembler, or general LLM-scale generalization.

## 2. RTX 2060 CPU–GPU Numerical Parity (`v4_parity_receipt.json`)

Both models passed single-step forward + backward + AdamW parity on physical RTX 2060 (`B=2, T=256`, `lr=1.5e-3`, peak VRAM `329 MiB`, max temp `54 °C`) against the independent plain-C++ CPU reference (`cpu_ref_step`):

| Mode | CPU BPB | GPU BPB | `|Δ BPB|` | `grad relL2` | `param relL2` | `m relL2` | `v relL2` | Rattle Calls (fwd / bwd / adam) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Gated Dyadic** | `7.42012580` | `7.42012587` | `7.41e-8` | `2.55e-7` | `9.64e-7` | `2.58e-7` | `3.49e-7` | `4 / 4 / 1` |
| **Causal Transformer** | `7.50969530` | `7.50969529` | `1.10e-8` | `2.48e-7` | `1.04e-6` | `2.50e-7` | `3.45e-7` | `0 / 0 / 1` |

## 3. Benchmark 1 — Multi-Domain Byte Language Modeling (3 Seeds, 4.92M Bytes/Seed)

- **Corpus (`LM`):** 8.39 MiB strictly disjoint train/eval split across 4 domains (`python` stdlib, `rattle` source, `c_headers`, `english_docs` prose), 256 held-out eval windows (64/domain, 128 scored tail bytes = 32,768 eval bytes), plus 256 cross-domain prefix-corrupted counterfactual windows (`context_gain_bpb = corrupt_bpb - clean_bpb`).
- **Training (`v4` clean init: `emb_std=0.05, pos_scale=0.025`):** 3 seeds (`6201, 6202, 6203`), 1,200 steps (`B=16, T=256` = `4,915,200` bytes/seed), cosine LR `3e-3 → 3e-4` (30-step warmup), exact `(p, m, v)` checkpointing in 300-step chunks under RTX 2060 thermal/VRAM self-guard (`max 79 °C`).

### 3-Seed Trajectory & Equal-Token / Equal-Wall-Time Results

| Step (Bytes) | Dyadic BPB (mean ± std) | Transformer BPB (mean ± std) | Dyadic Acc | Transformer Acc | Dyadic Time / Speed | Transformer Time / Speed |
|---|---:|---:|---:|---:|---:|---:|
| 300 (1.23M) | `3.7342 ± 0.0203` | `3.8592 ± 0.0046` | `32.56%` | `30.00%` | `11.07 s` (`111.0K B/s`) | `19.22 s` (`63.9K B/s`) |
| 600 (2.46M) | `3.5402 ± 0.0079` | `3.6422 ± 0.0128` | `35.64%` | `32.35%` | `22.17 s` (`110.8K B/s`) | `38.56 s` (`63.7K B/s`) |
| 900 (3.69M) | `3.4116 ± 0.0077` | `3.4615 ± 0.0230` | `37.97%` | `35.47%` | `33.26 s` (`110.8K B/s`) | `57.99 s` (`63.6K B/s`) |
| **1,200 (4.92M)** | **`3.3436 ± 0.0120`** | **`3.3408 ± 0.0225`** | **`39.06 ± 0.32%`** | **`37.83 ± 0.40%`** | **`44.42 s` (`110.7K B/s`)** | **`77.40 s` (`63.5K B/s`)** |

- **Equal-Token Outcome (4.92M bytes):** Virtual tie on overall held-out BPB (`3.3436` vs `3.3408`, difference `0.0028 bpb < 0.25σ`; Dyadic wins Seed `6202`, Transformer edges Seeds `6201` and `6203`). Dyadic wins **3/3 seeds** on top-1 next-byte accuracy (`39.06%` vs `37.83%`, `+1.23%`) and leads on 3/3 seeds at steps `300, 600, 900`. Context-corruption gain is identical (`+0.2471` vs `+0.2469 bpb`), confirming both models actively use the first 128 bytes of context.
- **Equal-Wall-Time Outcome (`44.42 s` on RTX 2060):** Gated Dyadic trains **1.74× faster** (`110.7K` vs `63.5K B/s`) with **20.3% lower device allocation** (`203 MB` vs `255 MB`). At `44.42 s`, Dyadic reaches **`3.3436 bpb`** vs. Transformer's interpolated **`3.5877 bpb`** (`3.6422 bpb` at `38.56 s`) — a **`-0.244 bpb` equal-wall-time advantage** for Dyadic.

### Per-Domain Held-Out BPB at Step 1,200 (3-Seed Mean ± Std)

| Domain | Gated Dyadic BPB | Causal Transformer BPB | Winner (Δ BPB) |
|---|---:|---:|---|
| `english_docs` | **`3.0962 ± 0.0222`** | `3.2138 ± 0.0136` | **Dyadic (`-0.1176 bpb`)** |
| `python` | `3.1431 ± 0.0035` | `3.1364 ± 0.0418` | Tie (`-0.0067 bpb`, Dyadic 12× lower seed std) |
| `rattle` | `2.9145 ± 0.0175` | **`2.8543 ± 0.0241`** | **Transformer (`-0.0602 bpb`)** |
| `c_headers` | `4.2206 ± 0.0194` | **`4.1586 ± 0.0161`** | **Transformer (`-0.0620 bpb`)** |

> **Diagnostic Note on Initialization Scale (`v3` vs `v4`):** An earlier 3-seed run (`receipts/v3_unscaled_pos_receipts.ndjson`) used `emb_std=0.02` with unscaled unit sinusoidal positions (`pos_scale=1.0`, a 35:1 positional-noise mismatch). Under that flawed init, both models scored ~0.6–0.7 bpb worse and Dyadic won 3/3 seeds (`3.9480 ± 0.0115` vs `4.0491 ± 0.0500 bpb`) because fixed-tap convolution is less disrupted by positional noise than dot-product attention. Catching this via the recall benchmark motivated the v4 fix (`emb_std=0.05, pos_scale=0.025`). Both `v3` and `v4` receipts are preserved verbatim.

## 4. Benchmark 2 — Arbitrary Long-Distance Associative Recall (`mqar3`, 3 Seeds)

To test Dot's explicit hypothesis that **arbitrary long-distance associative recall** is a structural weakness of fixed-tap Gated Dyadic Convolution, we evaluated both architectures on a clean Zoology-style 8-pair associative recall fixture (`mqar3`: blank `.` filler, 16 keys `a–p`, 16 values `A–P`, uniform chance = `6.25% / 4.000 bpb`, uniform training distances `d ∈ [12..232]`, and 1,000 held-out eval queries split across 5 exact distances `d = q_kpos - b_vpos ∈ {16, 45, 128, 175, 224}`, so `d=16` and `d=128` land directly on Dyadic's power-of-2 taps while `d=175, 224` exceed its single-layer max tap `128`).

### 3-Seed `mqar3` Results at Step 1,200 (`lr=4e-3`, Seeds `6201, 6202, 6203`)

| Architecture | Overall Acc | Overall BPB | `d=16` (tap) | `d=45` (off-tap) | `d=128` (tap) | `d=175` (>128) | `d=224` (>128) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Gated Dyadic** | `6.57 ± 0.38%` | `4.0040 ± 0.0038` | `5.5 ± 1.5%` | `6.8 ± 0.3%` | `6.0 ± 1.3%` | `8.5 ± 0.9%` | `6.0 ± 1.0%` |
| **Causal Transformer** | **`20.53 ± 3.66%`** | **`3.3650 ± 0.3169`** | **`17.3 ± 1.9%`** | **`16.5 ± 0.5%`** | **`20.7 ± 3.1%`** | **`21.7 ± 5.7%`** | **`26.5 ± 10.5%`** |

- **Key Finding:** **Dot's recall hypothesis is decisively confirmed on 3/3 seeds.** Gated Dyadic stayed flat at uniform chance (`6.57% / 4.004 bpb`) across **all 5 distances** — even at exact power-of-2 taps `d=16` and `d=128`, and even when Seed `6201` was extended to 2,400 steps (`4.1% / 4.011 bpb`), as well as on the harder 16-pair noisy-filler `mqar2` fixture at 2,400 steps (`2.3% / 5.177 bpb` vs chance `2.78% / 5.170 bpb`). By contrast, the matched Causal Transformer learned distance-invariant recall across all 5 distances on 3/3 seeds (`3.13×` Dyadic accuracy overall, `-0.639 bpb`), peaking at **`37.5%` at `d=224`** on Seed `6203` (and continuing down to `3.160 bpb` at step 2,400 on Seed `6201`, and `11.5% / 4.717 bpb` with `19.5%` at `d=224` on `mqar2`).
- **Connection to Benchmark 1:** This exact content-addressed lookup gap explains the per-domain LM split: Transformer edges Dyadic on identifier-heavy code (`rattle` `-0.060 bpb`, `c_headers` `-0.062 bpb`), while Dyadic strongly outperforms Transformer on natural prose (`english_docs` `-0.118 bpb`) and leads massively at equal wall-clock time (`-0.244 bpb`, `1.74×` speed).

## 5. Conclusions & Recommended Next Experiment

1. **What scaled:** Gated Dyadic Convolution scaled cleanly 33.5× to 562,944 parameters with formally verified Rattle CUDA kernels (`dyadic_mixer`, `dyadic_backward`, `adamw`), matching a 4-layer Causal Transformer's 4-domain byte-LM BPB at equal tokens while training **1.74× faster** with **20.3% lower device memory** (`-0.244 bpb` ahead at equal wall time).
2. **What broke:** Pure fixed-tap Dyadic mixing cannot perform sparse content-addressed arbitrary-distance lookup (`mqar3`: `6.57%` chance vs Transformer `20.53%`, up to `37.5%` at `d=224`), and trails slightly on code domains that reward exact symbol copying.
3. **Next architectural step:** Test a **3:1 Hybrid (3 Rattle Gated Dyadic layers + 1 Causal Attention layer)** at matched parameter count to capture Dyadic's throughput/memory/prose advantage together with Attention's content-addressed long-distance recall.

## 6. Reproducing

```bash
# 1. Re-run Rattle formal proofs + negative mutants (on geth with pinned Rattle toolchain)
cd rattle/experiments/gpu-ptx-backend
./prove_scaled_local.sh

# 2. Emit Rattle sm_75 PTX/cubins, assemble neural_scaled.cu, build Linux + MSI Windows binaries
./integration/scaled562k/scripts/build_scaled562k.sh

# 3. Generate frozen 4-domain LM and mqar3 associative recall datasets
python3 integration/scaled562k/scripts/prepare_scaled_data.py
python3 integration/scaled562k/scripts/prepare_mqar3_data.py

# 4. On MSI RTX 2060: verify CPU-GPU parity, then run LM and MQAR3 suites
scaled-bench-msi.exe --verify-parity <cubin_dir> <data_dir>/lm_eval.bin
```
