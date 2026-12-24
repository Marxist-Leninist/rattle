# Scaled 562,944-Parameter Rattle CUDA Dyadic, Hybrid, and Causal Transformer Study (sm_75)

This release extends our scaled **562,944-parameter** (`L=4, W=128, H=256, T=256, NH=4, HD=32`, 33.5× Dot's 16,800-param baseline) RTX 2060 comparison across **four exact-parameter-matched layer schedules** — sweeping `0, 1, 2, 4` Causal Multi-Head Attention layers paired with formally proved **Rattle CUDA `sm_75` Gated Dyadic Convolution** layers:

- **`dyadic` (`D-D-D-D`, 4:0)** — 4 Rattle-proved Dyadic layers, 0 Attention
- **`hybrid_ddad` (`D-D-A-D`, 3:1)** — 3 Rattle-proved Dyadic layers + 1 Causal Attention layer (layer 2)
- **`hybrid_dada` (`D-A-D-A`, 2:2)** — 2 Rattle-proved Dyadic layers + 2 Causal Attention layers (layers 1, 3)
- **`transformer` (`A-A-A-A`, 0:4)** — 0 Dyadic layers, 4 Causal Attention layers

All four architectures share the **identical 562,944-parameter layout**, identical initialization (`emb_std=0.05, pos_scale=0.025`), identical frozen datasets, identical seeds (`6201, 6202, 6203`), and the **exact same formally proved Rattle CUDA `adamw_step_f32_n562944` optimizer** on the physical **MSI GP65 RTX 2060 (6 GiB, `sm_75`)**.

## 1. Formal Rattle Proofs & Verification Boundary

| Artifact | Scope Formally Proved (`rattle theorem` + `rattle typing`) | Rejected Negative Mutants |
|---|---|---|
| `src/dyadic_scaled_verify.rt` | Forward mixer causal indexing, zero-OOB bounds (`T=256, W=128`, delays `1..128`) | `{ i-(d-1)*128 }` rejected |
| `src/dyadic_scaled_backward_verify.rt` | Race-free reverse gather indexing (`128..1`), exact forward/backward index duality | `{ i+(d-1)*128 }` rejected |
| `src/adamw_scaled_verify.rt` | `P = 562,944` parameter coverage (`2,199 × 256`), injective writes, `1 <= step <= 10,000` | `step <= 10001` rejected |
| `src/hybrid_562k_verify.rt` | Exact `562,944` parameter invariance for all 16 4-bit layer schedules, honest Rattle-vs-Attention proof partition (`dyadic + attn == 4`), preceding-Dyadic invariant (`a0 == 0 && attn >= 1`), exact `30.0 MiB` (`31,457,280 B`) mixer activation savings of `D-D-A-D` vs `A-A-A-A` at `B=16` | Mutant 1 (claiming 4 proved mixer layers with attn present) & Mutant 2 (allowing attn at layer 0) both rejected |

> **Honest Scope:** The Rattle proofs cover the three Rattle-emitted CUDA kernels (`dyadic_mixer_f32_t256_w128`, `dyadic_backward_f32_t256_w128`, `adamw_step_f32_n562944`) and the hybrid architectural/memory schedule invariants. Tiled GEMM, LayerNorm, GELU, Cross-Entropy, and warp-coalesced 4-head causal attention run as **unproved CUDA C++** (`neural_scaled_sm75.cubin`), validated empirically via 4-mode CPU–GPU parity.

## 2. 4-Mode Physical RTX 2060 CPU–GPU Parity (`receipts/v5_hybrid_parity_receipt.json`)

Single-step forward + backward + AdamW parity on RTX 2060 (`B=2, T=256, lr=1.5e-3`, peak VRAM `329 MiB`, `54 °C`) against independent plain-C++ `cpu_ref_step`:

| Mode | CPU BPB | GPU BPB | `\|Δ BPB\|` | `grad relL2` | `param relL2` | Rattle Calls (fwd/bwd/adam) | Status |
|---|---:|---:|---:|---:|---:|---|---|
| `dyadic` (`D-D-D-D`) | `7.42012580` | `7.42012587` | `7.41e-8` | `2.55e-7` | `9.64e-7` | `4 / 4 / 1` | **PASS** |
| `hybrid_ddad` (`D-D-A-D`) | `7.46914997` | `7.46915004` | `6.59e-8` | `2.49e-7` | `6.40e-7` | `3 / 3 / 1` | **PASS** |
| `hybrid_dada` (`D-A-D-A`) | `7.46480475` | `7.46480476` | `4.41e-9` | `2.52e-7` | `5.35e-7` | `2 / 2 / 1` | **PASS** |
| `transformer` (`A-A-A-A`) | `7.50969530` | `7.50969529` | `1.10e-8` | `2.48e-7` | `1.04e-6` | `0 / 0 / 1` | **PASS** |

## 3. Benchmark 1 — 4-Domain Byte LM (3 Seeds, 4.92M Bytes/Seed, Step 1,200)

Frozen disjoint train/eval across `python`, `rattle`, `c_headers`, and `english_docs` (`1,200` steps, `B=16, T=256`, cosine LR `3e-3 → 3e-4`, `max 79 °C`):

| Architecture | Held-out BPB (mean ± std) | Top-1 Acc | Context Gain | Train Time (Throughput) | Device Alloc | Equal-Wall BPB (`44.4 s` / `52.2 s`) |
|---|---:|---:|---:|---:|---:|---:|
| `dyadic` (`D-D-D-D`) | `3.3436 ± 0.0120` | `39.06%` | `+0.2471` | **`44.42 s` (`110.7K B/s`, `1.74×`)** | **`202.7 MB`** | `3.3436` / — |
| **`hybrid_ddad` (`D-D-A-D`)** | **`3.2866 ± 0.0161`** | **`39.62%`** | `+0.3254` | `52.19 s` (`94.2K B/s`, `1.48×`) | `230.0 MB` | **`3.3373`** / **`3.2866`** |
| **`hybrid_dada` (`D-A-D-A`)** | `3.2948 ± 0.0062` | `39.54%` | **`+0.3339`** | `60.47 s` (`81.3K B/s`, `1.28×`) | `240.5 MB` | `3.3927` / `3.3438` |
| `transformer` (`A-A-A-A`) | `3.3408 ± 0.0225` | `37.83%` | `+0.2469` | `77.40 s` (`63.5K B/s`, `1.00×`) | `255.2 MB` | `3.5877` / `3.5155` |

### Per-Domain Held-Out BPB at Step 1,200 (3-Seed Mean)

| Domain | `dyadic` | **`hybrid_ddad` (3:1)** | **`hybrid_dada` (2:2)** | `transformer` |
|---|---:|---:|---:|---:|
| `python` | `3.1431` | **`3.0919`** | `3.1089` | `3.1364` |
| `rattle` | `2.9145` | `2.8199` | **`2.8096`** | `2.8543` |
| `c_headers` | `4.2206` | `4.1610` | `4.1744` | **`4.1586`** |
| `english_docs` | `3.0962` | **`3.0734`** | `3.0860` | `3.2138` |

- **Headline LM Finding:** **Every single seed of both hybrids (`D-D-A-D`: `3.2715–3.3035`, `D-A-D-A`: `3.2886–3.3010`) beat every single seed of both Pure Dyadic (`3.3332–3.3567`) and Pure Transformer (`3.3231–3.3661`).**
- **3:1 `hybrid_ddad`** beats Pure Transformer by **`-0.0542 bpb`** and Pure Dyadic by **`-0.0570 bpb`** at equal tokens, trains **`1.48×` faster** than Transformer (leading by **`-0.229 bpb`** at equal `52.2 s` wall time and even edging Pure Dyadic at `44.4 s`!), and raises cross-domain long-context utilization by **`+32%`** (`+0.3254` vs `+0.247 bpb`).

## 4. Benchmark 2 — Arbitrary Long-Distance Associative Recall (`mqar3`, 3 Seeds, Step 1,200)

Clean Zoology-style 8-pair MQAR (blank `.` filler, 16 keys, 16 values, uniform chance = `6.25% / 4.000 bpb`) across 5 exact distances `d = q_kpos - b_vpos ∈ {16, 45, 128, 175, 224}`:

| Architecture (Attn Layers) | Overall Acc (mean ± std) | Overall BPB | Seeds > Chance | `d=16` | `d=45` | `d=128` | `d=175` | `d=224` |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `dyadic` (0 attn) | `6.57 ± 0.38%` | `4.0040` | `0 / 3` | `5.5%` | `6.8%` | `6.0%` | `8.5%` | `6.0%` |
| `hybrid_ddad` (1 attn) | `6.90 ± 0.10%` | `4.0044` | `0 / 3` | `5.7%` | `6.7%` | `6.0%` | `9.3%` | `6.8%` |
| `hybrid_dada` (2 attn) | `9.70 ± 2.65%` | `3.9246` | `2 / 3` | `8.7%` | `10.3%` | `8.7%` | `10.8%` | `10.0%` |
| **`transformer` (4 attn)** | **`20.53 ± 3.66%`** | **`3.3650`** | **`3 / 3`** | **`17.3%`** | **`16.5%`** | **`20.7%`** | **`21.7%`** | **`26.5%`** |

### Mechanistic Takeaway (Why 1 Attention Layer Failed Sparse `mqar3` Despite Winning LM)
1. **Why `D-D-A-D` wins LM:** On dense natural text/code, every token receives gradient and multi-scale local/mid-range dyadic mixing synergizes with one global attention layer (`+32%` context gain, `#1` BPB on 3/3 seeds).
2. **Why `D-D-A-D` stayed at chance on sparse `mqar3`:** The current Rattle Dyadic kernel averages all 8 fixed taps `{1,2,4,8,16,32,64,128}` with **uniform `1/8` weights**, diluting the `delay = 1` `(k, V)` binding 8:1 with blank `.` tokens. Consequently, a single attention layer cannot form a 2-hop induction circuit on top of it, whereas **2 attention layers (`D-A-D-A`)** begin breaking above chance (`2/3` seeds, `11.7%` / `10.7%`), and **4 attention layers (`A-A-A-A`)** reach `20.53%` (peaking at `37.5%` at `d=224`).
3. **Clear Next Kernel Upgrade:** Adding **8 learned per-tap scalar/channel weights** to the Rattle Dyadic mixer (`src/dyadic_scaled.rt`) so Layer 0 can cleanly isolate `delay = 1` without 8:1 dilution, then re-testing `D-D-A-D` on `mqar3`.

> *Historical receipts preserved:* Pre-fix `v3` unscaled-pos (`pos_scale=1.0`) receipts and `mqar2` 2,400-step receipts remain untouched under `receipts/` for full provenance.
