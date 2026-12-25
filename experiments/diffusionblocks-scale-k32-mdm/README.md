# Rattle PTX v3 — Wider $K=32$ Continuous DiffusionBlocks & Discrete Masked DiffusionBlocks (MDM) Scaling Study

This package scales our formally-verified Rattle `sm_75` GPU stack (`rattle_gpu_k16.ptx` 16×16 tiled GEMM + `db_kernels_v2.ptx` 12-kernel FP32 stability & log-prob mixture suite) to **multi-million-parameter wider models** across two matched 3-seed (`7201–7203`) physical GPU studies on **NVIDIA GeForce GTX 1650 (`sm_75`)** using frozen WikiText-2 byte splits (`train.bin`, `validation.bin`, `test.bin`):

1. **Part A — Wider Continuous EDM DiffusionBlocks (`W=192, H=384, heads=6, T=64, B=8, K=32`, 30.0s wall/run):** Compares 32-layer Standard Transformer (`9.56M` params) and $K=32$ Looped BPTT (`394K` params) against Rattle-stabilized 1-pass and Detached 2-pass DiffusionBlocks (`394K` params) using a new **width-invariant Rattle head-norm cap** $C_{\text{head}}(W) = 10\sqrt{32/W} = 4.0825$.
2. **Part B — Wider Discrete Masked DiffusionBlocks (`W=256, H=512, heads=8, T=64, B=16, L=16`, ~8.6M–10.0M params, 25.0s wall/run):** Integrates Rattle PTX v2 hardware stability (`db_gpu_finite_norm_sq` + `db_gpu_scale_clamp` + `db_gpu_scaled_log_softmax` + cosine LR + monotonic rollback) with time-partitioned Discrete Masked DiffusionBlocks (`4×4L` and `8×2L`) against an end-to-end 16-layer MDM (`16L`).

> **Public Hugging Face Model Release (with all 9 verified `.safetensors` checkpoints):**  
> https://huggingface.co/ScAGI/rattle-diffusionblocks-scale-k32-mdm

---

## Key Scientific Findings (Honest Reporting — Both Breakthroughs & Scaling Limits)

### 1. Part A: Width-Invariant Head-Norm Scaling Law + Honest Gaussian-Codebook Ceiling (`W=192, K=32`)
- **Width-scaling failure & fix:** Keeping the narrow-model ($W=32$) head-norm cap `10.0` at $W=192$ (`||codebook[y]||_2 = 0.5*sqrt(192) = 6.93`, 2.45× larger than at $W=32$) caused severe logit overconfidence (`6.2851` final `M=4` bpb, `8.6067` `M=1` on seed `7201`). Applying the width-invariant cap $C_{\text{head}}(W) = 10\sqrt{32/W} = 4.0825$ via `db_gpu_scale_clamp` reduced final `M=4` bpb by **−1.2815 bpb** (`6.2851 → 5.0036`) and rollback `M=4` by **−0.7456 bpb** (`5.4677 → 4.7221`).
- **Throughput & $O(1)$ VRAM advantage scales cleanly:** On GTX 1650, `dblock_1pass_w192` ran **12.5× faster/step** (`15.46 ms` vs `193.41 ms`) with **9.1× lower activation VRAM** (`10.81 MB` vs `98.28 MB`) than `loop_k32_w192` (**15.5× faster** and **12.4× lower activation VRAM** than `std_32l_w192`). Detached 2-pass (`dblock_2pass_w192`) ran **6.1× faster/step** (`31.68 ms`) with **7.4× lower activation VRAM** (`13.25 MB`, strictly $O(1)$ in $K$) and outperformed 1-pass on stability (`4.7733` vs `5.0370` final `M=4`), rollback (`4.7080` vs `4.7212`), and validation-calibrated `M=16` mixture NLL (`4.6149` vs `4.6546`).
- **Honest negative/scaling-limit finding:** Unlike narrow $W=32$ (where 30s $K=32$ BPTT stalled near `4.79 bpb`), at wider $W=192$ direct discrete autoregressive CE reached `3.7566 ± 0.0295` (`std_32l_w192`, 9.56M) and `4.0165 ± 0.1366` (`loop_k32_w192`, 394K). Continuous Gaussian-codebook EDM DiffusionBlocks plateaued near `4.61 bpb` (calibrated `M=16`), exposing the **continuous random-codebook representation bottleneck** at wider dimensions.

### 2. Part B: Discrete Masked DiffusionBlocks + Rattle PTX v2 Breaks the Bottleneck (3/3 Seed Win on Every Metric)
- Removing the continuous Gaussian codebook and running time-partitioned **Discrete Masked DiffusionBlocks (RoPE MDM, `W=256, L=16`, ~8.6M–10.0M params)** with Rattle PTX v2 stability delivered a **3/3 seed win over end-to-end 16L MDM on quality, training speed, evaluation latency, AND memory**:
  - **`mdm_part_8x2l_w256` (`9.98M` params, 8 blocks × 2 active layers):** **`4.4159 ± 0.0296` NELBO bpb** (**−0.1368 bpb better** than `mdm_e2e_16l_w256`'s `4.5527 ± 0.0692`, beating E2E on 3/3 seeds), **6.83× faster training step** (`30.91 ms` vs `211.28 ms`), **6.94× faster 16-step evaluation** (`1197.7 ms` vs `8307.8 ms`), **7.24× lower isolated step activation+grad VRAM** (`32.20 MB` vs `233.05 MB`), and **2.04× lower peak total VRAM** (`163.06 MB` vs `332.46 MB`) — **#1 Index (100.0)**.
  - **`mdm_part_4x4l_w256` (`9.19M` params, 4 blocks × 4 active layers):** **`4.4535 ± 0.0353` NELBO bpb** (**−0.0992 bpb better** than E2E on 3/3 seeds), **3.77× faster training step** (`56.10 ms`), **3.76× faster 16-step eval** (`2208.0 ms`), **3.81× lower isolated step activation+grad VRAM** (`61.23 MB` vs `233.05 MB`) — **Index 98.9**.
  - **Rattle PTX v2 stability ablation (`4×4L`, seed `7201`):** Disabling Rattle GPU finite/clip guarding + cosine LR (`mdm_part_4x4l_w256_raw`) ran 10.8% more steps (`493` vs `445`) yet scored **+0.0731 bpb WORSE** (`4.4941` vs `4.4210`), with low-noise quartile Q1 degrading by **+0.1656 bpb** (`4.3883` vs `4.2227`).

---

## Ranking Index Formula

$$\text{RawIndex} = \frac{8.0 - \text{FinalTestBPB}}{\text{TrainWallSeconds}}, \qquad \text{Index} = 100 \times \frac{\text{RawIndex}}{\max_i \text{RawIndex}_i}$$

where `8.0` bpb is the uniform random byte baseline ($\log_2 256 = 8.0$). Higher Index is better.

---

## Part A Results — Wider $K=32$ Continuous DiffusionBlocks (`W=192, H=384, heads=6, T=64, B=8, K=32`)

3 seeds (`7201, 7202, 7203`), `30.0s` training wall/run on GTX 1650 (`sm_75`), untouched `test.bin` (16 fixed batches).

| Arm | Params | Mean Steps | ms/step | Act VRAM (MB) | Peak Total VRAM (MB) | Final Test `M=4` BPB (↓) | Rollback `M=4` BPB (↓) | Rollback `M=1` / `M=16` BPB | Calibrated `M=16` BPB (tau*) | Index (↑) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `std_32l_w192` (32L AR) | 9,560,448 | 126.0 | 239.70 | 134.27 | 282.70 | **3.7566 ± 0.0295** | 3.7566 | 3.7566 / 3.7566 | 3.7566 (1.00) | **100.0** |
| `loop_k32_w192` (K=32 BPTT) | 394,368 | 157.0 | 193.41 | 98.28 | 177.71 | 4.0165 ± 0.1366 | 4.0165 | 4.0165 / 4.0165 | 4.0165 (1.00) | 93.8 |
| `dblock_1pass_w192` (cap 4.08) | 394,368 | 1978.0 | **15.46** | **10.81** | **20.27** | 5.0370 ± 0.0595 | 4.7212 ± 0.0130 | 4.8078 / 4.6979 | 4.6546 (0.90) | 70.1 |
| `dblock_2pass_w192` (cap 4.08) | 394,368 | 950.7 | 31.68 | 13.25 | 22.71 | 4.7733 ± 0.0153 | 4.7080 ± 0.0143 | 4.7577 / 4.6963 | 4.6149 (0.80) | 76.3 |

### Part A Width-Scaling Ablation (Seed `7201`, `W=192`, `lr=5e-4`, `30.0s`)

| Arm | Head Cap | `||head||` | Final `M=1` | Final `M=4` | Rollback `M=4` | Cal `M=16` (tau*) |
|---|---:|---:|---:|---:|---:|---:|
| `dblock_1pass_w192_unscaled_cap` | 10.00 | 10.00 | 8.6067 | 6.2851 | 5.4677 | 4.8139 (1.50) |
| `dblock_1pass_w192` (width-inv) | 4.0825 | 4.08 | 5.3242 | 5.0036 | 4.7221 | 4.6452 (0.90) |
| `dblock_2pass_w192` (width-inv) | 4.0825 | 4.08 | 4.9828 | 4.7668 | 4.7242 | 4.6095 (0.80) |

---

## Part B Results — Wider Discrete Masked DiffusionBlocks + Rattle PTX v2 (`W=256, H=512, heads=8, T=64, B=16, L=16`)

3 seeds (`7201, 7202, 7203`), `25.0s` training wall/run on GTX 1650 (`sm_75`), evaluated by exact 16-point stratified continuous-time absorbing-mask NELBO on untouched `test.bin` (8 fixed batches).

| Arm | Params | Active Layers | Mean Steps | ms/step | Isolated Step Act+Grad VRAM* (MB) | Peak Total VRAM (MB) | 16-Step Eval (ms) | Test NELBO BPB (↓) | Time Quartiles `[Q1..Q4]` | Index (↑) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `mdm_e2e_16l_w256` | 8,602,368 | 16 | 118.7 | 211.28 | 233.05 | 332.46 | 8307.8 | 4.5527 ± 0.0692 | `[4.56, 4.5227, 4.5645, 4.5636]` | 96.0 |
| `mdm_part_4x4l_w256` | 9,194,496 | 4 (4×) | 446.0 | 56.10 | 61.23 (**3.81×↓**) | 179.83 | 2208.0 (**3.76×↑**) | 4.4535 ± 0.0353 | `[4.3147, 4.3619, 4.5746, 4.5629]` | 98.9 |
| `mdm_part_8x2l_w256` | 9,984,000 | 2 (8×) | **809.3** | **30.91** (**6.83×↑**) | **32.20** (**7.24×↓**) | **163.06** | **1197.7** (**6.94×↑**) | **4.4159 ± 0.0296** | `[4.3629, 4.2562, 4.4822, 4.562]` | **100.0** |

*VRAM measurement note: In `partB_results.json`, `pre_mem` was captured before `opt.zero_grad(set_to_none=True)` freed the final warmup block's `.grad` buffer, so `max_memory_allocated() - pre_mem` reported `0.00 MB` on partitioned arms whose single-block activation peak was below that residual gradient footprint. `results/partB_vram_probe.json` records the clean post-`zero_grad` single-step activation+grad VRAM (`233.05 MB` → `61.23 MB` → `32.20 MB`), confirming the proved $P$-fold reduction theorem (`3.81×` for $P=4$, `7.24×` for $P=8$).*

### Part B Rattle PTX v2 Stability Ablation (Seed `7201`, `4×4L`, `25.0s`)

| Arm | Rattle Guard + Cosine LR | Steps | ms/step | Test NELBO BPB (↓) | Time Quartiles `[Q1..Q4]` |
|---|---|---:|---:|---:|---|
| `mdm_part_4x4l_w256_raw` | Disabled | 493 | 50.77 | 4.4941 | `[4.3883, 4.3751, 4.6237, 4.5892]` |
| `mdm_part_4x4l_w256` | **Enabled (PTX v2)** | 445 | 56.25 | **4.4210** (**−0.0731**) | `[4.2227, 4.292, 4.5958, 4.5735]` |

---

## Formal Rattle + AnTT Proof & Physical GPU Qualification Receipts

- **Formal Proofs (`proofs/ScaleK32MdmBounds.antt`, `proofs/scale_k32_mdm.rt`, `proofs/Lib.antt`):**
  - Anchored directly to `RattleIeee.Float.binary32` (`prec=24, emax=127`) and `RattleIeee.Bits` (`ones=255, hid=8388608`).
  - `rattle theorem`: **`RC=0`** (`sha256: b9e65d985f81621ada0e759ec00be74502ed404d380222beaea5ce08ab4b5ebd`)
  - `rattle typing`: **`RC=0`** (`sha256: 8ce4c1dae9aa9774ab93f8a3d5f191cc8f89fb7b97f75cf73cef5b215c4dcbb1`)
  - **Adversarial Negative Mutants:** **`5/5` REJECTED (`RC=1`)** — `mutant_wide_tile_oob`, `mutant_fp32_wide_overflow`, `mutant_2pass_breakeven`, `mutant_mdm_partition_leak`, `mutant_finite_gate_admit_nan`.
- **Rattle `sm_75` PTX Kernels & Physical GTX 1650 Parity:**
  - `ptx/rattle_gpu_k16.ptx` (`sha256: 62db4ff636e286da57b25920a726aff53066345f05894de88e45d51aea054138`): 16×16 tiled `rgpu_gemm_fwd/dx/dw`; on `(1024×256×768)` vs CPU FP64: `fwd_max_abs_err = 4.967e-05` (**0.70%** of proved Higham bound), `dw_max_abs_err = 1.873e-04` (**0.20%** of Higham bound), ~232.6 GFLOP/s.
  - `ptx/db_kernels_v2.ptx` (`sha256: 491f5bf165b86fc026f16b411d1105de2f4134842ea1ba19a03cb5a5d78ef839`): 12-kernel stability & mixture suite; caught **4/4** injected NaN / ±Inf / square-overflow faults; `db_gpu_mix_logprobs` max error `1.034e-06`, simplex error `3.326e-07`.
- **Frozen WikiText-2 Byte Dataset Provenance:**
  - `train.bin`: `10,913,929` B (`sha256: 893b2a7c2b9f9f64d505154744e7582c9b3206b8fc75b30890708602fc681962`)
  - `validation.bin`: `1,144,248` B (`sha256: 8ef749789ca0693435d20b3f81d5638c19edcebc5a68586dcf09bdf47ef9542f`)
  - `test.bin`: `1,287,541` B (`sha256: 051133c722932681a9ff46675c9279c5a54c5a724a9ea7713814551521e78c6b`)

See [`PROOF-SCOPE.md`](PROOF-SCOPE.md) for explicit formal verification boundaries and trusted-computing-base limits.
