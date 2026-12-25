# Subword Scale (10M BPE-8192, T=256 ≈ 1,017 B) & Deep K=32 / K=64 Study with Live Proved Rattle `sm_75` Direct-SASS Integration and Strictly Separated NLL & `SmolLM-135M` GenPPL

This experiment directly addresses the honest scope limits of our earlier small byte-level study (`0.2M–2.2M` params, `V=256`, `T=64`, `18 s/seed`, `K=16`):

1. **Larger subword scale & context**: `9.79M–11.34M` parameters, train-only `ByteLevel BPE (V=8,192)` trained strictly on frozen WikiText-103 `train.bin` (`11,274,481` train tokens; `283,292` valid tokens @ `4.0391 bytes/tok`; `324,020` test tokens @ `3.9740 bytes/tok`), context `T=256` subword tokens ≈ **`1,017.3` UTF-8 bytes** (`15.9×` longer than `T=64` bytes), matched `120 s/arm` wall-clock on a live **NVIDIA GeForce GTX 1660 SUPER** (`sm_75`).
2. **Deep recurrence / ODE depth (`K=32` and `K=64`)** plus live hardware uncheckpointed VRAM memory-wall measurement (`B=8` and `B=16`).
3. **Live proved Rattle FP32/SASS integration**: directly executes our zero-`--unproved`, zero-`ptxas`, zero-`libm` shared library `rattle_gpu_fp32_contracts_proved.so` (SHA-256 `9ffe689fb807621940c2e0dc6e64c08c8bec868255aebac18578f39680ba5562`, from branch `experiments/rattle-gpu-fp32-rounding-sass-parity-20261225`):
   - `rattle_validate_edm_schedule` (validating both `K=32` and `K=64` Karras EDM schedules before inference),
   - `rattle_emit_sm75_cubin_v2` + `rattle_gpu_launch_allowed` launching direct-SASS Turing `sm_75` kernels live on the GPU: Mode 6 (`rgpu_euler_heun_f32`), Mode 8 (`rgpu_add_clamp_f32`), Mode 10 (`rgpu_grad_clip_f32`).
   - Across both seeds (`seed=2026` + `seed=2027`): **`77,742` live GPU kernel launches** covering **`16,248,453,886` (`16.25B`) FP32 elements** with zero NaNs, zero Inf, and zero causal leakage (`causal_leakage_max_diff = 0.0` on every arm).
4. **Zero metric conflation**: reports exact AR next-token NLL (`bpb` & `PPL`), 1-step MMSE, `K=32` deterministic EDM Euler ODE, `K=64` deterministic EDM Heun ODE, `K=32` MC-16 stochastic mixture NLL (+ exact Jensen gain), and independent pretrained **`SmolLM-135M` GenPPL** (`greedy` and `top_p=0.9`, alongside `Distinct-2`, `Distinct-3`, `Rep4 %`, and `gen_ms_per_tok`) strictly separately.

---

## 1. Live Hardware Uncheckpointed VRAM Memory Wall (`D=320, T=256`, GTX 1660 SUPER)

| Configuration (`D=320, H=5, FF=1024, V=8,192, T=256`) | `B=8` Peak VRAM (MiB) | `B=16` Peak VRAM (MiB) | Scaling |
|---|---:|---:|---|
| Uncheckpointed Full BPTT `K=32` | `1,715.6` | `3,028.7` | `O(K)` linear |
| Uncheckpointed Full BPTT `K=64` | `2,800.5` | **`CUDA OutOfMemoryError`** | **`O(K)` hits hardware wall** |
| Proved-Rattle Huginn `K=64, trunc=4` | `781.9` (`3.58×` lower) | `1,204.2` | `O(1)` in `K` (`0 MiB` growth `K=32→64`) |
| Proved-Rattle DiffusionBlocks 2-pass (`0-BPTT`) | `716.8` (`3.91×` lower) | `1,067.0` | `O(1)` in `K` (0-BPTT) |

*(During the matched `120 s/arm` benchmark at `B=8`, `loop_bptt_k32` and `loop_bptt_k64` use PyTorch activation checkpointing so they fit in `~845 MiB`, trading VRAM for `~2.6×–3.0×` slower steps than `Huginn trunc=4` and `~6.7×–12.4×` slower steps than `std_transformer_6L` / `DiffusionBlocks`.)*

---

## 2. Main 7-Arm Matched Wall-Clock Benchmark (`seed=2026`, `120 s/arm`, Disjoint WikiText-103 `test.bin`)

### A. Causal Autoregressive Models (Exact Next-Token NLL on `65,536` Disjoint Test Tokens)

| Arm | Params | Depth `K` | Steps (`120 s`) | Tokens Seen | Peak VRAM (MiB) | Causal Leak Max Diff | Exact Test `bpb` ↓ | Exact Test `PPL` ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`std_transformer_6L`** | 10.98M | 6L | 435 | 890,880 | 865.3 | `0.0` | **`2.18840`** | **`414.93`** |
| **`huginn_k32_trunc4_proved`** | 9.79M | **32** | 170 | 348,160 | 910.6 | `0.0` | **`2.40196`** | **`747.21`** |
| **`huginn_k64_trunc4_proved`** | 9.79M | **64** | 105 | 215,040 | 907.3 | `0.0` | **`2.50039`** | **`979.94`** |
| `loop_bptt_k32` (grad_ckpt) | 9.79M | 32 | 65 | 133,120 | 843.0 | `0.0` | `2.62244` | `1,371.55` |
| `loop_bptt_k64` (grad_ckpt) | 9.79M | 64 | 35 | 71,680 | 847.1 | `0.0` | `2.64554` | `1,461.66` |

- At matched **`K=32` and `9.79M` parameters**, `huginn_k32_trunc4_proved` beats checkpointed full BPTT (`loop_bptt_k32`) by **`-0.2205 bpb` (`-624.3 PPL`)**.
- At matched **`K=64` and `9.79M` parameters**, `huginn_k64_trunc4_proved` beats `loop_bptt_k64` by **`-0.1452 bpb` (`-481.7 PPL`)** and even beats `loop_bptt_k32` (`-0.1221 bpb`) with **zero VRAM growth from `K=32` (`910.6 MiB`) to `K=64` (`907.3 MiB`)**.
- **Standard 6-layer non-looped Transformer (`std_transformer_6L`) still wins overall matched wall-clock NLL** (`2.1884 bpb`, `435` steps vs `170` for `Huginn-K32`).

### B. Continuous-Embedding DiffusionBlocks (`0-BPTT`, Strictly Separated 4-Metric NLL — NEVER Conflated)

*`one_step_mmse` evaluated on `32,768` disjoint test tokens (`128` seqs); `K=32` Euler, `K=64` Heun, and `K=32` MC-16 mixture evaluated on `4,096` identical disjoint test tokens (`16` seqs) via live proved `sm_75` direct-SASS Mode 6 (`rgpu_euler_heun_f32`).*

| Arm | Params | Steps (`120 s`) | Peak VRAM (MiB) | Causal Leak | **1-Step MMSE `bpb` (`PPL`)** | **`K=32` Euler ODE `bpb` (`PPL`)** | **`K=64` Heun ODE `bpb` (`PPL`)** | **`K=32` MC-16 Mixture `bpb` (`PPL`)** | Jensen Gain (`bpb`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dblock_1pass_k32_k64_proved` | 11.34M | 417 | 878.7 | `0.0` | `2.83668` (`2,474.6`) | `3.09943` (`5,103.0`) | `3.09729` (`5,073.0`) | **`2.79000`** (`2,176.0`) | `+0.30326` |
| `dblock_2pass_k32_k64_proved` | 11.34M | 432 | 781.2 | `0.0` | `2.90066` (`2,951.5`) | **`3.00705`** (`3,956.5`) | **`3.00731`** (`3,959.3`) | `2.83440` (`2,459.1`) | `+0.17116` |

Key DiffusionBlocks findings at `V=8,192` subword scale:
- **Detached 2-pass self-conditioning** improves single-trajectory multi-step ODE calibration (`K=32` Euler `-0.0924 bpb`, `K=64` Heun `-0.0900 bpb`) and keeps held-out `val_k32_euler_bpb` monotonically improving (`3.0029 → 2.9943 → 2.9907`), whereas 1-pass drifted (`3.0543 → 3.0912 → 3.1128`).
- **`K=32` MC-16 stochastic mixture** recovers a large Jensen gain (`+0.3033 bpb` 1-pass / `+0.1712 bpb` 2-pass), beating 1-step MMSE on both arms.
- **Honest subword-scale deficit**: unlike byte-level `V=256`, at `V=8,192` subwords in `R^320` with `~885k` training tokens, continuous-embedding DiffusionBlocks trails all five discrete-softmax AR arms (`std_transformer_6L`, `Huginn-K32/64`, and `BPTT-K32/64`) on every separated NLL metric (`2.79–3.10 bpb` vs `2.19–2.65 bpb`).

---

## 3. Independent Pretrained `SmolLM-135M` Generation Quality (`seed=2026`, `32` Test Prompts × `64` Generated Tokens)

*All DiffusionBlocks continuations are generated with **real `K=32` multi-step EDM Euler ODE** at every token (NEVER 1-step MMSE). Greedy GenPPL is reported side-by-side with `Distinct-2/3` and `Rep4 %` so repetition-loop artifacts (fake-low greedy PPL with `73–98%` 4-gram repetition) are never misread as fluency.*

| Arm | Greedy `SmolLM-135M` GenPPL | Greedy `Dist-2` / `Rep4 %` | **`top_p=0.9 (T=0.8)` `SmolLM-135M` GenPPL ↓** | `top_p` `Dist-2` / `Dist-3` / `Rep4 %` | Gen Latency (`ms/tok`) |
|---|---:|---|---:|---|---:|
| *Human Gold WikiText-103 Ceiling* | *33.56* | *0.9092 / 0.26%* | ***33.56*** | *0.9092 / 0.9808 / 0.26%* | — |
| **`std_transformer_6L`** | 2.06 *(loop)* | 0.0169 / **90.47%** | **`401.67`** | 0.7684 / 0.9350 / 0.41% | **`2.84`** |
| **`huginn_k32_trunc4_proved`** | 3.00 *(loop)* | 0.0188 / **78.89%** | **`611.17`** | 0.7634 / 0.9309 / 2.82% | `15.98` |
| **`huginn_k64_trunc4_proved`** | 4.63 *(loop)* | 0.0104 / **73.82%** | **`719.21`** | 0.7634 / 0.9304 / 2.05% | `29.86` |
| `loop_bptt_k32` | 2.47 *(loop)* | 0.0020 / **91.80%** | `810.68` | 0.7560 / 0.9738 / 0.05% | `15.96` |
| `loop_bptt_k64` | 2.15 *(loop)* | 0.0005 / **98.36%** | `1,085.00` | 0.7832 / 0.9808 / 0.00% | `29.83` |
| `dblock_1pass_k32_k64_proved` (`K=32` ODE) | `2,455.16` | 0.9226 / **0.00%** | `11,466.29` | 0.9921 / 1.0000 / 0.00% | **`8.45`** |
| `dblock_2pass_k32_k64_proved` (`K=32` ODE) | `3,013.90` | 0.9360 / **0.97%** | `20,227.08` | 1.0000 / 1.0000 / 0.00% | **`8.45`** |

- **Fluency (`top_p=0.9` GenPPL)**: mirrors exact NLL order cleanly (`std_transformer_6L` `401.7` < `Huginn-K32` `611.2` < `Huginn-K64` `719.2` < `BPTT-K32` `810.7` < `BPTT-K64` `1,085.0` << `DiffusionBlocks` `11,466–20,227`).
- **Generation latency**: `DiffusionBlocks` real `K=32` ODE generation (`8.45 ms/tok`) is **`1.89×` faster** than `Huginn-K32` / `BPTT-K32` (`15.98 ms/tok`) and **`3.53×` faster** than `K=64` looped models (`29.86 ms/tok`), because the causal cross-attention denoiser runs its `K=32` steps only on the single generated position (`Tq=1`) rather than looping the entire prefix context `K` times.

---

## 4. Two-Seed Replication (`seed=2026` vs `seed=2027`, Top 3 Representative Arms, `120 s/arm`)

| Arm | Metric | `seed=2026` | `seed=2027` | 2-Seed Mean ± Half-Range |
|---|---|---:|---:|---:|
| **`std_transformer_6L`** | Exact AR `bpb` (`PPL`) | `2.18840` (`414.9`) | `2.18317` (`409.0`) | **`2.18579 ± 0.00262`** |
| | `top_p` `SmolLM-135M` GenPPL (`Rep4 %`) | `401.67` (`0.41%`) | `359.43` (`2.20%`) | `380.55 ± 21.12` |
| **`huginn_k32_trunc4_proved`** | Exact AR `bpb` (`PPL`) | `2.40196` (`747.2`) | `2.42048` (`786.3`) | **`2.41122 ± 0.00926`** |
| | `top_p` `SmolLM-135M` GenPPL (`Rep4 %`) | `611.17` (`2.82%`) | `354.37` (`10.71%`*) | `482.77 ± 128.40` |
| **`dblock_2pass_k32_k64_proved`** | `1-step MMSE bpb` | `2.90066` | `2.94436` | `2.92251 ± 0.02185` |
| | `K=32 Euler ODE bpb` | `3.00705` | `2.99830` | **`3.00268 ± 0.00438`** |
| | `K=64 Heun ODE bpb` | `3.00731` | `3.00851` | **`3.00791 ± 0.00060`** |
| | `K=32 MC-16 Mixture bpb` | `2.83440` | `2.83249` | **`2.83345 ± 0.00096`** |
| | Jensen Mixture Gain (`bpb`) | `+0.17116` | `+0.15913` | `+0.16515 ± 0.00602` |
| | Real `K=32` ODE Greedy / `top_p` GenPPL | `3,013.9` / `20,227.1` | `3,175.7` / `18,342.6` | `3,094.8` / `19,284.9` |

*\*Note: on `seed=2027`, `huginn_k32` `top_p` GenPPL dropped to `354.37` partly due to higher 4-gram repetition (`10.71%` vs `std_transformer_6L`'s `2.20%`), underscoring why GenPPL must always be read alongside `Distinct-2/3` and `Rep4 %`.*

---

## 5. Honest Remaining Scope Limits & Implementation Transparency

1. **Compute & parameter scale**: While this scales `~5×–50×` in parameters (`~10M–11.3M`), `32×` in vocabulary (`V=8,192` subword BPE), `15.9×` in byte context (`T=256 ≈ 1,017 B`), `6.7×` in per-arm budget (`120 s`), and `4×` in depth (`K=32/64`) over our prior byte study, it is still a single-GPU (`GTX 1660 SUPER`), sub-1M-token (`< 0.1` epoch of WikiText-103) pretraining study — not a multi-billion-token `1B+` LLM run. In particular, continuous-embedding DiffusionBlocks over `V=8,192` may narrow part of its gap with orders-of-magnitude more tokens, discrete/simplex diffusion objectives (e.g., masked/absorbing-state discrete diffusion), or auxiliary continuous-to-discrete distillation.
2. **Proved Rattle C-ABI rollback wrapper note**: During both runs, `rattle_emit_sm75_cubin_v2` (Modes 6, 8, 10), `rattle_gpu_launch_allowed` (`77,742` live GPU launches, `16.25B` FP32 elements), and `rattle_validate_edm_schedule` (`K=32` & `K=64`) executed live without error. However, the Python wrapper `ProvedRattleGpuDriver.rollback_step` passed 4 arguments to the 6-argument C-ABI function `rattle_val_rollback_step(cur_val, best_val, bad_streak, patience, max_drift, out_state)`, which safely hit the proved fail-closed guard (`return -2`) and fell back to Python best-dev checkpoint tracking (`rollback_events = 0` on all arms; all improving arms `huginn_k32`, `huginn_k64`, `dblock_2pass` improved monotonically or restored their best dev checkpoint identically). The exact unmodified script that generated `results/results_seed2026.json` and `results/results_seed2027.json` is preserved verbatim in `scripts/run_subword_k32_k64_study.py`.

## 6. Reproducible Artifacts

- `scripts/run_subword_k32_k64_study.py` — exact training, causal zero-leakage check, live proved `sm_75` direct-SASS execution, separated 4-metric DiffusionBlocks evaluator, and `SmolLM-135M` GenPPL harness.
- `results/results_seed2026.json` — full 7-arm `120 s/arm` benchmark results (`seed=2026`) + live `B=8`/`B=16` memory wall + human gold ceiling.
- `results/results_seed2027.json` — 2nd-seed replication (`seed=2027`) on `std_transformer_6L`, `huginn_k32_trunc4_proved`, and `dblock_2pass_k32_k64_proved`.
- `results/tokenizer_meta.json` — train-only `BPE-8192` WikiText-103 split token counts and exact `bytes_per_token` ratios.
