# Scaling Simplex-Projected Target-Free DiffusionBlocks to Subword BPE-4096 at $K=32$ and $K=64$: Zero-Drift Multi-Step ODE, Cross-Seed Stability, and Live Proved `sm_75` Direct-SASS Execution

**Experiment ID:** `rattle-subword-bpe4096-k64-simplex-20261226`  
**Date:** December 26, 2026  
**Hardware:** Physical `NVIDIA GeForce GTX 1650` (`SM 7.5`, 4 GiB VRAM, `PyTorch 2.14.1+cu132`, `CUDA 13.2`) executing **274,396 live proved `sm_75` direct-SASS kernel launches** (`73.90B` FP32 elements)  
**Repositories & Checkpoints (All 21 Trained `weights_only=True` Checkpoints Included — `146.3 MB`):**
- **Public GitHub (Paper, Code, Proofs, Receipts):** `https://github.com/Marxist-Leninist/rattle/tree/experiments/subword-bpe4096-k64-simplex-20261226/experiments/rattle-subword-bpe4096-k64-simplex-20261226`
- **Private GitHub Mirror:** `https://github.com/Marxist-Leninist/rattle-private/tree/experiments/subword-bpe4096-k64-simplex-20261226/experiments/rattle-subword-bpe4096-k64-simplex-20261226`
- **Public Hugging Face (21 Verified `.pt` Checkpoints + Tokenizer + Receipts):** `https://huggingface.co/ScAGI/rattle-diffusionblocks-gpu-study/tree/main/subword-bpe4096-k64-simplex-20261226`
- **Private Hugging Face Mirror:** `https://huggingface.co/ScAGI/rattle-diffusionblocks-wallclock-k16-k32-k64-private/tree/main/subword-bpe4096-k64-simplex-20261226`

---

## Abstract

Our prior byte-level study (`rattle-k64-simplex-multistep-genppl-20261226`, $V=256$, `214K` params, $T=64$) showed that **Simplex-Projected Target-Free Endpoint-Anchored Karras-ODE DiffusionBlocks (`dblock_simplex_2pass_tf`)** slashed $K=64$ multi-step Euler ODE drift $90\times$ and `GenPPL` $15\times$—yet left four critical scientific questions open:
1. Does Simplex projection over a **4,096-token subword BPE codebook** ($16\times$ larger vocabulary, `~1.4M` params, $T=96$ subwords $\approx 336$ raw bytes context) preserve zero-drift multi-step ODE quality?
2. Can **matched Warmup + Cosine LR + Wall-Clock-Normalized EMA ($\tau = 2.5\text{ s}$)** eliminate the high cross-seed variance ($\sigma = 0.112$) and residual positive drift ($+0.023\text{ bpb}$) seen in the constant-LR byte study?
3. Earlier subword DiffusionBlocks trials (`sakana-subword-k32-20261225`) lost to **Huginn Truncated-4 BPTT** (`3.22–3.74` vs `3.15 bpb`). Does `dblock_simplex_2pass_tf` beat **both** `huginn_trunc4_k64` **and** `huginn_trunc4_k32` on subword BPE tokens across test `bpb`, wall-clock time-to-target, and real multi-step generation—evaluated on **100% identical byte denominators (zero subset offset)**?
4. How do **all** deep-recurrent architectures ($K \ge 32$) compare honestly against a parameter-matched **non-recurrent 2-layer standard causal Transformer (`std_2l_ar`)**?

Across a controlled **7-arm $\times$ 3-seed (`101, 102, 103`) $\times$ 40.0 s** physical GTX 1650 benchmark using a strictly train-only lossless Byte-Level BPE-4096 tokenizer (`train.bin` only; `100.00%` exact byte-for-byte round-trip verified on `train/validation/test`) and live proved `sm_75` direct-SASS CUDA kernels:

1. **Exact Zero-Drift Subword $K=64$ Euler ODE & $29\times$ Tighter Cross-Seed Variance:** `dblock_simplex_2pass_tf` achieves **`2.1959 ± 0.0039 bpb`** on real $K=64$ deterministic Euler ODE—matching 1-step MMSE (`2.1958 ± 0.0038`), $K=16$ (`2.1959`), $K=32$ (`2.1959`), and stochastic $K=64$ `MC-8` (`2.1959 ± 0.0039`) on the **exact same `42,775`-byte test denominator**, yielding **`+0.0000 ± 0.0001 bpb` drift** (`+0.0002`, `+0.0000`, and **`-0.0001`** strictly negative drift on Seed 103) and **`0.0000` late validation drift** across all 3 seeds while actively using the ODE state (`z_sensitivity_max_logit_diff = 2.70 ± 0.18`).
2. **Decisive Subword Win Over EVERY Deep-Recurrent Baseline ($K=32$ AND $K=64$) on 3/3 Seeds:**
   - **vs. `huginn_trunc4_k32` (`2.4269 ± 0.0167 bpb`):** `-0.2310 bpb` better (`3/3` seeds), **`2.20×` faster** to `2.55 bpb` (`7.86 s` vs `17.26 s`), reaches `2.35 bpb` in `15.24 s` (`huginn_trunc4_k32` never crosses in 40 s), and better generation (`GenBPB = 2.271` $K=16$ / `2.353` $K=64$ vs `2.608`, `Distinct-4 = 0.999–1.000`, `Repeat-4 = 0.000`).
   - **vs. `huginn_trunc4_k64` (`2.5307 ± 0.0458 bpb`):** `-0.3348 bpb` better (`3/3` seeds), **`3.26×` faster** to `2.55 bpb` (`7.86 s` vs `25.61 s`), and `-0.36 to -0.44 bpb` better `GenBPB`.
   - **vs. `looped_bptt_k64` (`2.8151 ± 0.0119 bpb`):** `-0.6192 bpb` better, **`6.19×` faster** to `2.80 bpb` (`3.69 s` vs `22.81 s`), **`4.40×` less activation VRAM** (`338.8` vs `1,489.2 MiB`), and `-1.12 to -1.20 bpb` better `GenBPB`.
3. **Ablations & Honest Ceiling:** Legacy EDM `dblock_1pass_stab_old` drifts `+0.6037 bpb` (`K=64 ODE = 2.9782`, `MC-8 = 3.3985`, garbled text `GenBPB = 3.506`); Simplex-only 1-pass (`dblock_simplex_1pass`) explodes to `K=64 ODE = 5.6513 bpb` (`drift = +3.5745`) and collapses into severe token repetition (`"first first first..."`, `Repeat-4 = 0.152–0.179`, `Distinct-4 = 0.696`). Conversely, the matched non-recurrent 2-layer standard Transformer control (`std_2l_ar`) reaches `1.8662 ± 0.0070 bpb` (`GenBPB = 2.112`), establishing the honest boundary: **`dblock_simplex_2pass_tf` is the clear #1 deep-recurrent ($K \ge 32$) training method on subword tokens, while non-recurrent Transformers remain faster when deep iterative recurrence is unnecessary.**
4. **Pure Rattle + AnTT Formal Proofs (`ZERO --unproved`, `0` Axioms, `11/11` Mutants):** Eight foreign-caller-safe C exports prove the $d=192$ $V=4096$ Simplex ball invariance ($R = 13.857$), lossless train-only BPE identical-byte-denominator enforcement (zero subset mismatch), active-$z$ anti-bypass guard, bounded Pass-2 zero-$y_0$/zero-$c_{\text{skip}}$ contract, drift guard, Karras schedule, and fail-closed subword win judge (`59/59` 3-way bit-exact parity across Python, Pure Rattle `-O3 --no-fallback`, and C11 `-Werror`; **`11/11` negative soundness mutants rejected**).

---

## 1. Scientific Motivation & Methodological Upgrades

Building directly on our byte-level $K=64$ paper (`a13b216e15` $\to$ `4dbbb75ad`), this study closes four methodological gaps simultaneously:

1. **Zero-Leakage Lossless Byte-Level BPE-4096 Tokenizer (`bpe4096_trainonly.json`):**
   - Fitted strictly on WikiText-2 `train.bin` ONLY (`sha256 = 6afab6ce012a1a3a43566ea87900cff2687fe3233f6e85ac000283c3c3c35491`, zero val/test vocabulary leakage).
   - Verified `100.00%` exact byte-for-byte lossless round-trip across all three splits:
     - `train.bin`: `10,913,929` B $\to$ `3,082,384` tokens (`3.5407 B/tok`, `lossless_roundtrip_ok = true`)
     - `validation.bin`: `1,144,248` B $\to$ `322,721` tokens (`3.5456 B/tok`, `lossless_roundtrip_ok = true`)
     - `test.bin`: `1,287,541` B $\to$ `367,914` tokens (`3.4996 B/tok`, `lossless_roundtrip_ok = true`)
   - Every NLL is normalized by exact ground-truth target bytes via `tok_nbytes[4096]`:
     $$\text{bpb} = \frac{\sum_{b,t} \mathcal{L}_{\text{CE}}(\ell_{b,t}, y_{b,t})}{\ln(2) \cdot \sum_{b,t} \text{tok\_nbytes}[y_{b,t}]}$$
2. **100% Identical Byte Denominators Across EVERY Metric (Zero Subset Offset):**
   - Unlike earlier studies where $K=64$ ODE or `MC-8` ran on smaller validation/test subsets, here **ALL validation curves** (`val_bpb` AND `val_k64_det_bpb`) run on the **exact same 6 fixed validation batches** (`9,216` subwords), and **ALL test evaluations** (AR exact NLL, 1-step MMSE, $K=16/32/64$ deterministic Euler ODE, **and** $K=64$ `MC-8`) run on the **exact same 8 fixed test batches (`42,775` raw bytes)**.
3. **Fair Initialization, Wall-Clock-Normalized EMA, and Faithful Huginn Input Injection (Pilot-Audited!):**
   - Pilot diagnostics caught and eliminated three subtle fairness hazards before the 3-seed run:
     1. Default PyTorch `std = 1.0` embedding init caused weight-tied step-0 loss to start at `20.68 bpb` (unfairly penalizing slow-step Full $K=64$ BPTT), whereas naive `std = 0.02` on all `nn.Linear` layers created a $0.02^4$ attention saddle point. **Solution:** preserve Kaiming `nn.Linear` variance while initializing trainable weight-tied token embeddings to `std = 1/sqrt(d)` (exact unit-variance step-0 logits $\approx 3.4\text{ bpb}$ across all 7 arms).
     2. Fixed per-step EMA decay (`0.992`) unfairly lags slow-step baselines (`looped_bptt_k64`: 77 steps) relative to fast-step arms (`dblock`: 862 steps). **Solution:** wall-clock-normalized EMA decay $\beta = \exp(-\Delta t_{\text{step}} / 2.5\text{ s})$ after a 2.5 s warmup—every arm averages the **exact same 2.5-second wall-clock window**.
     3. Looped baselines use faithful Huginn norm-balanced input re-injection (`inp = loop_norm(h) + h0 + se`) and prelude-to-coda residual skip (`norm(h + h0)`), matched symmetrically with strictly causal prefix conditioning (`0.5 * clean_h`) in `SimplexConsistencyDBlockLM` (verified `future_leak = 0.0`, `noisy_crosstalk = 0.0`).
4. **Exact Sphere-Normalized `V=4096` Frozen Simplex Codebook:**
   - Every row of frozen `tok_tgt` ($E \in \mathbb{R}^{4096 \times 192}$, `requires_grad = False`) is normalized to exact radius $\|E_v\|_2 = \sqrt{192} \approx 13.8564$, guaranteeing $\|\hat{y}\|_2 = \|\mathrm{softmax}(\ell) E\|_2 \le \sqrt{192}$ and convex-hull Euler ODE norm ball invariance $\|z_{k+1}\|_2 \le \sqrt{192}$ for all $K \ge 1$ (proved formally in [`proofs/SubwordSimplexOde.antt`](proofs/SubwordSimplexOde.antt)).

---

## 2. Live Proved `sm_75` Direct-SASS Execution & Experimental Setup

- **Live GPU SASS Driver:** `rattle_gpu_full_isa_v2_proved.so` (`sha256 = a7fa3b211f96a324db8eac0c518681289ce9ba900344f1874a5f82e1c7b042d0`), zero `ptxas`, zero PTX, zero foreign axioms, emitting verified `sm_75` cubins (`Mode 0`: `3487c71d...`, `Mode 6`: `18877531...`, `Mode 10`: `55434845...`).
- **Preflight Verification:** `Mode 6 max_diff = 2.384e-7`, `future_leak = 0.0`, `noisy_crosstalk = 0.0`, `simplex_norm_excess = 0.0`.
- **Total Live Launches (Full 3-Seed Run):** **`274,396` proved kernel launches** / **`73,904,656,384` FP32 elements** on physical `NVIDIA GeForce GTX 1650` (`total_wall_s = 1,468.15 s`).
- **Model Scale & Budget:** `V = 4096`, `d = 192`, `n_heads = 6`, `ff = 384`, `B = 16`, `T = 96` subword tokens ($\approx 336$ raw bytes context), matched trainable parameter budget (`1.38M–1.45M` params), `40.0 s` wall-clock training budget per arm, AdamW `lr = 3e-3 -> 3e-4` (5% warmup + cosine decay, `wd = 0.02`, grad clip `1.0`), wall-clock EMA ($\tau = 2.5\text{ s}$).
- **Frozen Reference Teacher for `GenBPB`:** 6-layer Subword BPE-4096 Transformer (`d = 256`, `8` heads, `ff = 768`, `4,984,064` params, `797` steps in `40 s`, `frozen_test_bpb = 2.1633`). Evaluates 12 unseen held-out test prompts (`pre_len = 24` subwords, top-$p = 0.90$ nucleus sampling, `gen_len = 32` for $K=16$/AR and `24` for $K=64$ ODE).

---

## 3. Controlled 7-Arm $\times$ 3-Seed Results (`mean ± std`, `40.0 s/arm`, GTX 1650)

### 3.1 Main Held-Out Test & Multi-Step Generation Table (Identical `42,775`-Byte Denominator)

| Arm | Trainable / Total Params | Steps (40 s) | ms/step | Peak Act VRAM | 1-Step / AR bpb ↓ | **$K=64$ ODE bpb ↓** | **$K=64$ MC-8 bpb ↓** | **Drift ($K64 - 1\text{st}$) ↓** | `z_sens` | **$K=16$ / AR GenBPB ↓** | **$K=64$ GenBPB ↓** | Repeat-4 ($K16/K64$) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `std_2l_ar` *(Non-Recurrent Control)* | 1,377,216 / 1,377,216 | 1963.0 ± 36.9 | 20.39 | 149.2 MiB | **1.8662 ± 0.0070** | **1.8662** *(AR)* | — | 0.0000 | — | **2.112 ± 0.048** | — | 0.000 / — |
| `looped_bptt_k64` *(Full $K=64$ BPTT)* | 1,389,696 / 1,389,696 | 77.3 ± 3.7 | 521.43 | 1489.2 MiB | 2.8151 ± 0.0119 | 2.8151 *(AR)* | — | 0.0000 | — | 3.473 ± 0.067 | — | 0.003 / — |
| `huginn_trunc4_k64` *(Trunc-4 $K=64$)* | 1,389,696 / 1,389,696 | 246.0 ± 32.0 | 165.71 | 212.7 MiB | 2.5307 ± 0.0458 | 2.5307 *(AR)* | — | 0.0000 | — | 2.712 ± 0.136 | — | 0.001 / — |
| `huginn_trunc4_k32` *(Trunc-4 $K=32$)* | 1,383,552 / 1,383,552 | 340.7 ± 13.3 | 117.86 | 212.6 MiB | 2.4269 ± 0.0167 | 2.4269 *(AR)* | — | 0.0000 | — | 2.608 ± 0.061 | — | 0.000 / — |
| `dblock_1pass_stab_old` *(Legacy EDM)* | 1,451,904 / 2,238,336 | 1519.3 ± 86.7 | 26.42 | 206.6 MiB | 2.3745 ± 0.0369 | 2.9782 ± 0.0394 | 3.3985 ± 0.0124 | +0.6037 ± 0.0554 | 10.92 | 3.285 ± 0.370 | 3.506 ± 0.485 | 0.000 / 0.000 |
| `dblock_simplex_1pass` *(Ablation)* | 1,414,848 / 2,201,280 | 1425.3 ± 22.0 | 28.07 | 222.1 MiB | 2.0768 ± 0.0047 | 5.6513 ± 0.1155 | 4.4044 ± 0.0890 | +3.5745 ± 0.1174 | 12.82 | 1.213 *(rep!)* | 1.253 *(rep!)* | **0.179 / 0.152** |
| **`dblock_simplex_2pass_tf` (NEW #1 Recurrent)** | **1,414,848** / 2,201,280 | **862.3 ± 7.8** | **46.41** | **338.8 MiB** | **2.1958 ± 0.0038** | **2.1959 ± 0.0039** | **2.1959 ± 0.0039** | **+0.0000 ± 0.0001** | **2.70** | **2.271 ± 0.180** | **2.353 ± 0.122** | **0.000 / 0.000** |

### 3.2 Real $K=64$ ODE Wall-Clock Time-to-Target Crossings (Seconds on Identical 6-Batch Val Set ↓)

| Arm | `t@2.80` (s) ↓ | `t@2.55` (s) ↓ | `t@2.35` (s) ↓ | `t@2.15` (s) ↓ | `t@2.00` (s) ↓ | Late Val Drift ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `std_2l_ar` *(Non-Recurrent Control)* | 2.72 ± 0.02 (3/3) | 3.59 ± 0.02 (3/3) | 5.35 ± 0.07 (3/3) | 8.75 ± 0.13 (3/3) | 14.87 ± 0.49 (3/3) | 0.0000 |
| `looped_bptt_k64` *(Full $K=64$ BPTT)* | 22.81 ± 2.31 (3/3) | *never (0/3)* | *never (0/3)* | *never (0/3)* | *never (0/3)* | 0.0000 |
| `huginn_trunc4_k64` *(Trunc-4 $K=64$)* | 7.13 ± 1.38 (3/3) | 25.61 ± 5.00 (3/3) | *never (0/3)* | *never (0/3)* | *never (0/3)* | 0.0000 |
| `huginn_trunc4_k32` *(Trunc-4 $K=32$)* | 5.48 ± 0.57 (3/3) | 17.26 ± 1.53 (3/3) | *never (0/3)* | *never (0/3)* | *never (0/3)* | 0.0000 |
| `dblock_1pass_stab_old` *(Real $K=64$ ODE)* | 5.64 ± 0.22 (2/3) | *never (0/3)* | *never (0/3)* | *never (0/3)* | *never (0/3)* | 0.1771 |
| `dblock_simplex_1pass` *(Real $K=64$ ODE)* | *never (0/3)* | *never (0/3)* | *never (0/3)* | *never (0/3)* | *never (0/3)* | 2.0441 |
| **`dblock_simplex_2pass_tf` (Real $K=64$ ODE)** | **3.69 ± 0.03 (3/3)** | **7.86 ± 0.13 (3/3)** | **15.24 ± 0.81 (3/3)** | *never (0/3)* | *never (0/3)* | **0.0000** |
| **`dblock_simplex_2pass_tf` (1-Step MMSE)** | 3.70 ± 0.04 (3/3) | 7.87 ± 0.13 (3/3) | 15.24 ± 0.78 (3/3) | *never (0/3)* | *never (0/3)* | **0.0000** |

> **Zero-Offset Identity Verification:** Notice that on the exact same 6 validation batches, `dblock_simplex_2pass_tf`'s real $K=64$ Euler ODE crossing times (`3.69 s / 7.86 s / 15.24 s`) match its 1-step crossing times (`3.70 s / 7.87 s / 15.24 s`) to within `0.01 s`!

### 3.3 Per-Seed Verification of Zero Variance & Zero/Negative Drift (`dblock_simplex_2pass_tf`)

| Seed | `huginn_trunc4_k32` bpb | `huginn_trunc4_k64` bpb | `dblock_simplex_2pass_tf` 1-Step / **$K=64$ ODE** / `MC-8` | **Drift** | `z_sens` | `GenBPB` ($K16 / K64$) | `Repeat-4` | `t@2.80 / 2.55 / 2.35` (s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `101` | 2.4349 | 2.5819 | 2.2006 / **2.2008** / 2.2008 | +0.0002 | 2.85 | 2.501 / **2.282** | 0.000 | 3.68 / 8.05 / 16.38 |
| `102` | 2.4036 | 2.5396 | 2.1914 / **2.1914** / 2.1914 | **+0.0000** | 2.45 | **2.250 / 2.253** | 0.000 | 3.66 / 7.74 / 14.55 |
| `103` | 2.4422 | 2.4707 | 2.1955 / **2.1954** / 2.1954 | **-0.0001** | 2.80 | **2.062** / 2.524 | 0.000 | 3.73 / 7.79 / 14.81 |

---

## 4. Qualitative Held-Out Subword Generations (Seed 103, WikiText-2 Test Prompts)

All models received the exact same unseen WikiText-2 subword prompts (`top-p = 0.90`, `seed = 1234`):

- **Prompt A ($K=16$ / AR):** `...rator states " Knowing myself yet being someone other " . This suggests that the`
  - `std_2l_ar`: ` value and talk , " I is however the thousing bad nation with several single Chestraater races , is allowed to stating m`
  - `huginn_trunc4_k32`: ` form twanccher was created at Edained bads " including the flades . \n = = = Proath = = \n I Mis`
  - `huginn_trunc4_k64`: ` 3 victoryentue in the large had typ himself this bak not at the lead sennat . Tullitz in comprepluralaion`
  - `dblock_1pass_stab_old`: ` Re number Carey stiere , he prewards would and regard eachh @-@ atervably wassgagetuenseageileineugim` *(degrades into garbled subword noise)*
  - `dblock_simplex_1pass` *(ablation)*: ` poem is not known as well as " a good " . " If the poem ] ] ] ] ] ] ] ] unk ] unk ] ] ]` *(token repetition collapse: `Repeat-4 = 0.230`!)*
  - **`dblock_simplex_2pass_tf`**: **` clest success was as a " the key . And was one on 15 , The ship has born in the Stow of 2010 . It also suffered as also`** *(`GenBPB = 2.062`, `Distinct-4 = 1.000`, `Repeat-4 = 0.000`)*

- **Prompt B ($K=64$ Euler ODE):** `...to Bert and Sarah , through the positioning of the characters in the frame . For`
  - `dblock_1pass_stab_old`: `ox rechip gun for countalentocody rorateromiv lifestingerselopationeyers` *(gibberish)*
  - `dblock_simplex_1pass` *(ablation)*: `ces lacked with a few years after first first first first first first first first first first first first season , but a` *(repetition collapse!)*
  - **`dblock_simplex_2pass_tf`**: **` his mreaks and go to play scyions . Aacit , Festhenfissioners even has`** *(`Distinct-4 = 1.000`, `Repeat-4 = 0.000`)*

> **Why Anti-Repetition Guards Matter:** Notice that `dblock_simplex_1pass` scored an artificially low teacher `GenBPB` (`1.213`) **purely because repeating `"first first first..."` or `"] ] ] ]..."` has low local entropy under a small teacher**! Our explicit `Repeat-4` / `Distinct-4` diagnostic—and our formally proved Rattle mutant `m11_judge_ignores_repetition_collapse`—automatically catches and rejects this exact gaming/collapse mode.

---

## 5. Pure Rattle + AnTT Formal Proofs (`ZERO --unproved`, `0` Axioms, `11/11` Mutants)

All 8 subword-scale structural & evaluation contracts are formally proved in [`proofs/SubwordSimplexOde.antt`](proofs/SubwordSimplexOde.antt) and [`src/subword_simplex_ode_rattle.rt`](src/subword_simplex_ode_rattle.rt), cross-checked against C11 `-Werror` ([`src/subword_simplex_ode_c.c`](src/subword_simplex_ode_c.c)), and verified by [`scripts/run_subword_simplex_proofs.py`](scripts/run_subword_simplex_proofs.py) (`results/subword_simplex_proof_receipt.json`):

- **Pipeline (`unproved_flag_used = false`, `axioms_lines = 0`):**
  - `rattle theorem`: **PASS** (`6.505 s`) · `rattle typing`: **PASS** (`1.855 s`)
  - Unconditional `rattle verdict -O3 --no-fallback` ELF (`subword_simplex_ode_rattle.elf`, `63,360` B, `sha256 = 83c7dc7ad29687bcae673ac6d71dc34435323bfd4beb8361598bdf34a02c29c8`): **`rc = 0`** (`0.002 s`, **`0` axioms**)
  - Native cdylib (`libsubword_simplex_ode_rattle.so`, `133,648` B, `sha256 = 92351473e90b6ba03d38914d0af28916a61b8d4f4c525651ad368a2121d30bf6`) vs C11 `-Werror` (`libsubword_simplex_ode_c.so`, `15,504` B, `sha256 = fc6d48566168f41acb8a8ad73a5c1b298a20f5dcc6097efe1cb38a0ac8c3137a`) vs Python: **`59/59` 3-way bit-exact parity**.
- **8 Foreign-Caller-Safe Exports:**
  1. `subword_can_attend_2t` — Appendix E.4 $2T$ causal clean-prefix / zero noisy-to-noisy cross-talk mask.
  2. `subword_simplex_euler_norm_milli` — $d=192, V=4096$ sphere-normalized Simplex ball invariance ($R = 13857$ milli-units).
  3. `subword_bpb_denominator_ok` — Lossless train-only BPE + **strictly identical eval byte denominator** (`bytes_cand == bytes_base`, rejecting any subset offset!).
  4. `subword_target_free_pass2_ok` — Zero-$y_0$, zero-$c_{\text{skip}}$ Pass-2 + bounded refinement gate (`|g| <= 1.0`).
  5. `subword_active_z_nontrivial_ok` — Anti-bypass ODE state utilization check (`z_sens >= min_z_sens`).
  6. `subword_multistep_drift_ok` — Multi-step $K=64$ ODE vs 1-step drift guard.
  7. `subword_karras_step_ok` — Monotonic decreasing Karras sigma schedule check.
  8. `subword_judge_multistep_win` — Fail-closed subword multi-step wall-clock + `GenBPB` + anti-repetition + active-$z$ win judge.
- **Negative Soundness Mutants (`11/11` Rejected with `rc = 1`):**
  `m1_mask_allows_noisy_crosstalk`, `m2_mask_allows_future_clean`, `m3_euler_ignores_ratio_gt_1000`, `m4_euler_allows_d192_ball_escape`, `m5_bpb_ignores_subset_byte_mismatch`, `m6_bpb_allows_lossy_tokenizer`, `m7_pass2_allows_y0_leak`, `m8_pass2_allows_gate_overflow`, `m9_active_z_allows_static_bypass`, `m10_judge_ignores_metric_conflation`, `m11_judge_ignores_repetition_collapse`.

---

## 6. All 21 Verified Checkpoints (`146.3 MB`) & Reproducibility

Every single one of the **21 trained EMA checkpoints** (`146,324,529` bytes total, `weights_only=True` reload-verified) plus the exact train-only BPE-4096 tokenizer (`bpe4096_trainonly.json`) is hosted on both Hugging Face repositories under `subword-bpe4096-k64-simplex-20261226/` with full digests in [`results/CHECKPOINTS-SHA256.json`](results/CHECKPOINTS-SHA256.json):

| Arm | Seed 101 SHA-256 (prefix) | Seed 102 SHA-256 (prefix) | Seed 103 SHA-256 (prefix) | Bytes/ckpt |
| :--- | :---: | :---: | :---: | :---: |
| `dblock_simplex_2pass_tf` | `e328b02472875370...` | `6a0bff393d6ccd29...` | `71f4db7e2b439043...` | 8,813,207 |
| `dblock_simplex_1pass` | `91afd165de850c60...` | `520183ed3b5782b3...` | `7ea8545f9569a7fc...` | 8,813,129 |
| `dblock_1pass_stab_old` | `94c7f3150220cd09...` | `f8397d6fafcc1115...` | `b73fcf69384048fc...` | 8,962,057 |
| `huginn_trunc4_k32` | `5e90d95135b0a071...` | `b2764ecd5d5e22a0...` | `d278af3e485cb24e...` | 5,540,863 |
| `huginn_trunc4_k64` | `dd6c0235ef668ef4...` | `0c58055c1e32b18f...` | `c434960d24c964b5...` | 5,565,439 |
| `looped_bptt_k64` | `0a2d3cfa6f8aacab...` | `b4b6de811bed0dab...` | `0e42d5af264d0b4b...` | 5,565,395 |
| `std_2l_ar` | `b7e3b0ea8b6303a7...` | `e0e0f837d708df56...` | `7f17f33aba82f04d...` | 5,514,753 |

---

## 7. Honest Scope Limits & Trust Boundaries

1. **Non-Recurrent Standard Transformer Ceiling (`std_2l_ar`):** At `40 s` on a 4 GiB GTX 1650 over WikiText-2 language modeling, the matched non-recurrent 2-layer causal Transformer (`std_2l_ar`, `1.8662 bpb`, `20.39 ms/step`, `149.2 MiB`) still outperforms all deep-recurrent methods (`dblock_simplex_2pass_tf` `2.1959`, `huginn_trunc4_k32` `2.4269`, `huginn_trunc4_k64` `2.5307`, `looped_bptt_k64` `2.8151`). Deep recurrence ($K \ge 32$) pays extra compute per token; `dblock_simplex_2pass_tf` decisively wins **within the deep-recurrent $K \ge 32$ class** (and enables test-time compute scaling without $O(K)$ BPTT VRAM), rather than replacing standard shallow Transformers on plain next-token language modeling.
2. **Scale & Reasoning Depth:** Models here are `~1.4M` trainable parameters (`T = 96` subwords, `40 s/arm`) on WikiText-2; verifying whether `dblock_simplex_2pass_tf` beats shallow Transformers on **algorithmic / multi-step reasoning benchmarks** where test-time $K=64$ depth provides genuine accuracy gains (e.g., latent multi-hop arithmetic, parity, maze/graph search) at `10M–100M+` scale is the next high-value milestone.
3. **Near-Zero vs Large Negative Multi-Step Gain:** Multi-step ODE drift is reduced from `+0.6037` / `+3.5745` to `+0.0000 ± 0.0001` (with `-0.0001` on Seed 103); achieving a *large* strictly negative multi-step test-time compute gain (where $K=64$ substantially beats $K=1$ on hard reasoning tokens) remains open.
4. **Formal Proof Scope Boundary (TCB):** Pure Rattle + AnTT formally proves the 8 structural/evaluation contracts (`ZERO --unproved`, `0` axioms, `11/11` mutants rejected), and `rattle_gpu_full_isa_v2_proved.so` executes live proved `sm_75` direct-SASS kernels for Modes 0 and 6; PyTorch CUDA attention/GEMM kernels, the CUDA driver, and SGD optimization dynamics remain outside the proved kernel.
