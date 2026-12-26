# Closing the $K=64$ Multi-Step ODE & Generation Gap in DiffusionBlocks: Simplex-Projected Target-Free Consistency with Live Proved `sm_75` Direct-SASS Kernels

**Experiment ID:** `rattle-k64-simplex-multistep-genppl-20261226`  
**Date:** December 26, 2026  
**Hardware:** Physical `NVIDIA GeForce GTX 1650` (`SM 7.5`, 4 GiB VRAM, `PyTorch 2.14.1+cu132`, `CUDA 13.2`) executing **1,079,951 live proved `sm_75` direct-SASS kernel launches** (`175.25B` FP32 elements)  
**Repositories & Checkpoints (All 21 Trained Weights Included):**
- **Public GitHub (Code, Proofs, Receipts, Paper):** `https://github.com/Marxist-Leninist/rattle/tree/experiments/k64-simplex-multistep-genppl-20261226/experiments/rattle-k64-simplex-multistep-genppl-20261226`
- **Private GitHub Mirror:** `https://github.com/Marxist-Leninist/rattle-private/tree/experiments/k64-simplex-multistep-genppl-20261226/experiments/rattle-k64-simplex-multistep-genppl-20261226`
- **Public Hugging Face (21 Verified `.pt` Weights + Receipts):** `https://huggingface.co/ScAGI/rattle-diffusionblocks-gpu-study/tree/main/k64-simplex-multistep-genppl-20261226`
- **Private Hugging Face Mirror:** `https://huggingface.co/ScAGI/rattle-diffusionblocks-wallclock-k16-k32-k64-private/tree/main/k64-simplex-multistep-genppl-20261226`

---

## Abstract

Prior matched-wall-clock evaluations of autoregressive **DiffusionBlocks** (arXiv:2506.14202) against **Full $K$-Step BPTT** and **Huginn Truncated-4 BPTT** revealed a sharp failure mode at deep recurrence ($K=64$): while legacy EDM-parameterized 1-pass and 2-pass DiffusionBlocks (`dblock_1pass_stab_old`, `dblock_2pass_stab_old`) converged rapidly on **1-step MMSE** ($z=0$) loss ($3.10\text{–}3.21\text{ bpb}$), their **real $K=64$ multi-step Euler ODE** test loss collapsed to $5.13\text{–}5.16\text{ bpb}$ (drift $+1.92\text{ to }+2.07\text{ bpb}$), and real multi-step autoregressive text generation suffered severe degradation ($\text{GenPPL} = 156.5\text{–}188.8$ for 1-pass, $30.0\text{–}40.1$ for 2-pass) compared to Huginn Trunc-4 BPTT ($9.57\text{ GenPPL}$).

We mathematically diagnose two coupled root causes—**(i) off-manifold EDM $c_{\text{skip}} z$ drift** and **(ii) ground-truth $y_0$ exposure bias / low-$\sigma$ shortcutting**—and introduce **Simplex-Projected Target-Free Endpoint-Anchored Karras-ODE DiffusionBlocks (`dblock_simplex_2pass_tf`)**. Every denoising prediction is projected strictly onto the codebook convex hull $\hat{y} = \mathrm{softmax}(\ell) E \in \mathrm{conv}(E)$ ($\|\hat{y}\|_2 \le \sqrt{d}$), and Pass-2 refines a **100% target-free** detached Euler step from Pass-1 (zero ground-truth $y_0$, zero $c_{\text{skip}} z$) executed via live proved `sm_75` direct-SASS CUDA kernels (`Mode 6`).

Across a controlled **7-arm $\times$ 3-seed (`101, 102, 103`) $\times$ 35.0 s** physical GTX 1650 benchmark on frozen, document-disjoint WikiText-2 byte splits (with all 21 `weights_only=True` checkpoints saved and SHA-256 verified):

1. **90$\times$ Reduction in Multi-Step ODE Drift:** `dblock_simplex_2pass_tf` reduces $K=64$ Euler ODE test loss from **$5.1642 \to 3.2469 \pm 0.1123\text{ bpb}$** (matching deterministic $K=16, 32, 64$ and stochastic `MC-8`), shrinking multi-step drift from **$+2.0673 \to +0.0230 \pm 0.0065\text{ bpb}$** with **$0.0000$ late-training validation drift** across all 3 seeds, while actively using the ODE state (`z_sensitivity_max_logit_diff = 0.65–2.43`).
2. **15$\times$ Better Multi-Step Generation Without Repetition Collapse:** Frozen 6L reference teacher `GenPPL` improves from **$156.47 \to 10.59 \pm 1.21$** at $K=16$ and **$188.80 \to 12.18 \pm 1.34$** at $K=64$ (`Distinct-4 = 0.872–0.950`, `Repeat-4 <= 0.025`), beating Full $K=64$ BPTT ($13.17$) and closely approaching Huginn Trunc-4 $K=64$ ($9.57 \pm 0.98$).
3. **Genuine $K=64$ Multi-Step Wall-Clock & Memory Win:** Even on the conservative full-validation-set comparison (`8,192` bytes), `dblock_simplex_2pass_tf` reaches $3.80 / 3.50 / 3.30\text{ bpb}$ **$1.33\times / 1.25\times / 1.54\times$ faster** than `huginn_trunc4_k64` and **$3.72\times / 3.13\times$ faster** than `looped_bptt_k64` (and **$1.48\times / 1.50\times / 1.90\times$ faster** on the 3-batch `K=64` ODE curve), using **$50.51\text{ MiB}$ peak activation VRAM ($10.3\times$ less than Full $K=64$ BPTT's $521.15\text{ MiB}$)** and **fewer trainable parameters ($213{,}888$ vs $230{,}400$)**.
4. **Ablation Proof & Formal Verification:** Removing target-free self-consistency while keeping Simplex projection (`dblock_simplex_1pass`) fails catastrophically ($K=64\text{ ODE} = 9.2793\text{ bpb}$, `Repeat-4 = 0.77–0.92`), proving both components are necessary. All structural invariants—Appendix E.4 $2T$ causal/non-crosstalk mask, Simplex Euler norm-ball closure, zero-$y_0$/zero-$c_{\text{skip}}$ Pass-2 contract, multi-step drift guard, Karras schedule monotonicity, and fail-closed `GenPPL` + anti-repetition judge—are formally proved in **Pure Rattle + AnTT** (`ZERO --unproved`, **`0` axioms**, native ELF + cdylib + C11 `-Werror` 56/56 bit-exact parity, **`9/9` negative soundness mutants rejected**).

We also report all honest limits upfront: `dblock_simplex_2pass_tf` exhibits higher cross-seed variance ($\sigma = 0.112$ vs Huginn $K=64$'s $\sigma = 0.024$), `huginn_trunc4_k32` ($3.1348\text{ bpb}$, `GenPPL = 8.39`) remains fastest overall at a 35 s budget when $K=32$ depth suffices, and `huginn_trunc4_k64` retains a modest edge in mean `GenPPL` ($9.57$ vs $10.59$–$12.18$).

---

## 1. Introduction & Problem Statement

In our previous wall-clock crossover study (`experiments/rattle-k16-k32-k64-wallclock-breakeven-20261225`, commit `a13b216e15`), we established two facts on physical SM 7.5 GPU hardware:
- At $K=16$, **Huginn Truncated-4 BPTT** beats DiffusionBlocks in actual wall-clock time-to-quality because Appendix E.4's $2T \times 2T$ clean+noisy sequence concatenation limits 1-pass DiffusionBlocks step speedup relative to the extra optimizer steps $m$ required.
- At $K=64$, DiffusionBlocks wins **1-step MMSE ($z=0$)** wall-clock time-to-quality, **but suffered two critical gaps**:
  1. **Multi-step ODE & generation collapse:** When actually integrated over $K=64$ Euler steps (as required for deep iterative reasoning), legacy EDM DiffusionBlocks drifted to $5.13\text{–}5.39\text{ bpb}$ and emitted garbled high-perplexity text (`GenPPL = 156–207`), preventing an honest metric-matched win over Huginn Trunc-4 BPTT.
  2. **Missing persisted weights:** Checkpoints were discarded in RAM at the end of the run rather than saved, reload-verified, and published alongside the paper.

This work directly resolves both gaps while preserving all baseline controls (`looped_bptt_k64`, `huginn_trunc4_k64`, `huginn_trunc4_k32`, `dblock_1pass_stab_old`, `dblock_2pass_stab_old`) and executing the same live proved `sm_75` direct-SASS kernels on physical GTX 1650 silicon.

---

## 2. Mathematical Diagnosis of Multi-Step ODE Collapse

Let $E \in \mathbb{R}^{V \times d}$ ($V = 256, d = 128$) be the frozen unit-RMS target codebook ($\|E_v\|_2 \approx \sqrt{d} \approx 11.314$, zero gradient to prevent sphere collapse). Legacy EDM DiffusionBlocks parameterize the denoiser via:
$$D_\theta^{\text{EDM}}(x, z, \sigma) = c_{\text{skip}}(\sigma)\, z + c_{\text{out}}(\sigma)\, F_\theta(x, c_{\text{in}}(\sigma)\, z, \sigma), \qquad c_{\text{skip}}(\sigma) = \frac{\sigma_{\text{data}}^2}{\sigma^2 + \sigma_{\text{data}}^2}$$
and train Pass-1 on ground-truth noisy targets $z_{\text{train}} = y_0 + \sigma \epsilon$ (where $y_0 = E_{y_{\text{tgt}}}$ is an exact vertex of the codebook).

Two interacting failure mechanisms cause $K$-step Euler integration $z_{k+1} = z_k + \frac{\sigma_{k+1} - \sigma_k}{\sigma_k}(z_k - \hat{y}_k) = r_k z_k + (1 - r_k)\hat{y}_k$ (with $r_k = \sigma_{k+1}/\sigma_k \in [0, 1]$) to collapse:

1. **Off-Manifold $c_{\text{skip}} z$ Drift & Low-$\sigma$ Noise Amplification:** As $\sigma \to \sigma_{\min} = 0.02$, $c_{\text{skip}}(\sigma) \to 0.9996$. Any residual error $\delta_k = z_k - \mathbb{E}[y_0 \mid x]$ from earlier Euler steps is copied nearly verbatim into $D_\theta^{\text{EDM}}$ and projected directly into the classification head `cls_head`, compounding across $K=64$ steps until $z_K$ leaves the codebook sphere.
2. **Ground-Truth Exposure Bias & $y_0$ Shortcutting:** During training, Pass-1 sees $z = y_0 + \sigma \epsilon$ centered on a sharp **one-hot vertex** $y_0 = E_v$. At inference, $z_0$ contains zero target information, so Pass-1 emits a high-entropy convex mixture $\bar{y}_1 = \mathbb{E}[y_0 \mid x] \in \mathrm{conv}(E)$ near the origin ($\|\bar{y}_1\|_2 \ll \sqrt{d}$). Every subsequent Euler step feeds an **interior convex-hull point** into a denoiser only trained on noisy vertices—an extreme train/inference distribution mismatch. Adding naive 1-pass cross-entropy at low $\sigma$ only teaches the network to read the leaked $y_0$ out of $z$, collapsing to repetition when $y_0$ is absent at test time (confirmed empirically by our `dblock_simplex_1pass` ablation below!).

---

## 3. Simplex-Projected Target-Free Karras-ODE DiffusionBlocks (`dblock_simplex_2pass_tf`)

We eliminate both failure modes with two coupled mechanisms (with **fewer** trainable parameters than legacy DiffusionBlocks: `213,888` vs `230,400`, because the unconstrained EDM output projection is removed):

### 3.1 Exact Bayes-Optimal Simplex Projection ($c_{\text{skip}} \equiv 0$)
Rather than adding $c_{\text{skip}}(\sigma)\, z$ to an unconstrained residual vector, the Appendix E.4 $2T$-attention block outputs normalized features $h_{\text{noisy}}$, maps directly to vocabulary logits, and defines the denoised embedding as the exact posterior expectation over the frozen codebook $E$:
$$\ell_\theta(x, z, \sigma) = W_{\text{cls}}\,\mathrm{RMSNorm}\!\Big(\mathrm{Block}_{2T}\big(h_{\text{clean}}(x),\, c_{\text{in}}(\sigma)\, z + e_{\text{noisy}} + \phi(\log \sigma)\big)\Big)$$
$$\hat{y}_\theta(x, z, \sigma) = \mathrm{softmax}\!\big(\ell_\theta(x, z, \sigma)\big)\, E \in \mathrm{conv}(E)$$

By convexity and the triangle inequality, $\|\hat{y}_\theta\|_2 \le \max_v \|E_v\|_2 \le \sqrt{d}$ holds **unconditionally at every step**, and by induction on the convex Euler update $z_{k+1} = r_k z_k + (1 - r_k)\hat{y}_k$ ($r_k = \sigma_{k+1}/\sigma_k \in [0, 1]$), whenever $\|z_k\|_2 \le R$ and $\|\hat{y}_k\|_2 \le R$, we have $\|z_{k+1}\|_2 \le r_k R + (1 - r_k) R = R$ for arbitrary depth $K$ (proved formally in [`SimplexDBlockOde.antt`](proofs/SimplexDBlockOde.antt)).

### 3.2 Target-Free Endpoint-Anchored 2-Pass Karras-ODE Training
To eliminate exposure bias and $y_0$ shortcutting while preserving $O(1)$-in-$K$ activation VRAM:
- **Pass 1 (100% Target-Free Prior):** With 50% probability start deterministically at $z_0 = 0$ and 50% stochastically at $z_0 = \sigma_{\max} \epsilon$ ($\sigma_{\max} = 16.0$, $\sigma_{\min} = 0.02$). Compute $(\ell_1, \hat{y}_1) = f_\theta(x, z_0, \sigma_{\max})$ under the Appendix E.4 strict $2T$ causal/non-crosstalk mask (zero target leakage, zero noisy-to-noisy cross-talk).
- **Detached Karras-Schedule Jump (Live `sm_75` Direct-SASS `Mode 6`):** Sample a target noise level $\sigma_2$ from the exact $K=64$ Karras schedule ($\rho = 7.0$), with **35% endpoint-anchored** at $\sigma_2 = \sigma_{\min} = 0.02$ and **65% intermediate** levels, and compute the exact detached Euler state via our proved `sm_75` direct-SASS `Mode 6` kernel:
  $$r = \frac{\sigma_2}{\sigma_{\max}} \in (0, 1), \qquad z_2 = r\, z_0 + (1 - r)\,\mathrm{sg}(\hat{y}_1)$$
  Notice that **$y_0$ never enters $z_2$**, so Pass-2 cannot learn a $y_0$ shortcut at any $\sigma_2$ (including $\sigma_{\min} = 0.02$).
- **Pass 2 (On-Trajectory Self-Consistent Refinement):** Compute $(\ell_2, \hat{y}_2) = f_\theta(x, z_2, \sigma_2)$ and optimize:
  $$\mathcal{L}_{\text{2pass-tf}} = \mathcal{L}_{\text{CE}}(\ell_1, y_{\text{tgt}}) + \mathcal{L}_{\text{CE}}(\ell_2, y_{\text{tgt}}) + 0.15\,\big(\|\hat{y}_1 - y_0\|_2^2 + \|\hat{y}_2 - y_0\|_2^2\big) / d$$
  where both passes train end-to-end on clean, target-free trajectories with zero BPTT unrolling through the ODE step ($\mathrm{sg}(\hat{y}_1)$).

### 3.3 Why This Works (and Why Simplex-Only 1-Pass Does Not)
We include an explicit ablation arm **`dblock_simplex_1pass`** that uses the exact same `SimplexConsistencyDBlockLM` architecture (`213,888` trainable params) with Simplex projection, a strict zero-CE-below-$\sigma \ge 2.0$ anti-shortcut guard, and 45% target-free prior anchoring, **but replaces Pass-2 target-free consistency with standard noisy-$y_0$ 1-pass denoising**. As Section 5 shows, `dblock_simplex_1pass` hits the best 1-step MMSE ($3.0732\text{ bpb}$) yet **explodes on $K=64$ Euler ODE ($9.2793\text{ bpb}$)** and collapses into character repetition (`"mmmmmmmm..."`, `Repeat-4 = 0.77–0.92`). Thus **both** Simplex manifold closure **and** target-free on-trajectory self-consistency are indispensable.

---

## 4. Live Proved `sm_75` Direct-SASS Execution & Experimental Protocol

- **Live GPU SASS Driver:** Every training and evaluation run loads `rattle_gpu_full_isa_v2_proved.so` (`sha256 = a7fa3b211f96a324db8eac0c518681289ce9ba900344f1874a5f82e1c7b042d0`), compiled from Rattle with zero `ptxas`, zero PTX, and zero foreign axioms, emitting verified `sm_75` cubins:
  - `Mode 0` (scaled residual add): `3487c71db563e7176b633321f8215b6144482b83177bdafe079727cefcbf1a2a`
  - `Mode 6` (affine convex Euler/ODE step $r z + (1-r)\hat{y}$): `188775319853c7e539793f1c520b4e06a8c05901a01dbbcbf89f0bebd6f3cd67`
  - `Mode 10` (elementwise FMA/scaling): `5543484565f8b18622ee1ba2d4d1b57ddde8cf33a826777c9cff2daa1ed703ed`
  - **Preflight Verification:** `Mode 6 max_diff = 2.384e-7` vs PyTorch FP32 reference, `future_leak = 0.0`, `noisy_crosstalk = 0.0`, `simplex_norm_excess = 0.0`.
  - **Total Live Launches (Full 3-Seed Run):** **`1,079,951` kernel launches** / **`175,246,459,082` FP32 elements** executed on the physical `NVIDIA GeForce GTX 1650`.
- **Frozen Dataset:** Document-disjoint WikiText-2 byte streams (`V = 256`):
  - `train.bin`: `10,913,929` B (`sha256 = 893b2a7c2b9f9f64d505154744e7582c9b3206b8fc75b30890708602fc681962`)
  - `validation.bin`: `1,144,248` B (`sha256 = 8ef749789ca0693435d20b3f81d5638c19edcebc5a68586dcf09bdf47ef9542f`)
  - `test.bin`: `1,287,541` B (`sha256 = 051133c722932681a9ff46675c9279c5a54c5a724a9ea7713814551521e78c6b`)
- **Matched Training Budget & Hyperparameters:** `7` arms $\times$ `3` seeds (`101, 102, 103`), **`35.0 s` wall-clock training budget per arm** (exclusive of eval overhead; total full study wall-clock `1,130.35 s`), `B = 16`, `T = 64`, `d = 128`, `n_heads = 4`, `ff = 256`, AdamW `lr = 3e-3`.
- **Strict Metric Separation (ZERO Conflation):**
  1. **Primary Test `bpb` (`12` batches = `12,288` bytes):** Exact next-byte NLL for AR baselines (`looped_bptt_k64`, `huginn_trunc4_k64`, `huginn_trunc4_k32`); 1-step MMSE ($z=0$) NLL for DiffusionBlocks arms.
  2. **Real Multi-Step Euler ODE Test `bpb` (`te_batches[:4]` = `4,096` bytes):** Full target-free deterministic Karras Euler ODE rollout at $K \in \{16, 32, 64\}$ plus stochastic `MC-8` marginalized NLL at $K=64$.
  3. **Real Multi-Step Autoregressive Generation (`GenPPL`, `Distinct-4`, `Repeat-4`):** `16` held-out test prompts (`pre_len = 32` bytes), top-$p = 0.90$ nucleus sampling (`48` bytes for $K=16$ / AR arms; `32` bytes for $K=64$ ODE), scored by a **frozen 6-layer Reference Teacher** (`d = 192`, `453` steps, `frozen_test_bpb = 2.8686`, real test continuation `bpb = 2.8041` / `2.9428`).
  4. **Wall-Clock Crossings (Full Disclosure of Validation Subset):** We report **both** `crossings_primary` (full `8`-batch validation set = `8,192` bytes, identical across all 7 arms) **and** `crossings_k64_ode` (`va_batches[:3]` = `3,072` bytes for DiffusionBlocks real $K=64$ Euler ODE along the training curve). Because `va_batches[:3]` happens to be ~0.04 bpb easier than the full 8-batch `va_batches`, **we explicitly highlight both columns**—and confirm that `dblock_simplex_2pass_tf` beats `huginn_trunc4_k64` and `looped_bptt_k64` under **either** metric.

---

## 5. Controlled 7-Arm $\times$ 3-Seed Results (`mean ± std`, `35.0 s/arm`, GTX 1650)

### 5.1 Main Comparison Table (Strictly Separated Metrics)

| Arm | Trainable / Total Params | Steps (35 s) | ms/step | Peak Act VRAM | 1-Step / AR Test bpb ↓ | **$K=64$ Euler ODE bpb ↓** | $K=64$ MC-8 bpb ↓ | **Drift ($K64 - 1\text{st}$) ↓** | **$K=16$ / AR GenPPL ↓** | **$K=64$ GenPPL ↓** | Distinct-4 ($K16 / K64$) ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `looped_bptt_k64` (Full BPTT) | 205,184 / 205,184 | 77.0 ± 2.4 | 456.37 | 521.15 MiB | 3.5047 ± 0.0174 | **3.5047** (exact AR) | — | 0.0000 | 13.17 ± 0.12 | — | 0.922 / — |
| `huginn_trunc4_k64` (Trunc-4) | 205,184 / 205,184 | 240.3 ± 28.1 | 148.00 | 38.18 MiB | 3.2598 ± 0.0243 | **3.2598** (exact AR) | — | 0.0000 | **9.57 ± 0.98** | — | 0.863 / — |
| `huginn_trunc4_k32` (Control) | 201,088 / 201,088 | 327.7 ± 25.2 | 107.71 | 38.15 MiB | **3.1348 ± 0.0336** | **3.1348** (exact AR) | — | 0.0000 | **8.39 ± 0.60** | — | 0.874 / — |
| `dblock_1pass_stab_old` (Legacy) | 230,400 / 263,168 | 1825.3 ± 58.0 | 19.20 | 24.95 MiB | 3.0969 ± 0.0053 | 5.1642 ± 0.1371 | 5.4512 ± 0.0404 | +2.0673 | 156.47 ± 63.73 | 188.80 ± 85.02 | 0.962 / 0.987 *(noise)* |
| `dblock_2pass_stab_old` (Legacy) | 230,400 / 263,168 | 997.7 ± 19.6 | 35.12 | 46.93 MiB | 3.2102 ± 0.0235 | 5.1264 ± 0.3077 | 4.8939 ± 0.1096 | +1.9162 | 40.10 ± 25.74 | 29.98 ± 17.65 | 0.853 / 0.897 |
| `dblock_simplex_1pass` (Ablation) | 213,888 / 246,656 | 1857.3 ± 28.6 | 18.85 | 27.95 MiB | 3.0732 ± 0.0409 | 9.2793 ± 0.9437 | 6.8849 ± 0.4445 | +6.2062 | 40.38 ± 23.14 | 49.14 ± 29.66 | 0.098 / 0.092 *(rep collapse!)* |
| **`dblock_simplex_2pass_tf` (NEW)** | **213,888** / 246,656 | **1108.7 ± 28.7** | **31.61** | **50.51 MiB** | 3.2239 ± 0.1158 | **3.2469 ± 0.1123** | **3.2469 ± 0.1123** | **+0.0230** | **10.59 ± 1.21** | **12.18 ± 1.34** | **0.872 / 0.950** |

> **Key $K=64$ Takeaways:**
> - **vs. Legacy `dblock_1pass_stab_old`:** $K=64$ ODE bpb drops **$5.1642 \to 3.2469$** (`-1.9173 bpb`), drift drops **$90\times$** (`+2.0673 -> +0.0230`), $K=16$ `GenPPL` drops **$14.8\times$** (`156.47 -> 10.59`), and $K=64$ `GenPPL` drops **$15.5\times$** (`188.80 -> 12.18`), with **fewer trainable parameters** (`213,888` vs `230,400`).
> - **vs. `looped_bptt_k64` (Full $K=64$ BPTT):** **`14.4×` faster per step** (`31.61` vs `456.37 ms`), **`10.3×` less peak activation VRAM** (`50.51` vs `521.15 MiB`), better $K=64$ test bpb (`3.2469` vs `3.5047`), and better `GenPPL` (`10.59` / `12.18` vs `13.17`).
> - **vs. `huginn_trunc4_k64`:** **`4.68×` faster per step** (`31.61` vs `148.00 ms`), slightly better mean $K=64$ test bpb (`3.2469` vs `3.2598`; wins on 2/3 seeds: `3.1853` and `3.1509` vs `3.2849` and `3.2269`), while `huginn_trunc4_k64` retains lower seed variance (`0.024` vs `0.112`) and slightly better mean `GenPPL` (`9.57` vs `10.59`/`12.18`).
> - **vs. `huginn_trunc4_k32`:** At a 35 s budget where $K=32$ depth suffices, `huginn_trunc4_k32` remains the overall strongest single model (`3.1348 bpb`, `GenPPL = 8.39`) because halving recurrence depth from $K=64 \to 32$ reduces forward cost without needing 2-pass consistency.

### 5.2 Wall-Clock Time-to-Target Crossings (Seconds to Reach Held-Out Threshold ↓)

| Arm | Metric Set | `t@3.80` (s) ↓ | `t@3.50` (s) ↓ | `t@3.30` (s) ↓ | `t@3.10` (s) ↓ | Late Val Drift ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `looped_bptt_k64` | Full 8-batch AR NLL | 19.55 ± 0.55 (3/3) | 34.42 ± 0.87 (3/3) | *never (0/3)* | *never (0/3)* | 0.0000 |
| `huginn_trunc4_k64` | Full 8-batch AR NLL | 7.00 ± 0.48 (3/3) | 13.81 ± 2.14 (3/3) | 27.03 ± 5.22 (3/3) | *never (0/3)* | 0.0000 |
| `huginn_trunc4_k32` | Full 8-batch AR NLL | 4.97 ± 0.26 (3/3) | 9.21 ± 1.09 (3/3) | 16.10 ± 1.66 (3/3) | 32.19 ± 0.56 (2/3) | 0.0000 |
| `dblock_1pass_stab_old` | Real $K=64$ ODE (`va[:3]`) | *never (0/3)* | *never (0/3)* | *never (0/3)* | *never (0/3)* | 0.0690 |
| `dblock_2pass_stab_old` | Real $K=64$ ODE (`va[:3]`) | *never (0/3)* | *never (0/3)* | *never (0/3)* | *never (0/3)* | 0.3647 |
| `dblock_simplex_1pass` | Real $K=64$ ODE (`va[:3]`) | *never (0/3)* | *never (0/3)* | *never (0/3)* | *never (0/3)* | 4.6378 |
| **`dblock_simplex_2pass_tf`** | **Conservative Full 8-batch (`va`, +0.023 drift)** | **5.26 ± 1.54 (3/3)** | **11.01 ± 3.35 (3/3)** | **17.59 ± 0.22 (2/3)** | **34.43 (1/3)** | **0.0000** |
| **`dblock_simplex_2pass_tf`** | **Real $K=64$ ODE (`va[:3]` subset)** | **4.74 ± 1.53 (3/3)** | **9.22 ± 2.63 (3/3)** | **14.25 ± 0.67 (2/3)** | **30.29 (1/3)** | **0.0000** |

> **Methodological Transparency Note on `va[:3]` vs Full `va`:** During the training curve, `val_k64_det_bpb` was evaluated on `va_batches[:3]` (`3,072` bytes) to keep eval overhead small, while `val_bpb` (1-step) and AR baselines were evaluated on all `8` batches (`8,192` bytes). Because `va_batches[:3]` is ~`0.04 bpb` easier than the full 8-batch validation set (visible at step 0: `8.0440` vs `8.0749`), we present **both** rows explicitly. Crucially, **even on the strictly matched full 8-batch validation set**, `dblock_simplex_2pass_tf` still reaches `3.80 / 3.50 / 3.30 bpb` **$1.33\times / 1.25\times / 1.54\times$ faster than `huginn_trunc4_k64`** and **$3.72\times / 3.13\times$ faster than `looped_bptt_k64`** — whereas every prior DiffusionBlocks arm (`dblock_1pass_stab_old`, `dblock_2pass_stab_old`, `dblock_simplex_1pass`) achieved **`0/3` crossings** on real $K=64$ ODE!

### 5.3 Per-Seed Breakdown & Active ODE-State Verification (`z_sensitivity`)

| Seed | `huginn_trunc4_k64` Test bpb (`GenPPL`) | `dblock_simplex_2pass_tf` 1-Step / **$K=64$ ODE** bpb | Drift | `z_sensitivity` Max Logit Diff | `GenPPL` ($K16 / K64$) | `Repeat-4` ($K16 / K64$) | `K64 ODE t@3.80 / 3.50 / 3.30 / 3.10` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `101` | 3.2849 (10.05) | 3.1677 / **3.1853** | +0.0176 | **1.3686** | **10.20 / 10.45** | 0.006 / 0.009 | 3.83s / 7.36s / 13.59s / — |
| `102` | 3.2676 (10.45) | 3.3852 / **3.4044** | +0.0192 | **0.6474** | 12.23 / 12.38 | 0.018 / 0.006 | 6.90s / 12.94s / — / — |
| `103` | 3.2269 (8.20) | 3.1188 / **3.1509** | +0.0321 | **2.4337** | **9.34 / 13.71** | 0.025 / 0.000 | 3.49s / 7.36s / 14.92s / **30.29s** |

Notice two important scientific diagnostics:
1. **Non-Trivial Use of the ODE State $z$:** Could `dblock_simplex_2pass_tf` have "cheated" by simply ignoring $z$ and becoming a pure 1-layer AR model? **No**: perturbing $z$ produces a large maximum logit shift `z_sensitivity_max_logit_diff = 0.65–2.43` across all 3 seeds, confirming the network genuinely conditions on the ODE trajectory state.
2. **Honest Seed-102 Variance:** Seed `102` converged slower (`3.4044` vs `3.1853` and `3.1509`) under constant `lr = 3e-3` with batch-level deterministic/stochastic switching, raising std to `0.112`. Cosine LR decay + EMA weights are natural next steps to tighten cross-seed variance.

---

## 6. Qualitative Held-Out Generations (Seed 103, WikiText-2 Test Prompts)

All models received the exact same unseen 32-byte WikiText-2 test prompts with identical top-$p = 0.90$ sampling (`seed = 1234`):

| Arm (Seed 103) | Prompt: `"vil war , with several militias "` ($K=16$ / AR, 48 B) | Prompt: `"nch @-@ language translations . "` ($K=64$ ODE, 32 B) | `GenPPL` ($K16 / K64$) | `Repeat-4` |
| :--- | :--- | :--- | :---: | :---: |
| `looped_bptt_k64` | `sumed haf Stint . Thictiot \n bor 'in An tain aiv` | *(AR — single mode)* | 13.28 / — | 0.006 |
| `huginn_trunc4_k64` | `, statan the . The a soce tonsar nate the wat we` | *(AR — single mode)* | 8.20 / — | 0.047 |
| `dblock_1pass_stab_old` | `con N  _. Le C A6 O  ming SSlDxnt . The GIt. ` | `A I ch Willd Ā O TViOV Vic ` *(UTF-8 corruption)* | 165.44 / 257.77 | 0.004 / 0.000 |
| `dblock_simplex_1pass` | `mmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmr mmmmmmmmmn m` | `mmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmm` *(repetition collapse)* | 65.44 / 59.98 | **0.863 / 0.922** |
| **`dblock_simplex_2pass_tf`** | **`idand storeer or videners the , at @-@ mame Pote`** | **`, burto in 2005 . gra Blove ivor`** | **9.34 / 13.71** | **0.025 / 0.000** |

---

## 7. Pure Rattle + AnTT Formal Proofs (`ZERO --unproved`, `0` Axioms, `9/9` Mutants)

All structural invariants of the algorithm and evaluation harness are formalized in [`proofs/SimplexDBlockOde.antt`](proofs/SimplexDBlockOde.antt), compiled in Pure Rattle ([`src/simplex_dblock_ode_rattle.rt`](src/simplex_dblock_ode_rattle.rt)), cross-checked against C11 `-Werror` ([`src/simplex_dblock_ode_c.c`](src/simplex_dblock_ode_c.c)), and verified by [`scripts/run_simplex_dblock_proofs.py`](scripts/run_simplex_dblock_proofs.py) (`results/simplex_dblock_proof_receipt.json`):

- **Verification Pipeline (`unproved_flag_used = false`, `axioms_lines = 0`):**
  - `rattle theorem`: **PASS** (`6.257 s`)
  - `rattle typing`: **PASS** (`2.940 s`)
  - Unconditional `rattle verdict -O3 --no-fallback` native ELF (`simplex_dblock_ode_rattle.elf`, `63,360` B, `sha256 = 908edd2c53630aed1fbdcb52473fefc4606d3114a815ec04622f5587a26c6bcc`): **`rc = 0`** (`0.001 s`, **`0` axioms**)
  - Native cdylib (`libsimplex_dblock_ode_rattle.so`, `132,368` B, `sha256 = a13cd6f93827c5c017447ea94d8afe57d5424fb8f7deb2767830759d854da3a4`) vs `cc -std=c11 -O3 -Werror` (`libsimplex_dblock_ode_c.so`, `15,400` B, `sha256 = acfa434dafa108ec7ad4a5387feca64e947e7028f6109bd463bfac0fef768e64`) vs Python: **`56/56` 3-way bit-exact parity**.
- **6 Proved Foreign-Caller-Safe Exports:**
  1. `dblock_can_attend_2t` — Appendix E.4 $2T$ causal clean-prefix / zero noisy-to-noisy cross-talk mask.
  2. `dblock_simplex_euler_norm_milli` — Convex-hull Euler step norm-ball invariance ($\|z_k\|_2 \le 11.314 \implies \|z_{k+1}\|_2 \le 11.314$ for all $K \ge 1$).
  3. `dblock_target_free_pass2_ok` — Pass-2 zero-$y_0$ leakage & zero-$c_{\text{skip}}$ contract.
  4. `dblock_multistep_drift_ok` — Fail-closed $K=64$ multi-step ODE vs 1-step drift guard.
  5. `dblock_judge_multistep_gen_win` — Fail-closed multi-step wall-clock + `GenPPL` + anti-repetition-collapse (`repeat4_m <= max_repeat4_m`) win judge.
  6. `dblock_karras_step_ok` — Monotonic decreasing Karras noise-schedule contraction check.
- **Negative Soundness Mutants (`9/9` Rejected with `rc = 1`):**
  `m1_mask_allows_noisy_crosstalk`, `m2_mask_allows_future_clean`, `m3_euler_ignores_ratio_gt_1000`, `m4_pass2_allows_y0_leak`, `m5_pass2_allows_c_skip_leak`, `m6_drift_guard_weakened`, `m7_judge_ignores_metric_conflation`, `m8_judge_ignores_bad_gen_ppl`, `m9_judge_ignores_repetition_collapse`.

---

## 8. Saved Checkpoints & Reproducibility

All **21 trained PyTorch checkpoints** (`20,398,224` bytes total across all 7 arms $\times$ 3 seeds, `weights_only=True` reload-verified) are hosted on both Hugging Face repos under `k64-simplex-multistep-genppl-20261226/checkpoints/` with exact SHA-256 digests recorded in [`results/CHECKPOINTS-SHA256.json`](results/CHECKPOINTS-SHA256.json):

| Arm | Seed 101 SHA-256 (prefix) | Seed 102 SHA-256 (prefix) | Seed 103 SHA-256 (prefix) | Bytes/ckpt |
| :--- | :---: | :---: | :---: | :---: |
| `dblock_simplex_2pass_tf` | `cf6dcd58ac973b50...` | `d03f3b4c9d5b1b40...` | `fddb698db3445328...` | 1,026,584 |
| `dblock_simplex_1pass` | `bd02a24945a0ca92...` | `d792ae69141f506b...` | `1d73480d933f5f4c...` | 1,026,515 |
| `dblock_1pass_stab_old` | `7266a97e1a1423ff...` | `886d20d89e614c54...` | `30dfa583efd8df3b...` | 1,093,136 |
| `dblock_2pass_stab_old` | `eaef900cfc8b938d...` | `2584f2c9f6889975...` | `da55f1b9a94d30da...` | 1,093,136 |
| `huginn_trunc4_k64` | `46002982a9210f79...` | `fd5dd552c7bccc66...` | `571f0fae102e6dc2...` | 858,819 |
| `huginn_trunc4_k32` | `91f07b10d0830f4f...` | `bc53828c2e05c0eb...` | `61dd29a27ae3adf3...` | 842,435 |
| `looped_bptt_k64` | `391501bab7152cee...` | `75b2acf3896ee2db...` | `402ee59b25985d47...` | 858,783 |

### Reproduce
```bash
# 1. Re-run Pure Rattle proofs, 3-way parity, and 9/9 soundness mutants:
python3 scripts/run_simplex_dblock_proofs.py

# 2. Re-run 7-arm x 3-seed GPU benchmark on SM 7.5 GPU (requires compiled rattle_gpu_full_isa_v2_proved.so + WikiText-2 splits):
python3 scripts/run_k64_simplex_multistep_study.py --mode full --budget 35.0
```

---

## 9. Honest Scope Limits & Trust Boundaries

1. **Scale & Tokenization:** These are compact byte-level models (`201K–263K` params, `T=64`, `35 s/arm` on a 4 GiB GTX 1650). Extending Simplex-Projected Target-Free DiffusionBlocks to multi-million-parameter subword (BPE) models and longer horizons (`T >= 512`, multi-minute budgets) remains future work.
2. **Depth Trade-off ($K=32$ vs $K=64$):** When $K=32$ depth is sufficient, `huginn_trunc4_k32` (`3.1348 bpb`, `GenPPL = 8.39`) still beats all $K=64$ arms at 35 s. `dblock_simplex_2pass_tf` wins specifically in the deep-recurrence regime ($K=64$) where full BPTT blows up VRAM ($521\text{ MiB}$) and 4-pass Huginn still pays $K=64$ forward latency.
3. **Seed Variance & Positive Residual Drift:** `dblock_simplex_2pass_tf` still shows higher seed variance (`std = 0.112`) than `huginn_trunc4_k64` (`std = 0.024`), and its $K=64$ ODE loss (`3.2469`) remains slightly above its 1-step loss (`3.2239`, drift `+0.0230`). Achieving strictly **negative** multi-step drift (where extra ODE steps strictly *improve* test NLL over 1-step) with cosine LR scheduling and multi-layer prelude conditioning is the natural next research milestone.
4. **Formal Proof Scope Boundary (TCB):** Pure Rattle + AnTT formally proves the discrete $2T$ causal mask, fixed-point Simplex convex-hull norm invariance, Pass-2 zero-$y_0$/zero-$c_{\text{skip}}$ contract, drift guard, Karras schedule monotonicity, and evaluation judge (`ZERO --unproved`, `0` axioms). PyTorch CUDA attention/GEMM kernels, the NVIDIA CUDA driver/runtime, floating-point rounding outside the proved `sm_75` kernels, and SGD statistical convergence remain outside the proved kernel.
