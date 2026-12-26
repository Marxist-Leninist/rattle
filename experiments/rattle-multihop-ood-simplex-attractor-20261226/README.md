# Breaking the Non-Recurrent Depth Wall: Simplex-Projected Attractor ODE DiffusionBlocks for Zero-Shot Multi-Hop Extrapolation (Train $H \le 8 \to$ OOD $H=125$) with Live Proved Direct-SASS Kernels

> **Companion Experiment #3 to our [Byte-Level $K=64$](https://github.com/Marxist-Leninist/rattle/tree/experiments/k64-simplex-multistep-genppl-20261226/experiments/rattle-k64-simplex-multistep-genppl-20261226) and [Subword BPE-4096 $K=64$](https://github.com/Marxist-Leninist/rattle/tree/experiments/subword-bpe4096-k64-simplex-20261226/experiments/rattle-subword-bpe4096-k64-simplex-20261226) DiffusionBlocks Studies**
> **Hardware**: Physical NVIDIA GeForce GTX 1650 (`sm_75`, Turing, PyTorch `2.14.1+cu132`, CUDA `13.2`) executing **128,946 live proved 0-axiom direct-SASS `sm_75` kernel launches** (`2,112,638,976` FP32 elements processed via `rattle_gpu_full_isa_v2_proved.so` Modes 0 & 6)
> **Published Code & Proofs**: [Public GitHub (`Marxist-Leninist/rattle`)](https://github.com/Marxist-Leninist/rattle/tree/experiments/multihop-ood-simplex-attractor-20261226/experiments/rattle-multihop-ood-simplex-attractor-20261226) · [Private GitHub (`Marxist-Leninist/rattle-private`)](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/multihop-ood-simplex-attractor-20261226/experiments/rattle-multihop-ood-simplex-attractor-20261226)
> **Published 21/21 Verified Checkpoints (`26.43 MiB`)**: [Public Hugging Face (`ScAGI/rattle-diffusionblocks-gpu-study`)](https://huggingface.co/ScAGI/rattle-diffusionblocks-gpu-study/tree/main/multihop-ood-simplex-attractor-20261226) · [Private Hugging Face (`ScAGI/rattle-diffusionblocks-wallclock-k16-k32-k64-private`)](https://huggingface.co/ScAGI/rattle-diffusionblocks-wallclock-k16-k32-k64-private/tree/main/multihop-ood-simplex-attractor-20261226)

---

## Abstract

In our prior byte-level and subword BPE-4096 WikiText-2 language-modeling studies, **Simplex-Projected Target-Free DiffusionBlocks** eliminated multi-step Euler drift (`+0.0000 bpb` drift at $K=64$) and decisively outperformed deep continuous-latent recurrent baselines (`looped_bptt_k64`, `huginn_trunc4_k64`), yet a matched 2-layer non-recurrent Transformer (`std_2l_ar`) still achieved lower plain-LM perplexity (`1.8662` vs `2.1959 bpb`) because standard next-token prediction rarely demands deep serial state composition.

Here we directly test the **serial multi-hop algorithmic reasoning & zero-shot depth-extrapolation frontier** where shallow fixed-depth Transformers are theoretically bottlenecked. We construct a shortcut-free **long-cycle $S_{16}$ permutation-composition benchmark** (minimum cycle length $\ge 7$, $>3.1 \times 10^{12}$ distinct graphs, **0% SHA-256 train/val/test graph overlap**, **100% outcome-only supervision** with **zero** intermediate hop labels and **zero** chain-of-thought scratchpad tokens). Models are trained strictly on hop depths $H \in \{1..8\}$ and evaluated zero-shot on unseen graphs at out-of-distribution (OOD) depths up to **$H = 125$ ($15.6\times$ deeper than maximum training depth)**, on **test-time compute scaling ($K = 1 \to 59$ at $H = 29$)**, and under **SNR-matched per-step Lyapunov latent noise ($\sigma \in \{0.0, 0.25, 0.50, 0.75, 1.00\}$)**.

Across a matched 7-arm $\times$ 3-seed (`101, 102, 103`, `30.0s/arm`) study on physical GTX 1650 silicon (with all 4 iterative arms sharing the exact same prelude, cross-query core, clean start embedding $z_0 = E_{v_0}$, and proved `sm_75` direct-SASS Mode 6 updates):

1. **The Non-Recurrent Depth Wall Is Shattered ($6.8\% \to 100.0\%$)**: Shallow `std_2l_ar` (`6.8% ± 1.6%` at $H=125$), $2\times$-deeper `std_4l_ar` (`7.2% ± 0.4%`), and non-iterative 2-pass `dblock_simplex_2pass` (`6.3% ± 0.6%`) remain pinned at random chance (`1/16 = 6.25%`) on OOD depths $H \in \{11, 13, 29, 59, 125\}$. By contrast, **`dblock_simplex_ode_t2`** reaches **`100.0% ± 0.0%`** across every depth from $H=1$ through **$H=125$** (`0.001 NLL`), completely inverting the plain-LM ordering.
2. **Simplex Projection Fixes Unconstrained DiffusionBlocks Collapse ($11.7\% \to 100.0\%$)**: At identical `trunc_k=2` ($O(1)$ VRAM = `72.5 MiB` at $K=32$), legacy unconstrained EDM DiffusionBlocks (`dblock_edm_ode_t2`) collapses across seeds (`11.7% ± 7.8%` at $H=125$, `6.9%` at $\sigma=1.00$). Replacing continuous EDM denoising with **Simplex-Projected Attractor ODE** (`y_hat = softmax(logits) @ E`, $z_k = 0.05\,z_{k-1} + 0.95\,\hat{y}_k$ via live `sm_75` SASS Mode 6) raises OOD $H=125$ accuracy by **`+88.3` percentage points** (`11.7% -> 100.0%`) while running faster (`30.95` vs `33.00 ms/step`).
3. **Fastest Convergence, Lowest $O(1)$ VRAM, and Unique Curriculum-Free Convergence**:
   - **Shared progressive depth schedule (`15% H=1..2`, `15% H=1..4`, `70% H=1..8`)**: `dblock_simplex_ode_t2` reaches **`100.0%` OOD ($H=13$) in `10.5s`** — **`1.71×` faster wall-clock** than Full BPTT `looped_bptt_kh` (`18.0s`) at **`6.08×` lower $K=32$ VRAM (`72.5 MiB` vs `440.6 MiB`)**, and **`2.29×` faster wall-clock** than `huginn_trunc4_kh` (`24.0s`) at **`1.34×` lower VRAM (`72.5` vs `97.0 MiB`)** and **`1.22–1.30×` faster step time** (`30.95` vs `37.76–40.07 ms/step`). Even at `4.5s` (when training has only ever seen $H \in \{1, 2\}$), `dblock_simplex_ode_t2` already zero-shot extrapolates to `68.8%` at $H=13$ (vs `7.0%` for Full BPTT and `26.8%` for Huginn).
   - **Curriculum-free uniform $H \in \{1..8\}$ (`pilot_v4_s16_results.json`)**: `dblock_simplex_ode_t2` is the **only arm out of all 7** (including Full BPTT and Huginn) that escapes the 87.5%-noise saddle within `25s`, reaching **`100.0%` across $H=1..125$** (`95.1%` under $\sigma=0.75$ noise) while all 6 other arms remain stuck at `5.4–8.4%`.
4. **Honest Trade-Off with Scale-Matched Continuous Baselines**: Once we fixed an early-pilot `1/sqrt(D)` scale-attenuation bug and provided the shared progressive schedule, properly scale-matched continuous-latent `looped_bptt_kh` (`440.6 MiB`) and `huginn_trunc4_kh` (`97.0 MiB`) also achieve **`100.0% ± 0.0%`** clean OOD accuracy up to $H=125$ — and achieve **higher extreme-noise resilience at $\sigma = 1.00$ (`93.8%` / `93.7%` vs `68.2%` for `dblock_simplex_ode_t2`)**, because unconstrained continuous latents can dedicate wider learned subspaces in $\mathbb{R}^{128}$ than the fixed random sphere codebook $E$.
5. **Exact Group-Action Resonance on Test-Time Compute Scaling**: On unseen $H=29$ queries as test-time steps vary $K \in \{1, 4, 8, 13, 20, 29, 45, 59\}$, `dblock_simplex_ode_t2` produces exact cyclic-group resonance (`K=4 -> 0.0%`, `K=13 -> 81.05%` [exact 16-cycle fraction since $29-13=16$], `K=20 -> 11.72%` [exact 9-cycle fraction since $29-20=9$], **`K=29 -> 100.0%`**, `K=45 -> 81.05%`, `K=59 -> 0.0%`), proving genuine step-by-step execution of $v \mapsto f(v)$ rather than shortcut memorization.
6. **Zero-Axiom Pure Rattle + AnTT Verification**: Seven foreign-caller-safe `extern "C"` verification contracts (`SimplexAttractorOod.antt` + `simplex_attractor_ood_rattle.rt`) pass `rattle theorem`, `typing`, unconditional native `verdict` ELF (`rc=0`), and `-O3 --no-fallback` cdylib compilation with **`ZERO --unproved`**, **`0` axioms**, **`43/43` 3-way bit-exact parity** (Python == Pure Rattle `-O3` == C11 `-Werror`), **`10/10` negative soundness mutants rejected**, and **`7/7` live judge contracts passing** on the actual 3-seed GPU metrics.

---

## 1. Scientific Motivation & Experimental Design

### 1.1 Why Plain Language Modeling Hid the Depth Advantage
In our subword BPE-4096 study (`experiments/subword-bpe4096-k64-simplex-20261226`), `dblock_simplex_2pass_tf` (`2.1959 bpb`) beat `huginn_trunc4_k64` (`2.5307 bpb`) and `looped_bptt_k64` (`2.8151 bpb`), but a matched shallow non-recurrent Transformer (`std_2l_ar`) still reached `1.8662 bpb`. Local n-gram and syntactic predictability in WikiText-2 can be captured in $L=2$ parallel attention layers without deep serial state tracking.

By contrast, iterating an arbitrary unknown permutation $f \in S_{16}$ for $H$ serial hops from a query node $v_0$ to compute $f^{(H)}(v_0)$ without scratchpad tokens is a canonical $\mathsf{NC}^1$/pointer-chasing depth-wall problem: a fixed $L$-layer Transformer without recurrence or CoT cannot represent arbitrary compositions of depth $H \gg 2^L$, and cannot extrapolate zero-shot to unseen depths $H \in \{11, 13, 29, 59, 125\}$.

### 1.2 Eliminating Shortcuts & Baseline Unfairness (Pilot Audit Trail)
Four controlled pilots preceded our final 3-seed benchmark and caught three subtle confounders that we fixed before collecting final numbers:
- **Cycle-period shortcut elimination**: On unrestricted random permutations in $S_{16}$, `H=61` satisfies $61 - 1 = 60 = \mathrm{lcm}(1,2,3,4,5,6,10,12,15)$, allowing a shallow 1-hop predictor (`f^1(v0)`) to accidentally score `45.1%` at `H=61` without doing multi-hop reasoning. Restricting to long-cycle permutations in $S_{16}$ with **minimum cycle length $\ge 7$** (only `16`-cycles, `9+7`, and `8+8` decompositions; $>3.1 \times 10^{12}$ unique graphs) and evaluating at OOD depths **$H \in \{11, 13, 29, 59, 125\}$** (all $\equiv 11$ or $13 \pmod{16}$) drops the maximum $k \in \{0..8\}$ shortcut ceiling to $\le 10.4\%$ at $H \in \{11, 13, 29\}$ (`0.0%` on all 16-cycles) and pins all non-recurrent baselines right at `4.8–7.2%` chance.
- **Scale parity across continuous vs Simplex iterative models**: Early pilots attenuated continuous inputs via `z / sqrt(D)` even though `tok_tgt` already has unit RMS ($\|E_v\|_2 = \sqrt{D} \implies \mathrm{RMS}(E_v) = 1.0$). Removing that attenuation put all four iterative architectures (`looped_bptt_kh`, `huginn_trunc4_kh`, `dblock_edm_ode_t2`, `dblock_simplex_ode_t2`) on an exact **RMS = 1.0 apples-to-apples footing** with identical `RoPEBlock` prelude, `CrossQueryBlock` recurrent core, start state $z_0 = E_{v_0}$, and live `sm_75` direct-SASS Mode 6 updates.
- **Exact relative-RMS Lyapunov noise parity**: To measure error-correcting attractor stability fairly regardless of learned latent norm scaling, per-step Gaussian noise is injected relative to each model's own state RMS:
  $$z_k \leftarrow z_k + \sigma \cdot \mathrm{RMS}(z_k)\,\varepsilon_k, \qquad \varepsilon_k \sim \mathcal{N}(0, I_D),$$
  guaranteeing identical per-step signal-to-noise ratio ($\mathrm{SNR} = 1/\sigma$) across all 7 architectures.

### 1.3 Dataset, Splits, and Anti-Cheating Guarantees
- **Input sequence (`SEQ_LEN = 36`, `VOCAB_SIZE = 96`)**:
  `x = [BOS, 0, f(0), 1, f(1), ..., 15, f(15), QUERY, v_0, HOP(min(H, 64))]`
  - Non-recurrent models (`std_2l_ar`, `std_4l_ar`, `dblock_simplex_2pass`) receive all 36 tokens including `HOP(H)`.
  - Recurrent models (`looped_bptt_kh`, `huginn_trunc4_kh`, `dblock_edm_ode_t2`, `dblock_simplex_ode_t2`) read only the 35-token graph+query prefix (`0..34`, excluding `HOP(H)`) and run $K = H$ recurrent iterations.
- **Zero graph leakage**: Every permutation $f \in S_{16}$ ($\text{minC} \ge 7$) is deterministically bucketed by `int.from_bytes(SHA-256(f)[:4], "little") % 100`: `0..79` train (`20,000` graphs), `80..89` val (`2,048`), `90..99` test (`2,048`). Verified **`overlap = 0`** at runtime preflight.
- **100% outcome-only supervision**: Only final cross-entropy $\mathcal{L}(\text{logits}_H, f^{(H)}(v_0))$ is backpropagated — zero intermediate hop labels and zero scratchpad tokens.

---

## 2. Main 3-Seed Matched GTX 1650 Results (`30.0s/arm`, Progressive Schedule `H=1..8 -> OOD H=125`)

All 7 arms were trained for **30.0s of synchronized GPU wall-clock time** across 3 seeds (`101, 102, 103`, `21` total checkpoints, `775.49s` total wall time, `128,946` live proved `sm_75` direct-SASS launches, `Mode 6` max error `2.38e-07` vs PyTorch FP32).

### Table 1: Zero-Shot Depth Extrapolation (`Train H=1..8 -> OOD H=11, 13, 29, 59, 125`) & Efficiency

| Arm | Trainable Params | Steps (`30s`) | `ms/step` ↓ | VRAM `train / K=32` ↓ | ID `H=1 / H=4 / H=8` ↑ | OOD `H=11 / H=13 / H=29 / H=59` ↑ | **OOD `H=125` (15.6×)** ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1. `std_2l_ar` (2L non-recurrent) | 281,728 | 1424.0 ± 25.3 | 21.08 ± 0.37 | 88.5 / 79.7 MiB | 43.7 / 5.9 / 6.5% | 4.8 / 5.7 / 7.2 / 5.9% | **6.8 ± 1.6%** |
| 2. `std_4l_ar` (4L non-recurrent, 2× params) | 544,384 | 836.0 ± 7.3 | 35.90 ± 0.33 | 158.1 / 151.9 MiB | 7.6 / 6.3 / 7.0% | 7.1 / 7.1 / 6.2 / 6.6% | **7.2 ± 0.4%** |
| 3. `dblock_simplex_2pass` (2-pass static) | 281,856 | 1328.3 ± 7.4 | 22.59 ± 0.13 | 66.6 / 63.3 MiB | 7.0 / 6.4 / 6.3% | 6.5 / 6.9 / 7.2 / 7.0% | **6.3 ± 0.6%** |
| 4. `dblock_edm_ode_t2` (Legacy EDM, trunc-2) | 298,368 | 909.7 ± 2.5 | 33.00 ± 0.08 | 75.9 / **72.5 MiB** | 68.0 / 44.2 / 28.2% | 23.5 / 21.8 / 14.2 / 12.8% | **11.7 ± 7.8%** |
| 5. `looped_bptt_kh` (Full BPTT, $O(K)$ VRAM) | 298,368 | 750.7 ± 28.9 | 40.07 ± 1.59 | 149.5 / 440.6 MiB | **100.0 / 100.0 / 100.0%** | **100.0 / 100.0 / 100.0 / 100.0%** | **100.0 ± 0.0%** |
| 6. `huginn_trunc4_kh` (Trunc-4 continuous) | 298,368 | 795.7 ± 9.2 | 37.76 ± 0.42 | 100.5 / 97.0 MiB | **100.0 / 100.0 / 100.0%** | **100.0 / 100.0 / 100.0 / 100.0%** | **100.0 ± 0.0%** |
| **7. `dblock_simplex_ode_t2` (Simplex ODE, trunc-2)** | **281,856** | **969.7 ± 4.2** | **30.95 ± 0.14** | **75.7 / 72.5 MiB** | **100.0 / 100.0 / 100.0%** | **100.0 / 100.0 / 100.0 / 100.0%** | **100.0 ± 0.0%** |

### Table 2: Wall-Clock Convergence Speed (3-Seed Mean Validation Accuracy: `H=4 / H=8 / OOD H=13`)

| Arm | `4.5s` (trained only on `H=1..2`) | `10.5s` | `18.0s` | `24.0s` | `30.0s` | Wall-Clock to 100% OOD |
|---|---:|---:|---:|---:|---:|---:|
| `std_2l_ar` | 6.8 / 6.8 / 6.6% | 6.6 / 6.5 / 6.7% | 6.3 / 6.4 / 6.1% | 6.8 / 6.4 / 6.4% | 5.9 / 6.0 / 5.8% | Never |
| `dblock_edm_ode_t2` | 6.1 / 5.5 / 6.0% | 31.0 / 24.4 / 16.1% | 42.8 / 25.7 / 17.3% | 43.9 / 27.7 / 18.7% | 44.8 / 28.9 / 21.5% | Never |
| `huginn_trunc4_kh` | 35.4 / 30.5 / 26.8% | 94.4 / 86.1 / 78.3% | 97.0 / 89.8 / 82.7% | **100.0 / 100.0 / 100.0%** | 100.0 / 100.0 / 100.0% | `24.0s` (`2.29×` slower) |
| `looped_bptt_kh` | 5.7 / 6.0 / 7.0% | 96.5 / 88.8 / 81.2% | **100.0 / 100.0 / 100.0%** | 100.0 / 100.0 / 100.0% | 100.0 / 100.0 / 100.0% | `18.0s` (`1.71×` slower) |
| **`dblock_simplex_ode_t2`** | **70.9 / 68.6 / 68.8%** | **100.0 / 100.0 / 100.0%** | **100.0 / 100.0 / 100.0%** | **100.0 / 100.0 / 100.0%** | **100.0 / 100.0 / 100.0%** | **`10.5s` (#1 Fastest!)** |

### Table 3: Curriculum-Free Ablation (`pilot_v4_s16_results.json`, Uniform `H in {1..8}` from Step 0, `25.0s/arm`)

When training samples $H \in \{1..8\}$ uniformly from step 0 with **zero curriculum** (`87.5%` of initial batches have $H \ge 2$), **`dblock_simplex_ode_t2` is the ONLY architecture out of all 7** that breaks through the saddle within `25.0s`:

| Arm (`uniform H=1..8`, `25s`) | ID `H=1` | ID `H=8` | OOD `H=29` | OOD `H=125` | Lyap `@H29, σ=0.75` |
|---|---:|---:|---:|---:|---:|
| `std_2l_ar` | 6.6% | 7.0% | 5.9% | 6.7% | 7.7% |
| `std_4l_ar` | 6.8% | 6.2% | 5.9% | 6.3% | 7.1% |
| `looped_bptt_kh` | 6.0% | 6.5% | 8.4% | 6.5% | 7.1% |
| `huginn_trunc4_kh` | 7.2% | 7.0% | 7.2% | 6.2% | 5.9% |
| `dblock_edm_ode_t2` | 6.7% | 6.2% | 6.5% | 6.2% | 7.5% |
| `dblock_simplex_2pass` | 8.3% | 7.8% | 6.7% | 5.4% | 6.2% |
| **`dblock_simplex_ode_t2`** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **95.1%** |

**Mechanistic explanation**: Because `dblock_simplex_ode_t2` projects every step onto the fixed sphere codebook $\mathrm{conv}(E)$ via `softmax(head(...)) @ E`, it has **no extra `128×128` output transition matrix (`out_proj`)** to co-learn from scratch (`281,856` vs `298,368` trainable params). As soon as `H=1` begins aligning `head` to `f(v)`, every higher depth `H=2..8` immediately receives valid discrete codebook states $E_v$ on the exact same manifold.

### Table 4: SNR-Matched Per-Step Lyapunov Noise Stability at OOD $H = 29$ (3-Seed Mean Accuracy)

| Arm | $\sigma = 0.00$ | $\sigma = 0.25$ (SNR 4) | $\sigma = 0.50$ (SNR 2) | $\sigma = 0.75$ (SNR 1.33) | $\sigma = 1.00$ (SNR 1:1) |
|---|---:|---:|---:|---:|---:|
| `std_2l_ar` | 6.3% | 6.3% | 6.7% | 6.3% | 6.5 ± 0.4% |
| `std_4l_ar` | 6.5% | 6.8% | 7.4% | 7.3% | 6.9 ± 1.1% |
| `dblock_simplex_2pass` | 7.4% | 7.5% | 7.3% | 7.2% | 6.7 ± 0.2% |
| `dblock_edm_ode_t2` | 14.3% | 14.4% | 13.5% | 11.2% | 6.9 ± 0.2% |
| **`dblock_simplex_ode_t2`** | **100.0%** | **99.9%** | **98.3%** | **89.3%** | **68.2 ± 7.2%** |
| `huginn_trunc4_kh` (progressive only) | 100.0% | 100.0% | 100.0% | 99.1% | **93.7 ± 1.1%** |
| `looped_bptt_kh` (progressive only, $6.1\times$ VRAM) | 100.0% | 100.0% | 99.8% | 98.7% | **93.8 ± 1.0%** |

### Table 5: Exact Group-Action Resonance in Test-Time Compute Scaling (Fixed Unseen $H=29$ Queries)

| Test-Time Steps $K$ | `std_2l_ar` | `dblock_edm_ode_t2` | `dblock_simplex_ode_t2` | Exact Algebraic Group Prediction on $S_{16}(\text{minC}\ge 7)$ |
|---:|---:|---:|---:|---|
| `K=1` | 7.2% | 7.0% | `7.23%` (`9.88 NLL`) | $29-1=28 \equiv 0 \pmod 7 \implies$ 7-cycle subset only |
| `K=4` | 7.2% | 6.4% | `0.00%` (`10.71 NLL`) | $29-4=25$ coprime to $\{7,8,9,16\} \implies$ **exact 0%** |
| `K=8` | 7.2% | 7.4% | `7.23%` (`9.94 NLL`) | $29-8=21 \equiv 0 \pmod 7 \implies$ 7-cycle subset only |
| `K=13` | 7.2% | 17.1% | `81.05%` (`2.03 NLL`) | $29-13=16 \implies$ **exact 16-cycle fraction (`81.05%`)** |
| `K=20` | 7.2% | 7.6% | `11.72%` (`9.45 NLL`) | $29-20=9 \implies$ **exact 9-cycle fraction (`11.72%`)** |
| **`K=29`** | 7.2% | 14.7% | **`100.00%` (`0.001 NLL`)** | **$K = H \implies$ exact match on 100% of all cycle types** |
| `K=45` | 7.2% | 15.6% | `81.05%` (`2.03 NLL`) | $45-29=16 \implies$ **exact 16-cycle wrap-around** |
| `K=59` | 7.2% | 6.0% | `0.00%` (`10.68 NLL`) | $59-29=30$ coprime to $\{7,8,9,16\} \implies$ **exact 0%** |

---

## 3. Formal Verification in Pure Rattle + AnTT (Zero `--unproved`, Zero Axioms)

Every experimental invariant and safety contract is formally proved in [`proofs/SimplexAttractorOod.antt`](proofs/SimplexAttractorOod.antt) and [`src/simplex_attractor_ood_rattle.rt`](src/simplex_attractor_ood_rattle.rt), compiled via `rattle theorem` $\to$ `rattle typing` $\to$ unconditional native `rattle verdict -O3 --no-fallback` ELF + cdylib (`results/simplex_attractor_ood_proof_receipt.json`):

| Verification Artifact / Gate | Result | SHA-256 / Receipt |
|---|---|---|
| `rattle theorem` + `rattle typing` | `PASS` (`rc=0`, `5.97s` + `2.63s`) | `unproved_flag_used: false`, `axioms_lines: 0` |
| Unconditional Native Verdict ELF (`simplex_attractor_ood_rattle.elf`) | `PASS` (`rc=0`, `63,368 B`) | `b1994c6dd57e9b02e9442d2d39fd9400e4946ff647b507f67faf5e550be668b8` |
| Pure Rattle `-O3 --no-fallback` cdylib (`libsimplex_attractor_ood_rattle.so`) | `PASS` (`132,928 B`, `7` `extern "C"` exports) | `9e77d0ebdb96b457a4fa1e9a155b079459988edf0a69a8611af21f87c538c244` |
| C11 `-std=c11 -O3 -Wall -Wextra -Werror` reference (`libsimplex_attractor_ood_c.so`) | `PASS` (`15,440 B`) | `8afb070b5f51f98118d72b6832757967c0eefb7b88496689765f63cde730ee27` |
| 3-Way Bit-Exact Parity (Python == Pure Rattle `-O3` == C11 `-Werror`) | **`43 / 43 PASS`** | All 7 foreign-caller-safe exports verified |
| Negative Soundness Mutants (`m1..m10`) | **`10 / 10 REJECTED`** (`rc=1`) | Overlap, bucket leak, ID-as-OOD, interm sup, CoT, ball escape, BPTT cap, inverted $K$, judge bypasses |
| Live Proved Judge Execution on Real 3-Seed GPU Results | **`7 / 7 PASS`** | `disj=1, ood(8->125)=1, outcome_only=1, norm_milli=11314<=11314, vram_o1(32,2,2)=1, ttc(723->10000)=1, depth_wall_win(10000 vs 719)=1` |
| Live `sm_75` Direct-SASS Driver (`rattle_gpu_full_isa_v2_proved.so`) | `128,946` launches (`2.11B` elems) | `so=a7fa3b211f...`, `Mode 0=3487c71db5...`, `Mode 6=1887753198...`, `max_diff=2.38e-07` |

---

## 4. Honest Scientific Scope, Trade-Offs & Limitations

1. **Synthetic algorithmic domain vs natural-language reasoning**: $S_{16}$ long-cycle permutation composition is a clean, shortcut-free formal test of serial multi-hop state tracking and depth extrapolation, not general open-ended natural-language reasoning. On plain WikiText-2 LM, shallow `std_2l_ar` still outperforms recurrent architectures; combining Simplex-Projected recurrence with standard parallel layers (or adaptive halting) for mixed language + reasoning workloads remains open future work.
2. **Known-horizon $K=H$ vs adaptive halting**: In this study, iterative models run $K=H$ steps at evaluation (with $K=1..59$ ablated in Table 5). Learning an automatic halting / ACT head so the model determines when to stop without external step count $K$ is an important next step.
3. **Extreme-noise trade-off at $\sigma = 1.00$**: While `dblock_simplex_ode_t2` beats legacy EDM (`68.2%` vs `6.9%` at $\sigma=1.00$), runs fastest (`30.95 ms/step`), uses the lowest $O(1)$ VRAM (`72.5 MiB`, `6.1×` less than Full BPTT), converges `1.7–2.3×` faster in wall-clock, and is the **only** model to converge curriculum-free from uniform `H=1..8`, once aided by the progressive schedule, continuous `huginn_trunc4_kh` and `looped_bptt_kh` reach higher $\sigma=1.00$ accuracy (`93.7–93.8%` vs `68.2%`) by leveraging unconstrained orthogonal subspaces in $\mathbb{R}^{128}$ (whereas `dblock_simplex_ode_t2` used a fixed random sphere codebook $E$ with temperature $\tau=1.0$ and $r=0.05$). Making $E$ orthogonal (equiangular tight frame) or sharpening $\tau < 1$ is a clear follow-up hypothesis.
4. **Formal proof TCB boundary**: Pure Rattle + AnTT formally proves the 7 data-disjointness, OOD separation, outcome-only, Simplex norm-ball invariance, $O(1)$ gradient-cap, TTC gain, and fail-closed judge contracts (`ZERO --unproved`, `0` axioms) plus the direct-SASS Mode 0/6 cubin kernels. PyTorch CUDA attention/GEMM kernels, CUDA runtime/driver, and SGD optimization remain outside the proved kernel.

---

## 5. Reproducibility & Verified Checkpoints

All 21 `weights_only=True` PyTorch checkpoints (`27,713,409 bytes` / `26.43 MiB`, verified 21/21 exact byte + SHA-256 match in [`results/CHECKPOINTS-SHA256.json`](results/CHECKPOINTS-SHA256.json)) are published on both Hugging Face repositories under `multihop-ood-simplex-attractor-20261226/checkpoints/`:

```bash
# Reproduce full 7-arm x 3-seed GTX 1650 benchmark (progressive schedule):
python3 scripts/run_multihop_ood_study.py --mode full --schedule progressive --budget 30.0

# Reproduce curriculum-free uniform H=1..8 ablation (Pilot v4):
python3 scripts/run_multihop_ood_study.py --mode pilot --schedule uniform --budget 25.0

# Reproduce Pure Rattle + AnTT proofs, 43/43 3-way parity, and 10/10 negative mutants:
python3 scripts/run_simplex_attractor_proofs.py
```
