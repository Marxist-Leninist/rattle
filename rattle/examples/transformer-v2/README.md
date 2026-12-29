# Rattle Transformer v2 — Pure-Rattle CPU Improvement Pass (Zero FFI)

> **Naming distinction:** **Rattle v2** (`struct RattleV2` in `src/model_v2.rt`) is the modernized pure-Rattle causal Transformer neural network itself, built and verified with our newly released ScAGI/Rattle native Windows `-O3` toolchain (`v2026.12.29-gpu-win-linux`, `D:\SG\rattle-dist-20261229\rattle-windows-x86_64`). All prior baselines (`..\rattle-transformer`, `..\rattle-transformer-gpu`, `..\rattle-transformer-lm`, `..\rattle-transformer-lm-v2`) remain untouched.

## What Changed Over Rattle v1

| Component | Rattle v1 (`..\rattle-transformer`) | Rattle v2 (`.\rattle-transformer-v2`) |
| --- | --- | --- |
| Normalization | Pre-LayerNorm + bias (`eps=1e-5`) | Pre-**RMSNorm** (bias-free, `eps=1e-6`) + per-head **QK-RMSNorm** |
| Position Encoding | Learned absolute `pos_emb` (fixed length, cannot extrapolate) | **RoPE** (Rotary Position Embeddings on $Q, K$; zero positional params, extrapolates zero-shot to longer sequences) |
| Feed-Forward Path | 2-matrix SiLU FFN with bias | Bias-free **SwiGLU** (`down(silu(gate(x)) * up(x))`) |
| Embeddings / Head | Untied `tok_emb` + `w_lm` + `b_lm` | **Weight-tied** `tok_emb == lm_head` (fewer params, shared geometry) |
| Decoding | Full-prefix recomputation every token | Incremental **KV-Cache** (`7.49×` faster 16-tok decode, `0.000e0` bit-exact diff) |
| Optimization | Plain Adam (constant `lr=0.01`, `wd=0`, no clip) | Decoupled **AdamW** (2D weights only, zero decay on 1D norms) + **Linear Warmup + Cosine LR Decay** + **Global L2 Grad Clip** (`1.0`) |
| Checkpointing | None | Deterministic IEEE-754 binary **save & reload** (`0.000e0` bit-exact round-trip) |
| Evaluation | 4 memorized toy sequences only (no held-out test) | Direct v1-vs-v2 A/B on exact 4-seq task **plus** In-Context Associative Recall (`2,048` train / `256` held-out ID val / `256` zero-shot length-OOD val, `0` overlap) |
| FFI | `0 foreign` (pure Rattle `f64`) | `0 foreign` (100% pure Rattle `f64`) |

## Verified Results (`results/run_v2_all.log`)

### 1. Verification Suite (`11/11` passed + `cargo-rattle test` `3/3` passed)
- Causal masking (`v2_causal_mask_weights`, `v2_causal_future_perturbation`, `v2_causal_prefix_truncation`, `v2_causal_backward_no_leak`): `max_upper = 0.000e0`, `max_row_sum_err = 3.331e-16`, `max_past_logit_diff = 0.000e0`, `max_future_tok_grad = 0.000e0`.
- **100% exhaustive central FD gradient checks** ($h = 10^{-6}$, `atol=1e-8`, `rtol=1e-5`) across all `320/320` params of compact 2-layer `RattleV2` (verifying RMSNorm, QK-Norm, RoPE, causal attention, SwiGLU, and weight-tied embeddings):
  - All-position CE: `max_abs = 4.045e-10`, `max_rel = 8.484e-7`
  - Query-only CE: `max_abs = 6.785e-10`, `max_rel = 1.459e-6`
  - Full 4,592-param model (160 samples): `max_abs = 5.352e-10`, `max_rel = 2.523e-6`
- Steepest-descent Taylor check: `ratio = 0.999664`.
- **KV-Cache exact equivalence**: `max_logit_diff = 0.000e0`, `rollout_exact = true`.
- **Binary checkpoint round-trip**: `max_param_diff = 0.000e0`, `max_logit_diff = 0.000e0`.
- **Dataset split zero-leakage**: `train=2048, val_id=256, val_ood=256, overlaps=(0,0,0)`.

### 2. Benchmark 1 — Direct A/B on Exact v1 Toy 4-Sequence Task (`V=8, T=7, 28 targets`, `ln 8 = 2.079442`)

| Arm | Params | Initial → Final Loss | Reduction | Final `grad_L2` | `||Δθ||₂` | `max|logit|` | Accuracy | 250-Step Time |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **v1 Baseline** (`LayerNorm + pos_emb + SiLU + Adam`) | `4,728` | `2.153422 → 0.000705` | `3,056.23×` | `0.002001` | `6.881607` | `9.677` | `28/28 (100%)` | `115 ms` |
| **v2 Sharp** (`RMSNorm + RoPE + QK-Norm + SwiGLU + tied, wd=0`) | **`4,592`** (`-136`) | `2.270591 → 0.000306` | **`7,413.40×`** | **`0.001011`** | `9.836048` | `10.974` | `28/28 (100%)` (by step ≤30) | `154 ms` |
| **v2 Regularized** (`same v2 + AdamW wd=0.12`) | **`4,592`** (`-136`) | `2.270591 → 0.001452` | `1,563.56×` | `0.004420` | `7.272498` | **`8.977`** | `28/28 (100%)` | `137 ms` |

- **Autoregressive rollouts**: `4/4` exact (uncached == KV-cached); 16-token decode (`500×`): `443 ms` uncached vs **`59 ms` KV-cached (`7.49×` faster)**.
- **Checkpoint round-trip**: `checkpoints/rattle_v2_toy.bin` reloaded with `loss_diff = 0.000e0`.

### 3. Benchmark 2 — True Algorithmic Generalization: In-Context Associative Recall (`V=17`, 516,096 distinct sequences)

Task: `k1 v1 k2 v2 k3 v3 ? k_q -> v_q` (8 keys `A..H`, 8 values `0..7`; chance = `12.50%`, $\ln 8 = 2.079442$). Trained on `2,048` unique sequences (`0.40%` of the sequence space) for `50` epochs (`1,600` steps, `batch_size=64`), evaluated on `256` never-seen ID sequences (`T=8`) and `256` never-seen **4-pair Length-OOD sequences** (`T=10`):

| Model | Params | Epoch 5 Held-Out ID Val | Final Held-Out ID Val (`T=8`) | Final **Zero-Shot Length-OOD (`T=10`, 4 pairs)** |
| --- | ---: | --- | --- | --- |
| **Rattle v1** (`LayerNorm + pos_emb[8] + SiLU + Adam`) | `10,625` | `39.5%` (loss `1.2447`) | `100.00%` (loss `0.0002`, ECE `0.0002`) | **UNSUPPORTED** (`pos_emb` fixed at `T=8`) |
| **Rattle v2** (`RMSNorm + RoPE + QK-Norm + SwiGLU + tied + AdamW`) | **`9,768`** (`-857`) | **`78.1%`** (loss `0.5013`, **~2× faster circuit formation**) | **`100.00%`** (loss `0.0000`, ECE `0.0000`, `256/256`) | **`94.92%`** (`243/256` exact; peaked `95.3%` at ep 30, loss `0.4930` at ep 15) |

## Exact Build & Run Commands (PowerShell 5.1)

```powershell
$r = 'D:\SG\rattle-dist-20261229\rattle-windows-x86_64'
$p = 'C:\Users\Home\OneDrive\Documents\Skydive\rattle-transformer-v2'
Set-Location $p
& "$r\cargo-rattle.exe" check
& "$r\cargo-rattle.exe" build --release
& "$r\cargo-rattle.exe" test
& "$p\target\release\rattle_transformer_v2.exe" all   # or: test | toy | recall
```

## Formally Proved Pure-Rattle Core (`proved_core/`) — Native Windows MIR Verdict (0 Foreign Axioms)

Alongside the full float training implementation (`src/`), [`proved_core/`](proved_core/) isolates and formally verifies the key indexing, memory-bound, and architecture-sizing invariants of Rattle v2 (`stride_step`, `causal_attn_index`, `rope_even_offset`, `rope_odd_offset`, `kv_cache_offset`, `rattle_v2_param_count`, and `main`) directly on Windows 11 with **zero WSL, zero Bazel, and 0 foreign axioms**:

```powershell
python rattle\bootstrap\windows_prove.py `
  --rattle <path-to>\rattle.exe `
  --work-dir build\windows-prove `
  --threads 8 prove `
  --crate provedcore=rattle\examples\transformer-v2\proved_core `
  --output rattle\examples\transformer-v2\proved_core\provedcore.verdict.txt
```

- **Positive proof**: Produces [`proved_core/provedcore.verdict.txt`](proved_core/provedcore.verdict.txt) via `rattle.exe verdict --target x86_64-windows` (`assumed, and not proved: none (0 foreign functions)`).
- **Negative mutant verification (`2/2` rejected)**: Mutating `causal_attn_index`'s postcondition to `result < 10` or corrupting `p_toy == 4592` to `4593` in `main` both fail `rattle.exe theorem --target x86_64-windows` (`exit 1`, no verdict written).
- **Honest scope boundary**: As stated verbatim in `provedcore.verdict.txt`, a Windows MIR verdict proves that the program's **MIR** satisfies `main`'s contract; it does **not** prove the x86-64 Windows backend, PE linker, runtime, Windows OS, or the bytes of any `.exe`. The full floating-point training executable (`src/*.rt`, `103` `no-contract` functions) remains compiled with `--unproved`.

## Honest Limitations & Proof Status

- The full floating-point training binary (`src/*.rt`, `0 foreign`, `103` `no-contract` functions) is built with `--unproved` on `x86_64-windows`.
- `proved_core/` (`7` contracted functions, `0 foreign`) has a machine-checked **Windows MIR verdict** (`rattle verdict --target x86_64-windows`), which covers the MIR only and explicitly excludes the x86-64 Windows backend, linker, runtime, OS, and `.exe` bytes.
- On Benchmark 2, training with `320` examples (initial diagnostic run) caused both v1 and v2 to memorize (`100%` train vs `45–48%` val), whereas `2,048` examples (`0.40%` of the sequence space) crossed the induction-head sample threshold cleanly (`100%` held-out ID, `94.92%` zero-shot 4-pair length-OOD on v2). Notice that continuing to epoch 50 after hitting `0.0000` train loss slightly sharpened OOD logits (`max|logit| 11.93 -> 18.21`, OOD loss `0.4930 -> 0.7339` while holding `94.9%` accuracy) — early stopping around epoch 15–30 gives the sharpest OOD calibration.
