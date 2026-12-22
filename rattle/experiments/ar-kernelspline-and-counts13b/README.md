# Pure Non-Neural Rattle AR KernelSpline LM & Ivy-Bridge-Safe 13B Counts Inference Kernels

Two formally verified Rattle core suites (`20 #[total]` theorems proved via `compiler theorem` + `compiler typing`, `7/7` negative-control mutants rejected) paired with native `-O3` C engines:

## 1. `ar-kernelspline/` — 100% Non-Neural, Zero-Backprop Autoregressive LM
- **Mathematical form:** 2-step Lie–Trotter operator-splitting discretization of a nonlocal Nadaraya–Watson kernel smoother + analytical 3-segment Continuous Piecewise-Linear (CPWL / Tropical) spline reaction (`0` neural parameters, `0` gradient steps, `0` backprop).
- **Formal proofs (`ar_ks_core.rt`):** 10 `#[total]` theorems (suffix kernel distance monotonicity, non-parametric evidence kernel boundedness & zero suppression, 2- and 3-source simplex convex-hull preservation, 3-segment analytical CPWL boundary continuity, strict convex-hull escape above knot `k2`, confidence-margin zero-tie gate, zero-shot in-context recall strict gain, Lie–Trotter mass envelope, deterministic byte argmax tie-breaking). 4/4 negative mutants rejected.
- **Honest UTF-8 English prose benchmark (TinyShakespeare, 90/10 split, 40,000 held-out UTF-8 bytes, `zero_byte_fraction = 0.0`):**
  - Unigram: `4.8193 bpb` (ppl `28.23`, top-1 `15.10%`)
  - 6-gram Add-alpha Markov: `4.6019 bpb` (ppl `24.28`, top-1 `54.69%`, unseen `'Zorvantis'` `6.8117 bpb`, `2/9` hits)
  - 1-Step Corpus NW Smoother: `2.5585 bpb` (ppl `5.89`, top-1 `55.02%`, unseen `'Zorvantis'` `6.1302 bpb`, `2/9` hits)
  - Corpus NW + Analytical CPWL Reaction (1-step): `2.5178 bpb` (ppl `5.73`, top-1 `55.02%`)
  - **2-Step Lie–Trotter KernelSpline (0 params, 0 grad steps, 6.47s CPU fit):** **`2.3445 bpb`** (ppl **`5.08`**, top-1 **`56.62%`**, `8,794 B/s` CPU; unseen `'Zorvantis'` **`0.1864 bpb`**, **`9/9` exact hits**)
  - Reference 4-layer 1.9M-param Byte Transformer (600 AdamW steps, 34.7s GPU, same split): `2.4464 bpb` (ppl `5.45`, top-1 `48.75%`, unseen `'Zorvantis'` `5.6588 bpb`, `2/9` hits)
- **Honest scope limits:** The Rattle proofs cover the arithmetic/simplex/CPWL/tie-breaking core primitives (not the C hash table or floating-point `exp`/`pow` calls). Larger/longer-trained neural Transformers surpass `2.34 bpb` on English prose via learned semantic generalization, and high-copy dynamic NW prompts can loop verbatim without repetition penalties.

## 2. `counts13b-i5/` — Ivy-Bridge-Safe Rattle Inference Core for 13B CNTFLAT1
- **Formal proofs (`counts13b_core.rt`):** 10 `#[total]` theorems covering `CNTFLAT1` 13B header/tail integrity, zstd frame metadata bounds & stride alignment, overflow-free binary-search midpoint & progress, cross-block span start & width gating, total lexicographic comparator, absolute-discounted count positivity (`beta = 0.35`), convex backoff probability blending, deterministic top-K tie-breaking across 201k tokens, and order backoff termination. 3/3 negative mutants rejected.
- **Target ISA check:** Both `-O3` `librattle_counts13b.so` and `-march=ivybridge -mno-avx2 -mno-fma -mno-bmi -mno-bmi2` `libcounts13b_rattle_engine.so` verified with `0` non-Ivy-Bridge instructions (`objdump -d`).
