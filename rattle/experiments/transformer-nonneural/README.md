# Transformer vs. Classical Non-Neural Function Classes (`rattle/experiments/transformer-nonneural`)

Formal Rattle contract proofs (`11 #[total]` functions checked by `compiler theorem` + `compiler typing`, `4/4` negative-control mutants rejected) + native `-O3` FFI library (`librattle_tf_equiv.so`) answering:

> *If Transformer neural networks are universal function approximators, what non-neural mathematical function class is closest to a Transformer?*

## Main Result

- **Single self-attention head (on RMSNorm / LayerNorm sphere):** algebraically **identical** to **Gaussian RBF Nadaraya-Watson kernel regression** (1964) with context tokens acting as dynamic support points (`max |Attn - NW_RBF| = 2.88e-12` across 900 float64 trials).
- **Full multi-layer Transformer block:** **1-step Nadaraya-Watson kernel regression alone is provably too weak** because it is strictly trapped inside the convex hull `[min v_j, max v_j]` (Theorem 3, `nw_convex_hull_trap_3`). Adding a pointwise continuous piecewise-linear (CPWL / tropical) spline reaction step strictly escapes the convex hull (Theorem 5, `cpwl_spline_relu_escape`).
- **Closest classical non-neural twin to a full Transformer:** **Iterated Nadaraya-Watson Kernel Smoother + Pointwise CPWL Spline Reaction** — equivalently, a **Lie-Trotter operator-splitting discretization of a Nonlocal Reaction-Diffusion / Mean-Shift PDE** (Attention = nonlocal kernel transport; FFN = local CPWL spline reaction; residual layers = Euler time-stepping).

## Formally Checked Rattle Contracts (`tf_nonneural_core.rt`)

| Contract (`#[total]`) | What it proves | Negative Mutant Rejected |
| --- | --- | --- |
| `abs_diff_sq`, `sphere_dot_rbf_gap_2d` | On any sphere `||q||^2 = ||k||^2 = r2`, `||q - k||^2 + 2<q,k> == 2*r2` (Attention === Gaussian RBF NW) | `mutant1_wrong_sphere_coef.rt` (`rc=1`) |
| `kernel_shift_ratio_invariance` | Common positive scaling `s = exp(c)` preserves exact softmax/NW probability ratios | — |
| `nw_convex_hull_trap_3`, `nw_constant_preserve_3` | Any 3-point NW average with non-negative weights (`W > 0`) stays trapped in `[vmin, vmax]` and preserves constants | `mutant2_convex_hull_tight.rt` (`rc=1`) |
| `cpwl_spline_relu_escape`, `tropical_max3` | Residual CPWL spline `x + max(0, slope*x - knot)` strictly escapes `vmax` (`result > vmax`) | `mutant3_no_reaction_escape.rt` (`rc=1`) |
| `dynamic_context_routing_gap` | Context-conditioned NW retrieval yields exact separation `(w_hi - w_lo)*(v_b - v_a) > 0` invariant to runtime value changes | `mutant4_broken_routing_flip.rt` (`rc=1`) |
| `poly3_exceeds_bound` | Unnormalized cubic polynomials exceed any linear bound `B < x` (`x >= 2`), unlike normalized kernel simplex weights | — |
| `operator_split_block_step`, `multihop_2step_lookup` | Exact Lie-Trotter operator-splitting growth envelope `[x, 2*x_max + s_max]` and 2-hop pointer composition | — |

## Empirical Separation Summary (Turing `sm_75`, Non-Proof Execution Results)

100,000 randomized differential checks against `-O3` `librattle_tf_equiv.so` (`0` mismatches), plus matched held-out comparisons across 6 function classes:

| Function Class | R1: Zero-Shot In-Context Recall (`R^2`) | R2: Convex-Hull Escape (`R^2`) | Real Held-Out Text Context (`R^2` / cos) |
| --- | ---: | ---: | ---: |
| 2-Layer Transformer (reference) | `+0.9466` | `+0.9344` | `+0.7015` / `0.7898` |
| **Iterated NW Kernel + CPWL Spline (Operator Splitting)** | **`+0.9784`** | **`+0.9886`** | **`+0.6931` / `0.7884`** |
| 1-Step Gaussian Nadaraya-Watson | `+1.0000` | **`-2.0206`** *(trapped)* | `+0.5881` / `0.7280` |
| Pointwise CPWL Spline (no kernel routing) | `+0.0882` | `+0.0958` | `+0.6808` / `0.7800` |
| Static RBF Kernel Ridge (Mercer RKHS) | `-0.1698` | `-0.1861` | `+0.6782` / `0.7754` |
| Multivariate Degree-2 Polynomial Ridge | `-0.0312` | `-0.0343` | `+0.6523` / `0.7650` |

## Scope & Limits

- Passing `compiler theorem` + `compiler typing` applies **only** to the integer/fixed-point contracts in `tf_nonneural_core.rt` under Rattle's TCB.
- The floating-point sphere equivalence check, neural/kernel benchmarks, and `compiler link --unproved` FFI shared library wrapper are empirical execution results, not whole-program proofs.
- On 2-hop pointer composition (`R3`), 800 training steps was insufficient for either the 2-layer Transformer (`R^2 = +0.108`) or the 2-step operator-splitting model (`R^2 = +0.185`) to fully converge, though both outperformed 1-step NW (`-1.532`).
