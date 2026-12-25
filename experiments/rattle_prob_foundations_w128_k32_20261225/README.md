# Rattle First-Principles Probability/KL/Jensen Foundations (`0` Axioms) & 3-Seed `W=128, K=32` GPU Improvement Pass

Combines two verified milestones:
1. **First-Principles Zero-Axiom Probability, Expectation, Gibbs-KL & Jensen Foundations** ([`ProbInfoTheoryFoundations.antt`](ProbInfoTheoryFoundations.antt)): proves probability simplex normalization, convex mixture closure, expectation monotonicity & range containment, Gibbs' inequality → KL divergence non-negativity (`KL ≥ 0`), $\chi^2$ non-negativity, general supporting-tangent & quadratic Jensen's inequality, ELBO/NELBO upper-bound decomposition, asymmetric interval dominance, and mandatory abstention directly from exact `ℚ` & `ℕ` definitions with **zero unverified axioms**.
2. **3-Seed `W=128, K=32` Rattle Improvement Pass & Stability Ablations** ([`run_gpu_w128_k32_rattle_pass.py`](run_gpu_w128_k32_rattle_pass.py)): directly addresses the wider `W=128, K=32` DiffusionBlocks late-training regression on physical `NVIDIA GeForce GTX 1660 SUPER` under strict **30.0 s inclusive wall-clock** per seed (`3` seeds, BOS-matched WikiText-2 bytes, `T = 64`, `8,080` proved `sm_75` Mode 6 direct-SASS launches).

## Verified Binary & Compiler Receipts

| Artifact | Size | SHA-256 | Verification Properties |
|---|---:|---|---|
| `rattle_prob_foundations_proved.elf` | `63,352` B | `3581dee8a11e929c388edad790db2efae327fbf75774f96f45c7d79666429a35` | `0` axioms (`axioms_file_emitted=False`), `statically linked` (`0` `libc`), `0` `--unproved`, `RC=0` (`1.04 ms`), live W128 K=32 outcomes certified |
| `rattle_prob_foundations_proved.so` | `131,296` B | `ae256aa2ce9a3ab4fc6dbbbcad55539d11276049fa4dda7154c42c7f57b122a7` | `0` `--unproved`, `4` verified C-ABI exports, `selftest_rc=0` |

## Live 3-Seed `W=128, K=32` Inclusive Wall-Clock Results (`30.0 s` / seed, `NVIDIA GeForce GTX 1660 SUPER`)

| Arm (`W=128, K=32, T=64`) | Params | Mean Steps | Peak VRAM | Eval Tax | Mean Best bpb | **Mean Final bpb (`±95% CI`)** | Mean Drift | Max `‖head‖₂` | Incl. `t@3.30 / t@3.10` | Rattle Cert |
|---|---:|---:|---:|---:|---:|---|---:|---:|---|---|
| `w128_std_32L` | `4,280,576` | `500` | `328.7` MB | `0.41s` | `2.7661` | **`2.7661 ± 0.0093`** | `+0.0000` | `14.16` | `10.11s` / `15.10s` | — |
| `w128_loop_k32_bptt` | `333,312` | `491` | `291.4` MB | `0.45s` | `2.8079` | **`2.8079 ± 0.0132`** | `+0.0000` | `14.79` | `10.11s` / `15.10s` | — |
| `w128_dblock_raw_1pass` | `395,392` | `3410` | `53.4` MB | `0.06s` | `7.7274` | **`16.5506 ± 3.7222`** | `+8.8232` | `22.43` | not hit / not hit | `31` |
| `w128_dblock_rattle_e4_1pass` | `395,392` | `3113` | `52.8` MB | `0.06s` | `2.8060` | **`2.8060 ± 0.0128`** | `+0.0000` | `10.00` | `8.35s` / `15.01s` | `0` |
| `w128_dblock_rattle_flow_k32` | `378,880` | `1925` | `81.3` MB | `1.23s` | `2.4799` | **`2.4799 ± 0.0378`** | `+0.0000` | `10.00` | `5.22s` / `5.22s` | `0` |

### Pairwise 95% CI Interval-Dominance Verdicts (`rattle_decide_interval_with_abstention`)

| Pairwise Comparison (`A` vs `B`) | `A` 95% CI (bpb) | `B` 95% CI (bpb) | Rattle Verdict |
|---|---|---|---|
| `flow_k32_vs_loop_k32_bptt` | `[2.4421, 2.5177]` | `[2.7947, 2.8211]` | `1` (`A_STRICTLY_BETTER`) |
| `flow_k32_vs_std_32L` | `[2.4421, 2.5177]` | `[2.7568, 2.7754]` | `1` (`A_STRICTLY_BETTER`) |
| `e4_1pass_vs_loop_k32_bptt` | `[2.7932, 2.8188]` | `[2.7947, 2.8211]` | `3` (`ABSTAIN_OVERLAP`) |
| `e4_1pass_vs_raw_1pass` | `[2.7932, 2.8188]` | `[12.8284, 20.2728]` | `1` (`A_STRICTLY_BETTER`) |
| `flow_k32_vs_e4_1pass` | `[2.4421, 2.5177]` | `[2.7932, 2.8188]` | `1` (`A_STRICTLY_BETTER`) |

## Isolated `W=128, K=32` Stability Ablations (`seed=101`, `15.0 s` Inclusive Wall-Clock)

| Ablation Variant | Steps | Best bpb | **Final bpb** | Drift | `‖head‖₂` | Codebook Max `|cos|` |
|---|---:|---:|---:|---:|---:|---|
| `abl_full_rattle_e4` | `1553` | `3.0025` | **`3.0025`** | `+0.0000` | `10.00` | `0.2409` (`frozen=1`) |
| `abl_drop_welch_freeze` | `1468` | `3.0920` | **`3.0920`** | `+0.0000` | `10.00` | `0.5372` (`frozen=0`) |
| `abl_drop_wce_guard` | `1963` | `4.9008` | **`4.9008`** | `+0.0000` | `10.00` | `0.2409` (`frozen=1`) |
| `abl_drop_anchor_smax` | `1549` | `5.6324` | **`5.6394`** | `+0.0070` | `10.00` | `0.2409` (`frozen=1`) |
| `abl_drop_cosine_headcap` | `1629` | `2.9137` | **`2.9137`** | `+0.0000` | `40.70` | `0.2409` (`frozen=1`) |

## Fail-Closed Adversarial Mutants (`10/10` Rejected, `80.29s`)

| Mutant | Kind | Injected Fault | Compiler Verdict | Time |
|---|---|---|---|---:|
| `m01_allow_unnormalized_simplex` | `rt` | Allow sub-normalized probability vector (sum < 1) as valid simplex | `RC=1` (`theorem_emitted=False`) | `7.68s` |
| `m02_break_abstention_claim_winner_on_overlap` | `rt` | Claim A strictly wins instead of abstaining on overlapping intervals | `RC=1` (`theorem_emitted=False`) | `7.87s` |
| `m03_allow_inverted_interval_dominance` | `rt` | Allow inverted interval [la > ua] to produce a winner verdict | `RC=1` (`theorem_emitted=False`) | `8.52s` |
| `m04_break_strict_interval_tie` | `rt` | Claim strict dominance when U_A == L_B | `RC=1` (`theorem_emitted=False`) | `7.82s` |
| `m05_drop_w128_drift_guard` | `rt` | Drop late-training drift tolerance check on W128 K=32 | `RC=1` (`theorem_emitted=False`) | `8.23s` |
| `m06_drop_w128_head_norm_cap` | `rt` | Drop ||head||_2 <= 10.0 stability cap on W128 K=32 | `RC=1` (`theorem_emitted=False`) | `7.85s` |
| `m07_drop_w128_welch_codebook_gate` | `rt` | Drop frozen Welch codebook gate on W128 K=32 | `RC=1` (`theorem_emitted=False`) | `8.17s` |
| `m08_drop_w128_bptt_beat_gate` | `rt` | Drop BPTT beat certification requirement on W128 K=32 | `RC=1` (`theorem_emitted=False`) | `7.57s` |
| `m09_spec_false_strict_positive_kl` | `spec` | Claim impossible KL >= 1 instead of KL >= 0 (violated when p == q) | `RC=1` (`theorem_emitted=False`) | `7.89s` |
| `m10_spec_false_reversed_gibbs_dominance` | `spec` | Attempt to prove invalid reversed AR < NELBO => AR < true_diff from Gibbs | `RC=1` (`theorem_emitted=False`) | `8.63s` |

## Scope Limits & TCB Boundaries

- **Machine-checked in Rattle + AnTT (zero axioms)**: all 12 theorems in `ProbInfoTheoryFoundations.antt` (simplex bounds, convex mixture closure, expectation monotonicity/range, Gibbs `KL ≥ 0`, $\chi^2 ≥ 0$, general supporting-tangent & quadratic Jensen, ELBO upper bound, asymmetric dominance, interval trichotomy/abstention, W128 drift certification) plus all Rattle runtime contracts.
- **Empirical / TCB boundaries**: live GPU measurements are scoped to `W = 128`, `K = 32`, `T = 64` byte-level WikiText-2 (`0.38M–4.3M` params, `30.0 s` inclusive wall-clock × `3` seeds on GTX 1660 SUPER); PyTorch/CUDA execution and larger subword LLM scaling remain empirical/TCB.
