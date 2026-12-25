# Rattle Formal Cross-Table Likelihood-Bound Comparability & Exact Bridge Engine (`0` Axioms, `0` `libc`, `0` `--unproved`)

Makes Rattle **explicitly metric-bound and scale-regime aware** so it statically blocks invalid cross-table comparisons (such as comparing Exp A exact causal AR `bpb` directly against Exp B continuous-time absorbing-mask NELBO `bpb`, or extrapolating small `0.2M–2.2M, T = 64, 12–15 s` runs to LLM scale), **and formally proves & executes exact mathematical bridges** that restore sound, two-sided, apples-to-apples comparisons across tables.

## The Mathematical Bridges Proved in AnTT & Rattle

1. **Why Naive Cross-Table Comparison Fails (Asymmetric Upper-Bound Law)**:
   - For absorbing-mask diffusion, $\text{NLL}_{\text{true}}(x) \le \mathcal{L}_{\text{NELBO}}(x) = \text{NLL}_{\text{true}}(x) + \Delta_{\text{var}}(x)$ with $\Delta_{\text{var}} \ge 0$.
   - **One-sided dominance IS sound**: if $\mathcal{L}_{\text{NELBO}}^{\text{diff}} < \text{NLL}_{\text{exact}}^{\text{AR}}$, then $\text{NLL}_{\text{true}}^{\text{diff}} < \text{NLL}_{\text{exact}}^{\text{AR}}$ (`thm-asymmetric-ub-dominance-sound`).
   - **Reversed comparison is UNSOUND**: observing $\text{NLL}_{\text{exact}}^{\text{AR}} < \mathcal{L}_{\text{NELBO}}^{\text{diff}}$ does NOT prove AR beats diffusion in true NLL without an upper bound on $\Delta_{\text{var}}$ (`thm-reversed-ub-comparison-unsound-witness`: `3.00 < 2.80 + 0.40` even though `2.80 < 3.00`!). Rattle fails closed with `verdict = 3 (INCONCLUSIVE_BOUND_OVERLAP)`.
2. **Exact Combinatorial Identity (`CT-NELBO == AO-ARM`)**:
   - In continuous-time absorbing-mask diffusion, Beta integration over $t \in [0, 1]$ weights every subset $S$ of size $k$ by $\frac{1}{T \binom{T-1}{k}}$, proving $\mathcal{L}_{\text{NELBO}}^{\text{CT}}(x) \equiv \mathbb{E}_{\pi \sim \text{Unif}(S_T)}[\text{NLL}^{(\pi)}(x)]$ (`thm-beta-comb-identity-ao-arm-t4`, `thm-ao-arm-exact-order-decomposition`).
3. **Bridge 1 — Exact Left-to-Right Chain-Rule Density (`NLL_L2R`, `kind = 0`)**:
   - Evaluating any absorbing-mask denoiser sequentially at $\pi = \mathrm{id}$ yields $q_{\theta,\mathrm{id}}(x) = \prod_{t=0}^{T-1} p_\theta(x_t \mid x_{<t}, [\text{MASK}]_{\ge t})$, a **normalized exact probability density** ($\sum_x q_{\theta,\mathrm{id}}(x) = 1$, zero variational gap, deterministic $\epsilon_{\text{MC}} = 0$).
4. **Bridge 2 — Exact $K$-Order Mixture Density (`NLL_mix^(K)`, `kind = 1`)**:
   - For any fixed set of $K$ permutations $\pi_1, \dots, \pi_K$ chosen independently of $x$, $p_{\text{mix}}^{(K)}(x) = \frac{1}{K} \sum_{j=1}^{K} q_{\theta,\pi_j}(x)$ is an **exact normalized probability distribution** ($\sum_x p_{\text{mix}}^{(K)}(x) = 1$) that strictly tightens $\mathcal{L}_{\text{NELBO}}^{\text{CT}}$ by Jensen's gap (`thm-k-order-mixture-strictly-tighter-than-nelbo`) while staying within $\frac{\log_2 K}{T} \le 0.0782$ bpb of the best order at $K = 32, T \ge 64$ (`thm-k32-mixture-overhead-bounded-t64`).
5. **Bridge 3 — Universal Bridge Completeness & Scale-Extrapolation Guard**:
   - `verify_universal_bridge_restores_comparability` proves across ALL `u64` metric kinds that bridging onto exact normalized densities restores decisive two-sided verdicts (`result ∈ {1, 2}`).
   - `check_scale_extrapolation_guard` blocks LLM-scale claims whenever `params < 10M`, `T < 512`, `train_sec < 300 s`, or `seeds < 3` (`bitmask = 15` on `0.2M–2.2M, T = 64, 15 s` runs).

## Verified Binary & Compiler Receipts

| Artifact | Size | SHA-256 | Verification Properties |
|---|---:|---|---|
| `rattle_metric_bridge_proved.elf` | `63,352` B | `576095d79ae30ad9bd69fa37b44811595d5ead8c5383a3381259b3d29f3ed604` | `0` axioms (`axioms_file_emitted=False`), `statically linked` (`0` `libc`), `0` `--unproved`, `RC=0` (`1.18 ms`), live GPU verdicts certified |
| `rattle_metric_bridge_proved.so` | `134,272` B | `fe8e39f13e99388c4d324907909ad5ce824075f9f807cc29df312e71669c33bb` | `0` `--unproved`, `8` verified C-ABI exports, `selftest_rc=0` |

## Live Physical GPU Cross-Table Bridge Results (`NVIDIA GeForce GTX 1660 SUPER`)

All 4 models were trained for `15.0 s` on frozen WikiText-2 bytes (`T = 64`, `vocab = 256`) defining exact joint distributions over the **identical** `T = 64` byte block `x[0..63]` (BOS-matched so zero conditioning mismatch exists; `Exp A`, `Exp B1`, `Exp B2` have identical `592,640` params; `Exp C` executed `1,033` proved `sm_75` Mode 6 direct-SASS launches):

| Model | Params | 15s Steps | Raw `CT-NELBO (1/t)` (`±95% CI`) | Exact `AO-ARM (K=32)` (`±95% CI`) | `|CT - AO|` Identity Diff | **Bridge 1: Exact `Mix32` bpb** | **Bridge 2: Exact `L2R` bpb** | **Bridge 3: Exact `Hyb32` bpb** |
|---|---:|---:|---|---|---|---|---|---|
| `Exp A` Causal AR | `592,640` | `1,154` | — (exact) | — | — | — | **`2.5542`** | — |
| `Exp C` On-Manifold Flow (`K=16`) | `378,880` | `969` | — (exact) | — | — | — | **`2.6584`** | — |
| `Exp B1` Pure MDLM | `592,640` | `1,138` | `3.7983 ± 0.1214` | `3.7780 ± 0.0044` | **`0.0203`** | **`3.6745`** (`-0.1035` Jensen) | **`3.8033`** | **`3.6753`** |
| `Exp B2` Prefix-Bridge MDLM (`25%`) | `592,640` | `1,131` | `4.0532 ± 0.0987` | `4.0194 ± 0.0036` | **`0.0337`** | **`3.9076`** (`-0.1119` Jensen) | **`4.0081`** | **`3.9079`** |

### Live Rattle Cross-Table Verdicts

- **Raw Naive `Exp A (AR)` vs `Exp B1 (MDLM CT-NELBO)`**: `verdict = 3 (INCONCLUSIVE_BOUND_OVERLAP)`, `bridge_plan = 1` (`APPLY_L2R_AND_K_ORDER_MIX_BRIDGE`) — Rattle refuses the unbridged comparison!
- **Raw `Exp A (AR)` vs Non-Normalized Continuous Surrogate (`kind = 4`)**: `verdict = 20 (PROTOCOL_OR_SURROGATE_MISMATCH(bitmask=16))`, `bridge_plan = 2`.
- **Bridged Exact Normalized Axis (BOS-matched `T = 64`, `15 s`)**:
  - `AR (2.5542)` vs `Flow K16 (2.6584)` → `verdict = 1 (A_PROVABLY_BETTER)`
  - `AR (2.5542)` vs `Pure MDLM Exact Mix32 (3.6745)` → `verdict = 1 (A_PROVABLY_BETTER)`
  - `AR (2.5542)` vs `Pure MDLM Exact L2R (3.8033)` → `verdict = 1 (A_PROVABLY_BETTER)`
  - `Pure MDLM (3.8033)` vs `Prefix-Bridge MDLM (4.0081)` → `verdict = 1` (honest negative result: mixing `25%` causal prefix masks in a `15 s` window degraded MDLM by `+0.2048` bpb despite flipping the order gap `AO - L2R` from `-0.0253` to `+0.0113` bpb).
- **Scale-Extrapolation Guard**: scoped small-scale report `guard = 0` (admitted); LLM-scale claim `guard = 15` (blocked on all 4 gates: params `< 10M`, `T < 512`, window `< 300 s`, seeds `< 3`).

## Fail-Closed Adversarial Mutants (`10/10` Rejected, `84.03s`)

| Mutant | Kind | Injected Fault | Compiler Verdict | Time |
|---|---|---|---|---:|
| `m01_drop_var_gap_slack_in_nelbo_lower` | `rt` | Treat absorbing-mask NELBO as exact by ignoring variational KL slack | `RC=1` (`theorem_emitted=False`) | `7.63s` |
| `m02_allow_non_normalized_surrogate` | `rt` | Allow non-normalized continuous surrogate (kind=4) into NLL comparison table | `RC=1` (`theorem_emitted=False`) | `8.97s` |
| `m03_drop_seq_len_parity_check` | `rt` | Allow comparing T=64 against T=256 across tables | `RC=1` (`theorem_emitted=False`) | `9.06s` |
| `m04_drop_dataset_parity_check` | `rt` | Allow comparing different datasets across tables | `RC=1` (`theorem_emitted=False`) | `8.73s` |
| `m05_drop_llm_scale_param_guard` | `rt` | Allow LLM-scale claim from 0.2M-2.2M small-scale models | `RC=1` (`theorem_emitted=False`) | `7.9s` |
| `m06_drop_llm_scale_seq_and_window_guard` | `rt` | Allow LLM-scale claim from T=64 short-context runs | `RC=1` (`theorem_emitted=False`) | `7.92s` |
| `m07_break_interval_dominance_le_vs_lt` | `rt` | Claim strict dominance when U_A == L_B (boundary tie violation) | `RC=1` (`theorem_emitted=False`) | `8.08s` |
| `m08_break_bridge_idempotence_or_exactness` | `rt` | Omit bridging NELBO/surrogate metric kind onto exact normalized likelihood | `RC=1` (`theorem_emitted=False`) | `8.49s` |
| `m09_spec_false_k32_overhead_bound` | `spec` | Claim impossible 0.0700 bpb overhead bound for K=32 at T=64 (true ceil is 0.0782 bpb) | `RC=1` (`theorem_emitted=False`) | `7.98s` |
| `m10_spec_false_reversed_dominance` | `spec` | Attempt to prove invalid reversed dominance (AR_exact < NELBO => AR_exact < true_diff) | `RC=1` (`theorem_emitted=False`) | `9.2s` |

## Scope Limits & TCB Boundaries

- **Machine-checked in Rattle + AnTT (zero axioms)**: asymmetric upper-bound dominance, counterexample witness to naive reversed AR-vs-NELBO comparison, exact $T = 4$ Beta-combinatorial AO-ARM normalization, Jensen $K$-order mixture tightening, $\frac{\log_2 K}{T} \le 0.0782$ bpb overhead bound at $K = 32, T \ge 64$, interval-dominance soundness and exact-density completeness, universal bridge restoration across all `u64` kinds, and the 4-gate LLM scale-extrapolation guard.
- **Empirical / TCB boundaries**: live GPU measurements remain explicitly scoped to small byte-level models (`0.38M–0.59M` params, `T = 64`, `15.0 s`, 1 seed on GTX 1660 SUPER); PyTorch/CUDA runtime and finite validation-set sampling are TCB/empirical and cannot be extrapolated to LLM scale (which Rattle's own scale guard enforces with `bitmask = 15`).
