# Automatic Rattle DiffusionBlocks Model Checker & Formal Mathematical Model

Formally models recurrent-depth DiffusionBlocks (Appendix E.4 `2T` concatenation & On-Manifold Causal Flow) in **AnTT (`0` axioms)** and compiles an **automatic pre-launch model checker** (`rattle_dblock_checker_proved.elf` + verified C-ABI `rattle_dblock_checker_proved.so`, **zero `--unproved`**, **zero `libc`** on the standalone ELF) that automatically catches causal/target leakage, codebook sphere collapse, low-`σ` CE weight blow-ups, missing pure-noise anchors, un-detached multi-pass BPTT leaks, unsafe gradient clips, and non-finite preflight states **at `t = 0.00 s` before wasting GPU time**.

## 1. Formal Mathematical Model of DiffusionBlocks (`proofs/DiffusionBlocksMathModel.antt`, `0` Axioms)

Machine-checked over exact rational arithmetic (`ℚ`) and natural numbers (`ℕ`) with **zero global axioms**:

1. **Law 1 — `2T × 2T` Causal Dataflow & Target Noninterference (`thm-clean-never-reads-noisy`, `thm-no-future-clean-leak`, `TargetIsolationInvariant`)**:
   - Clean stream `[0, T)` strictly attends only to `k ≤ q < T` (never reads noisy `[T, 2T)`).
   - Noisy stream `[T, 2T)` reads clean prefix `k ≤ q - T` (never reads future clean bytes).
   - Enabling causal noisy-to-noisy attention (`causal_noisy = 1`) while noisy slots contain targets (`target_in_noisy = 1`) is **provably forbidden** (`check_2t_mask_edge` returns `0` for all edges); it is only legal in strictly target-free On-Manifold Flow (`target_in_noisy = 0`, `z_0 = 0`).
2. **Law 2 — EDM Preconditioning `c_skip` Dominance & Low-`σ` CE Shortcut (`thm-low-sigma-cskip-dominance`, `thm-raw-edm-ce-weight-explosion`, `thm-stabilized-wce-bounded`)**:
   - Proves that whenever `σ ≤ σ_d / 2`, EDM's skip connection carries `c_skip ≥ 4/5 = 80%` raw `z_noisy = y_0 + σ ε` straight into the head.
   - Proves raw EDM weighting `(σ² + σ_d²) / (σ² σ_d²)` at `σ = 0.002, σ_d = 0.5` explodes by `≥ 250,000×` (`250,004×`), driving the `6.48 bpb` late-training collapse.
   - Proves our stabilized CE weight `w_ce(σ) = (w_base τ² + σ²) / (σ² + τ²)` is **strictly bounded in `[w_base, 1.0]`** for all `σ ≥ 0`.
3. **Law 3 — Spherical Codebook Separation & Collapse Law (`thm-sphere-collapse-dist-vanishes`, `thm-frozen-codebook-separation-lower`)**:
   - Proves `||e_i - e_j||² = 2 d (1 - cos_ij)` on unit-RMS embeddings: a learnable codebook collapses `cos_ij → 1 - ε` to drive MSE `≤ 2 d ε → 0`, whereas a frozen unit-RMS codebook with `max_cos ≤ c_cap` guarantees separation `≥ 2 d (1 - c_cap) > 0` forever (e.g., `d = 128, c_cap = 0.35 → ≥ 166.40`).
4. **Law 4 — On-Manifold `K`-Step ODE Convex-Hull Invariance & Exact `(K-1)/K` Contraction (`thm-ode-convex-hull-invariant`, `thm-ode-fixed-point-contraction`)**:
   - For the proved direct-SASS Mode 6 ODE step `K · z_next = (K - 1) · z + e_hat`, proves `K · lo ≤ K · z_next ≤ K · hi` across arbitrary depth `K` (eliminating continuous VE/EDM OOD norm drift) AND proves exact `(K - 1) / K` contraction toward equilibrium `e*`: `|K · (z_next - e*)| ≤ (K - 1) · r`.
5. **Law 5 — `O(1)`-in-`K` Activation VRAM & Break-Even Separation (`thm-dblock-vram-o1-separation`, `thm-dblock-flop-breakeven-iff`)**.
6. **Law 6 — Master 7-Gate Fail-Closed Admission Specification (`AdmittedGraphSpec`, `thm-unfrozen-codebook-rejected`, `thm-edm-ce-explosion-rejected`, `thm-undetached-passes-rejected`)**:
   - `admit_dblock_graph` is proved bidirectional (`result == 0 ↔ All 7 Safety Gates Hold`), returning an exact 7-bit diagnostic bitmask (`bit 0..6`) naming every violated invariant.

## 2. Verified Artifacts & Fail-Closed Compiler/Spec Mutant Audit

- **Standalone Zero-Axiom, Zero-`libc` ELF** ([`results/dblock_checker_elf_receipt.json`](results/dblock_checker_elf_receipt.json)): `63,360` bytes, SHA-256 `b66b9afd4752ec1e7f79cc6bc3e349601d980108cac1b6d609e9b0951a50ea21`, `axioms_file_emitted = False` (`0` axioms), `ldd = "statically linked"`, `zero_unproved = True`, live Linux `RC = 0` (`1.64 ms`).
- **Companion Verified C-ABI Shared Library** ([`results/dblock_checker_so_receipt.json`](results/dblock_checker_so_receipt.json)): `132,416` bytes, SHA-256 `ede67ecd8f96379a0e9f10db0e8081963545eb405829b484ea4487885eaedbd5`, `zero_unproved = True`, `selftest_rc = 0`, exports `rattle_check_2t_mask_edge, rattle_stabilized_wce_bp, rattle_sphere_min_dist_sq_bp, rattle_ode_convex_step_scaled, rattle_admit_dblock_graph, rattle_dblock_checker_selftest`.
- **Adversarial Mutant Audit** ([`results/dblock_checker_mutant_results.json`](results/dblock_checker_mutant_results.json)): **`10/10` rejected fail-closed (`RC = 1`, `theorem_emitted = false`, `104.2 s`)**:
  - `m01_allow_clean_to_read_noisy` (`rt`): Allow clean query q<T to attend to noisy key k>=T → `RC = 1`, `theorem_emitted = False` (`10.28 s`)
  - `m02_allow_causal_noisy_with_target` (`rt`): Drop target_in_noisy==1 isolation check when causal_noisy==1 → `RC = 1`, `theorem_emitted = False` (`10.74 s`)
  - `m03_drop_gate1_mask_check` (`rt`): Drop causal_noisy && target_in_noisy check from Gate 1 → `RC = 1`, `theorem_emitted = False` (`13.97 s`)
  - `m04_drop_gate2_frozen_codebook` (`rt`): Drop frozen-codebook anti-collapse requirement from Gate 2 → `RC = 1`, `theorem_emitted = False` (`11.06 s`)
  - `m05_drop_gate3_edm_weight_cap` (`rt`): Drop EDM weight cap (<=10x) from Gate 3 → `RC = 1`, `theorem_emitted = False` (`8.91 s`)
  - `m06_drop_gate4_pure_noise_anchor` (`rt`): Drop >=20% pure-noise anchor requirement (Gate 4) → `RC = 1`, `theorem_emitted = False` (`8.21 s`)
  - `m07_drop_gate5_detach_guard` (`rt`): Drop gradient-detachment check between passes (Gate 5) → `RC = 1`, `theorem_emitted = False` (`8.55 s`)
  - `m08_drop_gate7_leak_finite` (`rt`): Drop empirical leak_e7==0 preflight check (Gate 7) → `RC = 1`, `theorem_emitted = False` (`8.58 s`)
  - `m09_spec_false_edm_no_explosion` (`spec`): False lower bound 300,000x > actual 250,004x in AnTT spec → `RC = 1`, `theorem_emitted = False` (`11.07 s`)
  - `m10_spec_false_ode_overcontraction` (`spec`): Demand impossible extra contraction slack +1 in ODE fixed-point law → `RC = 1`, `theorem_emitted = False` (`12.77 s`)

## 3. Live GPU Automatic Preflight Verification (`NVIDIA GeForce GTX 1660 SUPER`, `rattle_dblock_checker_proved.so`)

Wired `rattle_dblock_checker_proved.so` directly in front of PyTorch GPU training on `NVIDIA GeForce GTX 1660 SUPER` (with `1,650` live proved `sm_75` direct-SASS Mode 6 launches): **`8/8` deliberately broken graphs automatically blocked at `t = 0.00 s` (`0` GPU steps wasted)** and **`2/2` valid graphs admitted and trained stably for `10.0 s`**.

| Graph Case | Expected | Rattle Bitmask | Preflight Time | Failed Gates (Automatic Diagnostic) | Live 10s GPU Result |
|---|:---:|---:|---:|---|---|
| `broken_future_clean_leak` | BLOCK | `65` | `152.8 ms` | `Gate1_2TCausalMaskAndTargetIsolation`, `Gate7_PreflightZeroLeakAndAllFinite` | **Blocked at `t = 0.00 s` (`0` steps)** |
| `broken_clean_reads_noisy` | BLOCK | `1` | `7.1 ms` | `Gate1_2TCausalMaskAndTargetIsolation` | **Blocked at `t = 0.00 s` (`0` steps)** |
| `broken_noisy_crosstalk_w_target` | BLOCK | `65` | `8.1 ms` | `Gate1_2TCausalMaskAndTargetIsolation`, `Gate7_PreflightZeroLeakAndAllFinite` | **Blocked at `t = 0.00 s` (`0` steps)** |
| `broken_learnable_codebook` | BLOCK | `2` | `6.9 ms` | `Gate2_FrozenUnitRmsCodebookAntiCollapse` | **Blocked at `t = 0.00 s` (`0` steps)** |
| `broken_raw_edm_ce_explosion` | BLOCK | `4` | `6.8 ms` | `Gate3_BoundedCeEdmWeightsAndLowSigmaGuard` | **Blocked at `t = 0.00 s` (`0` steps)** |
| `broken_zero_pure_noise_anchor` | BLOCK | `8` | `6.8 ms` | `Gate4_PureNoiseOrTargetFreeAnchor` | **Blocked at `t = 0.00 s` (`0` steps)** |
| `broken_undetached_2pass_graph` | BLOCK | `16` | `23.3 ms` | `Gate5_O1PassCountAndGradDetach` | **Blocked at `t = 0.00 s` (`0` steps)** |
| `broken_nan_initial_forward` | BLOCK | `64` | `5.7 ms` | `Gate7_PreflightZeroLeakAndAllFinite` | **Blocked at `t = 0.00 s` (`0` steps)** |
| `valid_appendix_e4_stab_1pass` | ADMIT | `0` | `6.8 ms` | — (All 7 Gates PASS) | `val=3.0079` (`drift=+0.0000`, `2260` steps) |
| `valid_on_manifold_flow_2pass` | ADMIT | `0` | `7.9 ms` | — (All 7 Gates PASS) | `val=2.7875` (`drift=+0.0000`, `1010` steps) |

### Controlled Bypass Confirmation (Proving What Rattle Prevented)

Forcing the Rattle-blocked raw EDM CE + learnable codebook graph (`bitmask = 6`, failed gates: `Gate2_FrozenUnitRmsCodebookAntiCollapse, Gate3_BoundedCeEdmWeightsAndLowSigmaGuard`) past the preflight gate for `10.0 s` on the exact same `NVIDIA GeForce GTX 1660 SUPER` produced **`final_val_bpb = 11.4439`** (`best = 7.4305`, `drift = +4.0134`, `1602` steps) — empirically confirming the catastrophic collapse that Rattle caught automatically in `6.9 ms` before step 0.

## Honest Scope Limits & TCB Boundaries

- **Static + empirical preflight boundary**: The 0-axiom Rattle checker formally proves the 7 admission gates, `2T` causal mask rules, bounded `w_ce` arithmetic, spherical codebook separation bound, and Mode 6 ODE convex-hull/contraction laws. It relies on the Python bridge (`RattleAutomaticPreflightGate`) to extract the actual tensor mask, codebook Gram matrix, autograd `.requires_grad` probe, and empirical zero-leak measurements faithfully from the PyTorch graph; PyTorch/cuBLAS/CUDA driver and the Rattle/AnTT checker itself remain part of the TCB.
- **What the checker guarantees vs does not guarantee**: Passing all 7 gates rules out these exact architectural/objective collapse failure modes before GPU launch; it does not prove general non-convex SGD convergence on arbitrary unseen datasets or hyperparameters.
