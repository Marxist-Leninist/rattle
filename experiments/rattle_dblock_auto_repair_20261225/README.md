# Rattle DiffusionBlocks Formal Auto-Repair Synthesizer (`0` Axioms, `0` `libc`, `0` `--unproved`)

Upgrades Rattle from **detecting** broken DiffusionBlocks training graphs (`experiments/rattle_dblock_auto_model_checker_20261225`, commit `3b56448e0`) to **automatically repairing and synthesizing** provably safe configurations, Welch-frame spherical codebooks, and `2T × 2T` causal attention masks before step 0.

## Formal Machine-Checked Guarantees

1. **10 Zero-Axiom AnTT Rational/Nat Theorems** ([`DiffusionBlocksAutoRepair.antt`](DiffusionBlocksAutoRepair.antt)):
   - `thm-repaired-codebook-guaranteed-margin`: `max_cos ≤ 0.35 → dist² ≥ 1.3 · d`
   - `thm-welch-frame-strict-separation-gain`: Welch frame (`cos = 0.2409`) strictly improves pairwise separation over raw Gaussian (`cos = 0.3617`) by `+30.92` (`+309,248 bp`) at `d = 128`
   - `thm-repaired-sigma-max-kills-cskip-leak` & `thm-repaired-sigma-51x-leak-reduction`: repairing OOD `σ_max = 2.0 → 16.0` reduces `c_skip` pure-noise target leakage by `> 51×` (`20.0% → 0.389%`)
   - `thm-repaired-wce-strictly-bounded` & `thm-repaired-wce-lower-bound`: repaired stabilized `w_ce(σ, τ)` stays strictly inside `[w_base, 1]` for all `σ, τ ≥ 0`
   - `thm-repair-target-isolation-sound`, `thm-repaired-ode-stays-on-manifold`, `thm-canonical-repaired-config-safe`, `thm-repaired-flow-config-safe`
2. **Universal Repair Soundness (`∀ cfg ∈ u64^14`)** ([`dblock_auto_repair.rt`](dblock_auto_repair.rt)):
   - `verify_universal_repair_soundness` has **zero preconditions** and `ensures { result ≡ 0 }`: for every possible 14-tuple of arbitrary `u64` inputs, Rattle's repair pipeline produces a configuration satisfying all 6 static safety gates (`admit_static_config == 0`).
3. **Zero-Distortion & Double-Repair Idempotence (`∀ cfg ∈ u64^14`)**:
   - `verify_repair_idempotence`: every already-valid configuration produces `actions == 0` and every parameter is preserved identically.
   - `verify_double_repair_idempotent`: for every unconstrained `u64^14` input, `repair(repair(cfg)) == repair(cfg)`.
4. **Self-Repairing `2T × 2T` Attention Mask Synthesizer**:
   - `synthesize_2t_mask_edge` automatically clears `causal_noisy → 0` whenever `target_in_noisy ≠ 0` and emits an edge provably free of future-clean, clean-reads-noisy, future-noisy, and noisy-target-crosstalk leaks.

## Verified Binary & Compiler Receipts

| Artifact | Size | SHA-256 | Verification Properties |
|---|---:|---|---|
| `rattle_dblock_repair_proved.elf` | `63,352` B | `34a264050dafbcf3acd7aae4248eb608b99606a0de0c9767644a848ffdabbee3` | `0` axioms (`axioms_file_emitted=False`), `statically linked` (`0` `libc`), `0` `--unproved`, `RC=0` (`0.99 ms`), live GPU diagnostics certified in `fail_closed_selftest()` |
| `rattle_dblock_repair_proved.so` | `144,464` B | `266bcb2b12aeff9762dbf0f5a31a9757314c482fe649bd57a17f40194bcf5c49` | `0` `--unproved`, `19` verified C-ABI exports, `selftest_rc=0` |

## Live Physical GPU End-to-End Auto-Repair Proof (`NVIDIA GeForce GTX 1660 SUPER`)

All 5 real PyTorch DiffusionBlocks graphs were evaluated live on `NVIDIA GeForce GTX 1660 SUPER` (WikiText-2 byte split, `T = 64`, `d = 128`, `10.0 s` AdamW training per run, cross-checked against independent 7-gate `rattle_dblock_checker_proved.so` and `1,549` proved `sm_75` Mode 6 direct-SASS launches):

| Graph Case | Static Plan (`before → after`) | 7-Gate Checker (`before → after`) | Max Off-Diag `|cos|` | 2T Mask Viols | Repair Time & Actions | 10s Val bpb BEFORE Repair | 10s Val bpb AFTER Repair |
|---|---|---|---|---|---|---|---|
| `case1_sphere_collapse_raw_edm_ood` | `46 → 0` | `46 → 0` | `0.3829 → 0.2409` | `0 → 0` | `51.4 ms` (`5` acts) | `11.8939` (drift `+1.1880`) | `3.0401` (drift `+0.0000`, `2156` steps) |
| `case2_gaussian_coherence_and_2t_leaks` | `2 → 0` | `67 → 0` | `0.3829 → 0.2409` | `127 → 0` | `38.1 ms` (`2` acts) | — | `3.0150` (drift `+0.0000`, `2232` steps) |
| `case3_crosstalk_undetached_2pass` | `25 → 0` | `89 → 0` | `0.2409 → 0.2409` | `6240 → 0` | `37.2 ms` (`3` acts) | — | `3.1985` (drift `+0.0000`, `873` steps) |
| `case4_ood_sigma_over_norm_and_50x_ce` | `14 → 0` | `14 → 0` | `0.3829 → 0.2409` | `0 → 0` | `17.6 ms` (`3` acts) | `16.8690` (drift `+5.5613`) | `3.0233` (drift `+0.0000`, `2150` steps) |
| `case5_valid_on_manifold_flow_idempotence` | `0 → 0` | `0 → 0` | `0.2409 → 0.2409` | `0 → 0` | `16.7 ms` (`0` acts) | — | `2.7956` (drift `+0.0000`, `909` steps) |

- **Broken graphs auto-repaired**: `4/4` (every repaired graph passed `admit_static_config == 0`, independent `rattle_admit_dblock_graph == 0`, `second_pass_static_plan == 0`, and trained with `+0.0000` drift).
- **Valid graphs preserved untouched (runtime idempotence)**: `1/1` (`modified = False`, `0` actions, exact codebook SHA-256 preserved, `2.7956 bpb` target-free `K = 32` Mode 6 ODE).
- **Dramatic real-hardware failure recoveries**:
  - `case1_sphere_collapse_raw_edm_ood`: **`11.8939 bpb` collapse → `3.0401 bpb` (`−8.8538 bpb`, `+0.0000` drift)** after Rattle synthesized a frozen Welch codebook (`cos 0.3829 → 0.2409`), clamped `250,004×` raw EDM/CE weights, raised `anchor 0 → 0.25` and `σ_max 2.0 → 16.0`, and set `grad_clip = 1.0`.
  - `case4_ood_sigma_over_norm_and_50x_ce`: **`16.8690 bpb` OOD failure → `3.0233 bpb` (`−13.8457 bpb`, `+0.0000` drift)** after Rattle renormalized codebook RMS `2.0 → 1.0` + Welch repulsion, damped `50×` CE, and repaired `σ_max 2.0 → 16.0` & `anchor 0 → 0.25`.

## Fail-Closed Adversarial Mutants (`10/10` Rejected, `128.4s`)

| Mutant | Kind | Injected Fault | Compiler Verdict | Time |
|---|---|---|---|---:|
| `m01_forget_freeze_codebook_repair` | `rt` | Omit freezing learnable codebook inside repair_cb_frozen | `RC=1` (`theorem_emitted=False`) | `14.62s` |
| `m02_forget_welch_cos_repair` | `rt` | Repair cosine coherence to unsafe 0.40 > 0.35 threshold | `RC=1` (`theorem_emitted=False`) | `15.25s` |
| `m03_forget_wce_cap_repair` | `rt` | Repair CE weight cap to unsafe 2.0 > 1.0 | `RC=1` (`theorem_emitted=False`) | `12.7s` |
| `m04_forget_sigma_max_ood_repair` | `rt` | Repair OOD sigma_max to unsafe 2.0 < 8.0 | `RC=1` (`theorem_emitted=False`) | `12.38s` |
| `m05_forget_anchor_prob_repair` | `rt` | Repair pure-noise anchor to unsafe 10% < 20% | `RC=1` (`theorem_emitted=False`) | `12.56s` |
| `m06_forget_causal_noisy_isolation_repair` | `rt` | Omit target-isolation clearing of causal_noisy when target_in_noisy!=0 | `RC=1` (`theorem_emitted=False`) | `12.48s` |
| `m07_forget_interpass_detach_repair` | `rt` | Omit inter-pass gradient detachment enforcement | `RC=1` (`theorem_emitted=False`) | `12.79s` |
| `m08_break_idempotence_mutate_valid_clip` | `rt` | Violate zero-distortion idempotence by overwriting valid grad clip | `RC=1` (`theorem_emitted=False`) | `11.36s` |
| `m09_spec_false_welch_margin` | `spec` | Claim impossible 1.4*d spherical separation margin at cos=0.35 (true bound 1.3*d) | `RC=1` (`theorem_emitted=False`) | `12.35s` |
| `m10_spec_false_cskip_leak_bound` | `spec` | Claim impossible 1/300 c_skip bound at sigma_max=16 (true bound 1/257) | `RC=1` (`theorem_emitted=False`) | `11.84s` |

## Scope Limits & TCB Boundaries

- **Machine-checked in Rattle + AnTT (zero axioms)**: universal static repair soundness (`∀ cfg ∈ u64^14, admit_static_config(repair(cfg)) == 0`), zero-distortion idempotence (`Valid(cfg) → repair(cfg) == cfg ∧ actions == 0`), double-repair idempotence, self-repairing `2T × 2T` mask edge legality, bounded stabilized `w_ce`, Welch spherical separation margin, `c_skip` leak reduction, and Mode 6 convex-hull preservation.
- **Empirical / TCB boundaries**: PyTorch/CUDA runtime, Python C-ABI wrapper executing the Rattle-directed repairs (Welch QR + Gram repulsion weight synthesis, `requires_grad_(False)` toggling, and mask tensor fill), and SGD optimization convergence (verified live at `d = 128, T = 64` for `10.0 s` per run on GTX 1660 SUPER; larger model scales remain empirical).
