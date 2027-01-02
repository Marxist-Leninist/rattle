# Rattle Weight-Editing Algebra & Multi-Checkpoint Reproducibility Suite (`rattle_weight_algebra_v1`)

Zero-axiom formally proved Rattle library (`203/203` obligations proved, `0` user axioms, `-O3 --no-fallback`, `8/8` deliberate negative mutants rejected) plus empirical multi-checkpoint, multi-depth reproducibility evidence on frozen AGILLM-3 700M checkpoints.

## Formal Guarantees (`rattle_weight_algebra.rt` + `Invariants.antt` + `Lib.antt`)

Compiled with pinned `rattle-cdylib` (`sha256: e3139e4e16e06c7e297405d232fd7d6b14137e4082320cf549ba79e213cd67ae`) to `librattle_weight_algebra_proved.so` (`sha256: b431a8a6be494c6a7fa2df3c9e688de1d19266ab5fafcdb49fe4b79952d10062`):

1. **Looped-Recurrent Discrete Gronwall Amplification (`rattle_wa_gronwall_loop_bound_q16`) & Multi-Depth Consistency (`rattle_wa_depth_consistency_gate`)**: Proves `m=1` loop-invariance for Coda/`lm_head` edits versus `K`-pass compounding for Shared-Core edits across `K = 1..6+`.
2. **Row-Scale-Locked Symmetric-INT8 W8A16 Lattice Projection (`rattle_wa_row_scale_lock_check`, `rattle_wa_int8_lattice_apply_revert`, `rattle_wa_quant_margin_survival`, `rattle_wa_sparse_diff_canonical`)**: Proves `0.0` collateral drift on untouched columns, exact integer rollback (`revert(apply(q, +dq), -dq) == q`), and worst-case quantization margin survival.
3. **AlphaEdit Nullspace Leakage (`rattle_wa_nullspace_leak_bound_q16`) & Sequential Multi-Edit Interference (`rattle_wa_compose_interference_gate`)**: Proves Holder `L_inf * L_1` preserve-manifold leakage upper bounds and Grassmannian cross-talk / commutativity gating.
4. **Overflow-Safe Scaled-Integer Wilson 95% LCB (`rattle_wa_wilson_lcb_bps`) & 9-Axis Hard-Science Reproducibility Master Gate (`rattle_wa_repro_hard_gate`)**: Enforces multi-checkpoint breadth, Wilson 95% LCB, zero control regressions, sham & matched-norm random separation, W8A16 lock, multi-depth consistency, bit-exact rollback, and nullspace certification.

## Verified Empirical Highlights (Read-Only CPU, Zero GPU Touch)

- **Oracle Self-Test (`rattle_weight_algebra.py`)**: `90/90` checks PASS against `librattle_weight_algebra_proved.so`.
- **Study A (Real AGILLM-3 700M Step-30,100 `719x1024` Replay, `study_a_replay_30100.json`)**:
  - `baseline_sham`: `1/19` held-out targets (`0/349` anchors, `0/174` controls).
  - `matched_norm_random` (5 seeds): `1.8/19` mean.
  - `naive_unconstrained_ridge`: `19/19` held-out, **but `118/349` anchors & `48/174` controls crossed**.
  - `alphaedit_nullspace_fp32`: `15/19` held-out (`p=1.22e-4`), `0/349` anchors (`max_leak=7.54e-7`, Rattle `CERTIFIED_NULLSPACE`), `1/174` control crossover.
  - `alphaedit_w8a16_scale_locked_full1024`: `15/19` held-out, **`anch_max=0.1680`** (`3.56x` lower than quantized peer `0.5979`, `12.1x` lower than top-256 truncation `2.0263`), `0.0` untouched column drift, bit-exact rollback.
  - Master 9-axis Rattle gate honestly REJECTS single-checkpoint evidence (`failed_gates: ['min_checkpoints', 'min_wilson_lcb_bps', 'zero_control_regressions']`).
- **Study B (Real Frozen AGILLM-3 700M Steps `25,000 / 29,144 / 30,600` x `K=1,2,3,4,6` x 3 Simultaneous Capitals, `study_b_700m_repro.json`)**:
  - Pre-specified `(ridge=100.0, margin=3.5)` transferred blind from Study A (zero Study-B hyperparameter tuning).
  - **3-Fact Simultaneous Composition (`90` unseen paraphrases, `54` anchors, `54` strictly unseen controls across 3 checkpoints)**:
    - `sham`: `6/90` (`6.7%`). `matched_norm_random` (5 seeds): `9.56%`.
    - `naive_3fact`: `61/90` (`67.8%`), **REJECTED (`21/54` anchors + `18/54` unseen controls broken = `39/108` collateral regressions, `5` cross-fact interferences)**.
    - `alphaedit_3fact`: **`49/90` (`54.4%`, Wilson 95% LCB `44.18%`, exact McNemar `b=43, c=0, p=2.27e-13`)**, **`0/54` anchors**, **`0/54` strictly unseen controls (exact full-100k-vocab top-1)**, **`0` cross-fact interferences**.
  - **Cross-Checkpoint Transport (`25000 -> 29144 -> 30600`)**: Unrestricted `full_procrustes` in `R^1024` overfits 18 anchors and collapses (`2-3/30`); **Subspace-Restricted Procrustes** (`Q_sub = I + B^T(R-I)B`) rescues transport to `13-16/30` (`0` regressions), while declarative `alphaedit_wed_recompile` achieves `49/90` with `0/108` regressions.
  - **Looped-Depth Stability (`K=1,2,3,4,6`)**: Real measured AGILLM-3 700M shared-core Lipschitz `L_1=3.52-3.57` (p95 `~7.0`), `L_2..6=1.009-1.019` (p95 `1.0301`). Rattle Gronwall `ADMIT`s Coda (`1.000x`) and `REJECT`s Shared-Core (`6.470x` at `K=6`). Empirically, `single_K4` Coda edit holds `15-17/30` across ALL 5 depths x 3 checkpoints (`241/450`) with **`0/270` unseen control flips**.
  - **Real 700M `ar.proj.weight` W8A16 Scale-Lock**: Unlocked W8A16 corrupts `645-659` untouched columns per row (`0.033-0.037` drift); Rattle Scale-Lock keeps `0.0` untouched drift and bit-exact rollback on all 3 rows.
  - **Honest 9-Axis Gate**: Strictly flags `min_wilson_lcb_bps` under a `70%` threshold (passes `8/9`), passes `9/9` under a `40%` multi-fact zero-regression gate, and rejects `naive_3fact` on `5/9` axes.

## Live SG MCP Backend

Hardened private service `sg-weight-algebra` (`10.0.1.10:18888/mcp`, cluster-registered on SG1 & SG2):
`weight_algebra_certify_loop`, `weight_algebra_quant_lock`, `weight_algebra_compose`, `weight_algebra_repro_audit`.
