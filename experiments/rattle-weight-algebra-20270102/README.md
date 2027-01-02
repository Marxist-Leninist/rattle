# Rattle Weight-Editing Algebra, Single-Neuron Geometry & Reproducibility Suite (`rattle_weight_algebra_v2`)

Zero-axiom formally proved Rattle library (`262/262` obligations proved, `0` user axioms, `-O3 --no-fallback`, `13` proved C-ABI exports, `11/11` deliberate negative mutants rejected, `105/105` Python oracle checks PASS) plus three real read-only CPU reproducibility & mechanistic circuit studies on frozen AGILLM-3 700M checkpoints.

## Formal Guarantees (`rattle_weight_algebra.rt` + `Invariants.antt` + `Lib.antt`)

Compiled with pinned `rattle-cdylib` (`sha256: e3139e4e16e06c7e297405d232fd7d6b14137e4082320cf549ba79e213cd67ae`) to `librattle_weight_algebra_proved.so` (`145,472` bytes, `sha256: a384dd0484e4537ccd2b51c0fc23c6314881618a8475219323c755e100ecd6e7`):

1. **Looped-Recurrent Discrete Gronwall Amplification & Multi-Depth Consistency** (`rattle_wa_gronwall_loop_bound_q16`, `rattle_wa_depth_consistency_gate`).
2. **Row-Scale-Locked W8A16 Symmetric-INT8 Lattice Projection & Atomic Rollback** (`rattle_wa_w8a16_scale_lock_check`, `rattle_wa_int8_lattice_apply_revert`, `rattle_wa_quant_margin_survival`, `rattle_wa_canonical_diff_validate`).
3. **AlphaEdit Nullspace Leakage & Sequential Multi-Edit Cross-Talk** (`rattle_wa_nullspace_leak_certificate`, `rattle_wa_compose_interference_gate`).
4. **Overflow-Safe Scaled-Integer Wilson 95% LCB & 9-Axis Master Reproducibility Gate** (`rattle_wa_wilson_lcb_bps`, `rattle_wa_repro_hard_gate`).
5. **v2: Exact 1D Fourier-Motzkin / Farkas 1-Neuron & 1-Weight Feasibility / Impossibility Prover** (`rattle_wa_single_neuron_feasibility_q16`) — certifies either an admissible 1-neuron interval + minimum-magnitude witness or formal impossibility.
6. **v2: Multi-Layer Path Selectivity & Energy Concentration Gate** (`rattle_wa_path_selectivity_gate_q16`).
7. **v2: Unified Manual + Automated Edit Spec Certification Gate** (`rattle_wa_manual_diff_certify_q16`) — forces explicit manual edits (`MANUAL_1WEIGHT`, `MANUAL_1NEURON`, `MANUAL_SPARSE_PATH`) and automated solvers (`AUTO_ALPHAEDIT`) through the identical non-bypassable zero-control-regression, rollback, and scale-lock bar.

## Verified Real AGILLM-3 700M Empirical Studies (Read-Only CPU, Zero GPU Touch)

### Study A — Step-30,100 `719x1024` Replay Audit (`study_a_replay_30100.json`)
- `baseline_sham`: `1/19` heldout (`0/349` anchors, `0/174` controls). `matched_norm_random` (5 seeds): `1.8/19`.
- `naive_unconstrained_ridge`: `19/19` heldout, **`118/349` anchors & `48/174` controls crossed**.
- `alphaedit_nullspace_fp32`: `15/19` heldout (`p=1.22e-4`), `0/349` anchors (`max_leak=7.54e-7`, `CERTIFIED_NULLSPACE`), `1/174` control cross.
- `alphaedit_w8a16_scale_locked_full1024`: `15/19` heldout, **`anch_max=0.1680`** (`3.56x` lower than quantized peer `0.5979`, `12.1x` lower than `top256` truncation `2.0263`), `0.0` untouched drift, bit-exact rollback.

### Study B — 3-Checkpoint (`25,000 / 29,144 / 30,600`) x 5-Depth (`K=1,2,3,4,6`) x 3 Simultaneous Capitals (`study_b_700m_repro.json`)
- Pre-specified Study-A `(ridge=100.0, margin=3.5)` transferred blind:
  - `alphaedit_3fact`: **`49/90` unseen paraphrases** (Wilson 95% LCB `44.18%`, McNemar `b=43, c=0, p=2.27e-13`), **`0/54` anchors**, **`0/54` unseen controls**, **`0` cross-fact interferences** vs `sham` `6/90`, `random` `9.56%`, `naive` `61/90` (`39/108` collateral flips).
  - Unrestricted Procrustes in `R^1024` collapses (`2-3/30`); Subspace-Restricted Procrustes rescues to `13-16/30` (`0` flips).
  - Measured 700M shared-core Lipschitz `L_1=3.52-3.57`, `L_2..6=1.009-1.019` (p95 `1.0301`); Rattle Gronwall admits Coda `1.000x`, rejects Shared-Core `6.470x` at `K=6`; `0/270` unseen control flips across all 5 depths x 3 checkpoints.
  - Real `ar.proj.weight` rows: unlocked W8A16 corrupts `645-659` untouched cols/row vs Rattle scale-lock `0.0` drift + exact rollback.

### Study C — 24-Layer (`98,304` FFN Neurons + `384` Attention Heads) Paris Neuron & Weight-Path Geometry (`study_c_paris_neuron_path_certified.json`)
- **Layer-by-Layer Path Geometry (`Prelude L0..7 -> Core L8..19 x 4 passes -> Coda L20..23`)**: Prelude & Shared Core contribute almost zero direct Paris-vs-London separation (`|DLA| <= 0.035`); the factual Paris circuit fires sharply in the **4 Coda layers**: `L21` FFN dips anti-Paris (`-0.1816`), Attention Head **`L22.H1`** alone routes `+0.2285` (>3x any other head of 384), and **`L23` FFN** writes `+0.8696` (>80% of all FFN DLA).
- **Persistent Grandmother & DLA Neurons Across 5,600 Steps (~183M tokens)**:
  - **`L23.N1685`**: `#1` France-capital grandmother neuron in BOTH Step 25,000 and Step 30,600 (top-4 in Step 29,144), **`0.0000` activation across all 20/20 controls**. Overall top-10 grandmother neuron identity persists **`9/10` (`25,000 <-> 30,600`)** and **`7/10` (`29,144 <-> 30,600`)**!
  - **`L23.N3029` & `L23.N911`**: top-2 positive-DLA Paris neurons across ALL 3 checkpoints; **`L23.N3484`**: top anti-Paris suppressor.
- **Real Full-Model Causal 1-Neuron & 1-Scalar-Weight Interventions (Step 30,600, `base: fit=1/8, held=0/10`)**:
  - **1-Neuron Edit `L23.N1685` (`ff.2` col, `scale=10`)**: `fit 1/8 -> 3/8`, `held 0/10 -> 2/10`, mean heldout margin `-2.621 -> +0.422`, **`0/20` control flips (`0.0` control activation!)** — Rattle certifies `FEASIBLE_1_NEURON_CERTIFIED (max_ctrl_shift=0.0, witness=5.9156)` on its 4 active templates and `INFEASIBLE_ZERO_ACTIVATION_TARGET` across all 18 prompts.
  - **1-Neuron Ablation `L23.N3484` (`act=0`)**: flips `1` unseen paraphrase (`held 0/10 -> 1/10`) with **`0/20` control flips**, zero weights added.
  - **1-Scalar-Weight Edit `ar.proj.weight[11111, 217]` (`1` float out of `707.6M`, `delta=-2.982`)**: **`fit 1/8 -> 6/8`, `held 0/10 -> 8/10` (`80%`!)**, `0/20` control flips — YET Rattle honestly catches both its `4.94` control logit shift (`INFEASIBLE` at `max_ctrl_shift=0.5`) and W8A16 scale-lock failure (`|-2.982| > 1.0625` row max).
- **Superposition Law**: Full Paris attribution has Participation Ratio `PR_all = 1,631.5` (`top-1 = 2.70%`, `top-64 = 49.1%`, `top-256 = 73.9%`). Single neurons/weights CAN trigger major causal swings, while zero-leakage broad generalization requires full-row nullspace AlphaEdit + W8A16 lock — validating Scott's design of running **both manual & automated edits through the same Rattle gate**.

## Live SG MCP Backend (`sg-weight-algebra`, `10.0.1.10:18888/mcp`, SG1 & SG2)
1. `weight_algebra_certify_loop`
2. `weight_algebra_quant_lock`
3. `weight_algebra_compose`
4. `weight_algebra_repro_audit`
5. `weight_algebra_manual_edit` *(v2)*
6. `weight_algebra_neuron_path_screen` *(v2)*
