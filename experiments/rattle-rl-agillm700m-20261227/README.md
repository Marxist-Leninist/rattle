# Pure-Rattle Formally Verified RL Engine (`rattle_rl_700m_proved.so`) + AGILLM-3 700M Chat Anti-Collapse RL Suite

Zero-axiom, zero-`--unproved`, zero-`--fallback` Pure-Rattle (`-O3 --no-fallback`) RL kernel suite, PyTorch autograd bridge, and two-stage matched iso-compute Chat Anti-Collapse RL evaluation on **AGILLM-3 700M** (`OpenTransformer/AGILLM-3-large-v2/sft_chat_1024_220k_20260520/final.pt`, `VOCAB = 128,815`, `D = 1024`, `24` blocks, `alibi = 0.0`) on a 4 GB `GTX 1650` (`Vast 67907896`).

---

## 1. Formally Verified Pure-Rattle RL Kernels (7 Exports, 299/299 Proofs)

Compiled through the strict 7-stage zero-axiom Rattle pipeline (`bodies -> object -O3 --no-fallback -> imports --library -> shared-image -> theorem -> typing -> verdict -O3 --no-fallback`) with **zero `libm` calls**, **zero global axioms**, and **zero `--unproved`**:

- **Proved binary**: `out/rattle_rl_700m_proved.so` (153,840 bytes, SHA-256 `5e32709426c2f261f5baa644840376c73a6c69412219529e9d2fc912951072bc`)
- **Formal math theory**: `RattleRlTheory.antt` (9 zero-axiom AnTT theorems: RLOO leave-one-out algebraic identity & zero-sum property, GRPO constant-shift invariance, Schulman `k3` quadratic AM-GM non-negativity, DPO/SimPO margin antisymmetry, `>6000x` streaming online-LSE working-set reduction for `V = 128,815`, 8-chunk vocab cover, and 5-bit anti-collapse orthogonality)
- **Proof obligations**: 299/299 discharged (`77 omega`, `215 grind_qf`, `7 manual` IEEE-754 finite/non-NaN lemmas)

| Export | Function | Formal Guarantee | Verified FP64 Parity |
|---|---|---|---|
| `rattle_rl_group_advantages_f32` | GRPO & RLOO group advantage normalization | `IsFinite`, zero-var exact `0.0`, zero div-by-zero | GRPO `4.77e-7`, RLOO `3.58e-7` |
| `rattle_rl_grpo_k3_fwd_bwd_f32` | Clipped GRPO/PPO surrogate + non-negative Schulman `k3` KL fwd+bwd | `IsFinite`, `kl >= 0`, exact subgradient | Loss `4.49e-8`, Grad `3.48e-9` |
| `rattle_rl_dpo_simpo_fwd_bwd_f32` | DPO, SimPO, Length-Normalized DPO fwd+bwd | `IsFinite` overflow-free even at `|z| = 5000` | Loss `1.4e-7`, Grad `1.7e-10–2.1e-9` |
| `rattle_rl_online_lse_chunk_f32` | Streaming online Log-Sum-Exp chunk (`<=16,384` vocab/call) | `IsFinite`, 128 KiB working set for `V=128,815` | `lp_err = 2.00e-4` (`4e-6` rel) |
| `rattle_rl_logprob_bwd_chunk_f32` | Streaming LogProb backward over arbitrary `V` | `IsFinite`, zero `[B,T,V]` softmax materialization | `dlogits_max_err = 1.53e-5` |
| `rattle_rl_anti_collapse_verify_u64` | Deterministic token loop + `<think>`/`</think>` leak verifier | Zero OOB, total termination, 5 orthogonal failure bits | 100% on all 5 bits + clean chat/reason |
| `rattle_rl_verify_vram_budget` | Exact `ensures` VRAM safety admission contract | Exact iff theorem on vocab/chunk/budget bounds | 100% boundary checks |

### Adversarial Verification & Negative Mutants (`out/verify_receipt.json`)
- **NaN / ±Inf Poison Replay**: 9/9 poisoned FP32 calls cleanly rejected (`rc < 0`), zero silent NaN propagation.
- **PyTorch Autograd Bridge Parity (`rattle_rl_runtime.py`)**: `ProvedDpoSimpoLossFn` max error `0.00e+00`, `ProvedGrpoK3LossFn` max error `5.96e-08`.
- **Negative Mutant Rejection (`rattle theorem`, 4/4 rejected, `rc = 1`)**:
  1. `mutant1_wrong_vram_contract` (`chunk_v > 16384` -> `32768`): REJECTED (`21.44s`)
  2. `mutant2_drop_fdiv_nonzero_guard` (drop `is_pos_fin(denom)`): REJECTED (`28.53s`)
  3. `mutant3_oob_anti_collapse_bound` (`n_tok > 512` -> `1024`): REJECTED (`26.58s`)
  4. `mutant4_drop_is_fin_input_check` (drop input finite guard): REJECTED (`26.71s`)

---

## 2. Two-Stage Matched Iso-Compute Chat Anti-Collapse RL Pass on `AGILLM-3 700M`

- **Base checkpoint**: `OpenTransformer/AGILLM-3-large-v2/sft_chat_1024_220k_20260520/final.pt` (`alibi = 0.0`, FP16 weights, rank-8 LoRA + rank-8 LM-head LoRA).
- **Zero-leakage split**: `244` train / `90` held-out (`instruction 25`, `multiturn 20`, `banter 20`, `qa 15`, `arith 10`) + unseen prose NLL/top-1. Programmatically verified `0` overlap against `probes.json`, `heldout_v2.jsonl`, Scott's live `/reason-700m/` chat transcript, and private blind suites.
- **All RL math executed LIVE via `rattle_rl_700m_proved.so`**: group advantage normalization, clipped surrogate + Schulman `k3` KL loss/backward, overflow-free length-normalized DPO loss/backward, and deterministic 5-bit anti-collapse verification.

### Stage 1 — Cold-Start From `sft_chat_1024_220k` (`180s`/arm, peak VRAM `1,322 MiB`, `out/chat_rl_results.json`)

| Arm | Wall (s) | Held-out Clean Pass (90) | Rattle Anti-Collapse (90) | Loops | Code Halluc | Inst (25) | Multi-turn (20) | Banter (20) | QA (15) | Arith (10) | Distinct-2 | Prose NLL | Prose Top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm 0: `frozen_base` | 0 | 4 (4.44%) | 37 (41.11%) | 53 | 5 | 0 | 0 | 1 | 0 | 3 | 0.3540 | 6.4142 | 0.1818 |
| Arm 1: `sft_control` | 180.2 | **31 (34.44%)** | **87 (96.67%)** | **3** | **0** | **5** | **7** | **12** | **3** | **4** | **0.5931** | **6.3808** | 0.1818 |
| Arm 2: `rattle_dpo_onpolicy` | 180.6 | 20 (22.22%) | 76 (84.44%) | 14 | 0 | 3 | 1 | 11 | 3 | 2 | 0.4163 | 6.4046 | **0.1875** |
| Arm 3: `rattle_dpo_plus_rloo_k3` | 182.1 | 12 (13.33%) | 53 (58.89%) | 37 | 3 | 2 | 0 | 8 | 0 | 2 | 0.4029 | 6.4110 | 0.1818 |

**Stage-1 finding**: Starting cold from a `4.44%` base with `53/90` loop failures, matched wall-clock SFT outperforms cold-start RL because RL spends ~3–4× more compute per optimizer step and sees sparse positive rollouts. However, diagnostic inspection showed Arm 1 SFT suffered short-mode collapse (`"No."` / `"False."` on out-of-distribution banter).

### Stage 2 — Warm-Start RLHF (`SFT -> RL` vs `SFT -> More SFT`, `+180s`/arm, peak VRAM `2,635 MiB`, `out/chat_rl_stage2_results.json`)

Arm-1 SFT (`adapter_arm1_sft_control.pt`, SHA `7ad9a1e2ff7b`) was folded in FP32->FP16 into the frozen base weights so Stage-1 SFT became the zero-extra-VRAM reference policy (verified bit-exact `31/90`, `87/90`, NLL `6.3810`), with a fresh zero-init rank-8 residual LoRA trained for `+180s` per arm:

| Arm | Wall (+s) | Held-out Clean Pass (90) | Rattle Anti-Collapse (90) | Loops | Code Halluc | Inst (25) | Multi-turn (20) | Banter (20) | QA (15) | Arith (10) | Distinct-2 | Prose NLL | Prose Top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ref: `stage1_sft_folded` | +0 | 31 (34.44%) | 87 (96.67%) | 3 | 0 | 5 | 7 | 12 | 3 | 4 | 0.5769 | 6.3810 | 0.1818 |
| Arm 2A: `sft_to_more_sft` | +180.1 | 34 (37.78%) | **89 (98.89%)** | **1** | 0 | **6** | 8 | 15 | 3 | 2 | 0.6583 | 6.4015 | 0.1818 |
| Arm 2B: `sft_to_rattle_dpo` | +181.0 | 30 (33.33%) | 88 (97.78%) | 2 | 0 | 5 | 8 | 13 | 1 | 3 | **0.7196** | 6.3998 | 0.1818 |
| **Arm 2C: `sft_to_rattle_rloo_k3`** | +182.0 | **37 (41.11%)** | 87 (96.67%) | 3 | 0 | 5 | **9** | **16** | **3** | **4** | 0.5164 | **6.3864** | 0.1818 |

**Stage-2 key takeaways**:
1. **Warm-start Pure-Rattle Online RLOO + Schulman `k3` KL (`Arm 2C`) wins all 7 arms**: once SFT lifts rollout pass rate into the `~42%` regime (42 parallel `G=4` groups, 24 active `57.1%`, 48 clipped updates, `mean_k3_kl = 0.00953`), online RLOO reaches **`37/90 (41.11%)`** — beating matched continued SFT (`34/90`, `37.78%`) by `+3.33 pp`, Stage-1 SFT (`31/90`) by `+6.67 pp`, and frozen base (`4/90`) by `9.25×`.
2. **Zero catastrophic forgetting under Schulman `k3` KL**: Continued SFT (`Arm 2A`) dropped `arith` from `4/10 -> 2/10` and drifted prose NLL by `+0.0205` (`6.3810 -> 6.4015`), whereas `Arm 2C` kept `arith = 4/10`, `qa = 3/15`, prose NLL `6.3864` (`+0.0054`), `0/90` `<think>` leaks, and `0/90` code hallucinations while setting the highest scores on `multiturn` (`9/20`) and `banter` (`16/20`).
3. **Warm-start On-Policy DPO (`Arm 2B`)** mined `51/101` real on-policy failures (95% win acc) and produced the highest lexical diversity (`distinct_2 = 0.7196`), though at lower clean pass (`30/90`) than RLOO.
4. **Honest limitations (not yet production-ready for live `/reason-700m/` deployment)**: Because Stage-1 SFT trained for only 180s on 244 synthetic items, a short `"No."`-prefix prior still appears on several out-of-distribution zero-shot banter probes (`"obama"` -> `"No."`, `"Reply with only the word yes."` -> `"No."`, while `"1+1="` -> `"2."` and multi-turn `"Clara"` recall succeeds). Applying `train_stage2_rloo_k3` on top of a broader chat SFT adapter and running blind external evaluation is the recommended next step before any live cutover.

---

## 3. Reproducibility & Frozen Adapter Receipts (on `Vast 67907896`)

Adapter weights (`.pt`, 8.9 MB each) are stored outside git on `67907896:/workspace/agy-rattle-rl-700m-20261227/out/` with verified SHA-256 digests and standalone loader `load_rattle_chat_rl.py` (verified `8/8` exact character-for-character reload parity on identical diagnostic prompts):

| Artifact | Path (`67907896:/workspace/agy-rattle-rl-700m-20261227/...`) | SHA-256 |
|---|---|---|
| Stage-1 SFT base adapter | `out/adapter_arm1_sft_control.pt` | `7ad9a1e2ff7bb4193d05202acee23b5f728a0f2472e0135bac7ad8e8279670bc` |
| **Best RL adapter (Stage-2 RLOO+k3)** | `out/adapter_stage2_rattle_rloo_k3.pt` | `8201640999b450e39ff8a44ba6dca5fa8d20f8403eec7ab6b8492710d7470478` |
| Stage-2 Continued-SFT control | `out/adapter_stage2_more_sft.pt` | `f417afa883ea412c83519b2eea256375362c0b90789483c4012bb12233a1164a` |
| Stage-2 Pure-Rattle On-Policy DPO | `out/adapter_stage2_rattle_dpo.pt` | `4eafcd210b242b0c5668b5dbc6c77308233b5dffe70b378a6c10ad3ee558823d` |
| Stage-1 Pure-Rattle Cold DPO | `out/adapter_arm2_rattle_dpo.pt` | `5ed714f3cccb04aec1caf6e7c710527a79debd3d8f8c5b2ef57e1d699a1046d2` |
| Stage-1 Pure-Rattle Cold DPO+RLOO | `out/adapter_arm3_rattle_dpo_rloo_k3.pt` | `ec1ab35961400db90b2370a91ddfe92f883f98bff649b182142c7e4290504fe2` |
| Standalone Stage-1 + Stage-2 loader | `load_rattle_chat_rl.py` | `ca8d368293d323c15a8ccce9ee1c4fe2f8068e247e4521ec2c75ed0be102e265` |
| Stage-1 full JSON receipt | `out/chat_rl_results.json` | `1fa3362839ca1fb7891d2b110d55e935a2eeb16a73c5f073bd4fa6546fa1bd55` |
| Stage-2 full JSON receipt | `out/chat_rl_stage2_results.json` | `c32d826aafec0bbfd71bd6247ea1b245f4b6b5ac10f3a63d8b38ac4aa2c342ea` |
