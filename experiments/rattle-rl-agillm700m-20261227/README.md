# Pure-Rattle Formally Verified RL Engine (`rattle_rl_700m_proved.so`) + AGILLM-3 700M Chat Anti-Collapse RL Suite

Zero-axiom, zero-`--unproved`, zero-`--fallback` Pure-Rattle (`-O3 --no-fallback`) RL kernel suite and PyTorch autograd bridge built for **AGILLM-3 700M** (`VOCAB = 128,815`, `D = 1024`, `24` blocks) on memory-constrained 4–6 GB Turing GPUs (`GTX 1650` / `GTX 1660 S`).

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

### Adversarial Verification & Negative Mutants
- **NaN / ±Inf Poison Replay**: 9/9 poisoned FP32 calls cleanly rejected (`rc < 0`), zero silent NaN propagation.
- **Negative Mutant Rejection (`rattle theorem`, 4/4 rejected, `rc = 1`)**:
  1. `mutant1_wrong_vram_contract` (`chunk_v > 16384` -> `32768`): REJECTED (`21.44s`)
  2. `mutant2_drop_fdiv_nonzero_guard` (drop `is_pos_fin(denom)`): REJECTED (`28.53s`)
  3. `mutant3_oob_anti_collapse_bound` (`n_tok > 512` -> `1024`): REJECTED (`26.58s`)
  4. `mutant4_drop_is_fin_input_check` (drop input finite guard): REJECTED (`26.71s`)

## 2. PyTorch Autograd Bridge & Chat Anti-Collapse Preference RL Harness

- `rattle_rl_runtime.py`: Drop-in `ProvedRattleRLEngine`, `ProvedGrpoK3LossFn`, `ProvedDpoSimpoLossFn`, and `chunked_seq_logprobs` for 4 GB GPUs.
- `chat_rl_700m.py`: Matched iso-compute 4-arm comparison on `AGILLM-3 700M` (`sft_chat_1024_220k`):
  - Arm 0: Frozen `sft_chat_1024_220k` base
  - Arm 1: Matched wall-clock Continued-SFT Control
  - Arm 2: Pure-Rattle On-Policy Negative-Mined Length-Normalized DPO + RPO anchor
  - Arm 3: Pure-Rattle DPO Warm-Start + Live Online RLOO + Schulman `k3` KL
- `load_rattle_chat_rl.py`: Standalone loader compatible with multi-turn `User: ...\nAssistant:` format.

*(GPU RL pass results are appended below once the queued non-preempting GTX 1650 lease `L7a66f7ddc6` completes.)*
