# Sakana DiffusionBlocks Slow-Network Idle Training (`rattle_dblock_idle_v1`)

Zero-axiom formally proved Rattle C-ABI governor + matched 2-seed GPU ablation
evaluating what a slow-WAN auxiliary worker (Node 4 `vast:67907896`, GTX 1650,
measured `50.67 s` median `queue_wait_s`, ~85–90% idle wall time) should compute
during WAN wait windows without disturbing live hub cadence.

## 1. Zero-Axiom Proved Rattle Library (`rattle_dblock_idle_v1.rt`)
- Artifact: `librattle_dblock_idle_v1_proved.so` (`132,976 B`, SHA-256 `85d6d6816ebcd71d30a97033172c4d66efa90df9a2d195a3bdc44765ab70813c`)
- Verification: `84/84` proof obligations, `0` user/global axioms, `rattle-cdylib verdict -O3 --no-fallback`, `7/7` adversarial negative mutants rejected, `20,000/20,000` differential C-ABI oracle checks passed.
- 7 total `extern "C"` exports (zero `requires` clauses; full runtime bounds proved for all `u64`):
  - `rattle_dblock_idle_decide` (strict hub-fresh & sync non-starvation, stale-after-send block, `>=2000ms` idle dwell, Prelude age & step caps)
  - `rattle_dblock_credit_unique` / `rattle_dblock_credit_total` (never inflates unique tokens with replay)
  - `rattle_dblock_edm_cskip_q16` / `rattle_dblock_edm_loss_weight_q16` (Sakana/EDM convex `c_skip in [0,1]` and clamped loss weight)
  - `rattle_dblock_trust_region_q16` (cosine drift rejection + exact norm cap)
  - `rattle_dblock_mem_budget_ok` (4 GB GTX 1650 VRAM headroom gate)

## 2. Matched 2-Seed GPU Ablation (WikiText-2 Disjoint Hub/Local/Dev/Test, 4.8M Dory-ELR Proxy)
- **Phase 1 (Hidden-State MSE Arms — Important Negative Finding)**:
  - `A0` Idle-Wait Baseline: `test K4 = 3.13607 BPB`, `cosTrue = -0.05452`
  - `A1` Dot Bridge Replay (`R=1` fresh-noise MSE): `test K4 = 3.14105 BPB` (**`+0.00498` WORSE**), `cosTrue = -0.08724`
  - `A2` Local Frozen-`h*` MSE: `test K4 = 3.14095 BPB` (`+0.00488` worse)
  - `A3` Hybrid Bridge + Local `h*` MSE: `test K4 = 3.14000 BPB` (`+0.00393` worse)
  - *Mechanism*: Extra MSE steps against frozen/stale `h*` pull the shared core toward an old fixed-point attractor (`cosTrue < 0`) instead of improving next-token prediction.
- **Phase 2 (True Sakana Sec.5.5 Local-Data Next-Token LM-CE via Periodically Synced Frozen Prelude+Coda — 2/2 Seed Win, 0 Hub Bridges!)**:
  - `A0` Idle-Wait Baseline: `test K4 = 3.13982 BPB`, `dGain = -0.06410`, `cosTrue = -0.07752`
  - `A4` Sakana 1-Pass Noisy Local-Data Core + Frozen-Coda LM-CE (`0` bridges): **`test K4 = 3.13251 BPB` (`-0.00731` better, 2/2 seeds)**, `dGain = -0.09299`, `cosTrue = -0.00667`, 33% less compute than K4
  - `A6` Rattle-Governed Local `K=4` Core + Frozen Prelude/Coda LM-CE (`0` bridges): **`test K4 = 3.13025 BPB` (`-0.00957` better, 2/2 seeds)**, **`cosTrue = +0.08683` (ONLY positive true-gradient alignment!)**
  - `A5` Hybrid (Hub-Bridge MSE + Local LM-CE): `test K4 = 3.13856 BPB` (`-0.00126`), confirming hidden-state MSE drags against LM-CE.

## 3. Caveat & Next Production Gate
Proxy ablation validates the algorithmic mechanism on real WikiText-2 data (`<536 MiB` VRAM); scaling `A4`/`A6` to live 700M Node 4 requires staging FP16 frozen Prelude+Coda (~405 MiB within GTX 1650's `1,386 MiB` free VRAM) + chunked LM-head CE and running a matched 700M held-out K4 NLL qualification before modifying live training.
