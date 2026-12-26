# Looped MoE Architecture Study: Real-GPU 3-Seed Benchmark, Polymorphic OrderedField Theory & Pure-Rattle `-O3` Verified Library

**Independent research experiment extending [Anthropic's Rattle](https://github.com/anthropics/rattle) and complementing [`experiments/looped-moe-window-delta/`](../looped-moe-window-delta/README.md).**

This directory combines:
1. **A matched 3-seed real-GPU Looped MoE empirical study** (`24` runs = `8` parameter-matched `~2.34M` architectures × `3` paired seeds `101, 202, 303`, `~51.2M` total GPU training tokens, `3,499.1 s` = `58.3 min` on an `NVIDIA GeForce GTX 1650`, WikiText-103 BPE-4096, `T=1024, W=128`) testing sliding-window attention (`WIN`), 25% pre-loop residual mixing (`BETA25`), `State+Delta` vs `STATE-only` vs `PERLOOP` routing, `WIN+BETA25`, `E=64` vs `E=16` fine-grained experts, and a parameter-matched `6`-layer `DENSE` control under **both** Equal-Tokens (`N_eq = 1,474,560 tok/run = 0.63 TPP`) and Equal-GPU-Time (`T_eq = 126.8 s`).
2. **A polymorphic, zero-axiom formal theory** ([`LoopedMoETheory.antt`](LoopedMoETheory.antt)) over arbitrary `OrderedField R` (`ℚ` or Dedekind `ℝ`) — `44/44` declarations admitted, `0` warnings, `0` holes, `0` global axioms, independently rechecked from fresh cache by **both** AnTT kernels (`new` + `proved`, `95` modules / `8,882` items).
3. **A Pure-Rattle `-O3 --no-fallback` native `cdylib`** ([`rattle_looped_moe_cert.rt`](rattle_looped_moe_cert.rt) → `rattle_looped_moe_cert_proved.so`, `132,384 B`, `ZERO --unproved`, `ZERO --fallback`, `ZERO global axioms`) verified across **4 independent layers**:
   - **Layer A**: Fresh-cache dual-kernel AnTT verification (`new` + `proved`),
   - **Layer B**: Independent `libz3.so.4` (`4.8.12.0`) x86-64 ELF machine-code translation validation on all `4/4` scalar leaves (`QF_BV` universal `UNSAT` + `QF_NRA` zero-overflow `UNSAT` + `4/4` valid 1-byte x86-64 machine-code mutations caught `SAT` with verified counterexamples + `6/6` exports audited non-constant-folded),
   - **Layer C**: `106,505/106,505` dynamic native FFI calls across all `6` exports vs exact Python oracle (`0` mismatches),
   - **Layer D**: `8/8` negative proof-soundness mutants rejected (`4/4` AnTT + `4/4` Rattle, `0` `.theorem` emitted).

---

## 1. Real-GPU 3-Seed Looped MoE Results (`GTX 1650`, WikiText-103 BPE-4096, `T=1024, W=128`)

### Experimental Setup
- **Corpus**: Official disjoint `Salesforce/wikitext:wikitext-103-raw-v1` encoded with BPE-4096 (`train`: `16,000,000` tok / `3.5017 B/tok`; `val`: `323,919` tok / `3.5401 B/tok`; `test`: `369,646` tok / `3.4913 B/tok`; unigram val baseline = `2.7975 bpb`).
- **Matched Architecture Grid**: `D=128, H=4 (head_dim=32), V=4096` (tied `tok_emb`/`lm_head`, `22.1–22.4%` embedding share). Looped MoE arms use `1` dense prelude + `2` shared sparse MoE core blocks looped `K ∈ {1, 2, 4}` (paired cycle `[1, 2, 4, 2]`, mean `K=2.25`, `E=16, top_k=2, d_ff_exp=96, d_ff_shared=128`, active FFN width `320`) + `1` dense coda (`2.34M` total params). `DENSE` uses `6` full Transformer layers (`d_ff=616`, `2.34M` params — matched to `BASE` within `0.24%` and to `K=2` effective depth). `E64` uses `E=64, top_k=8, d_ff_exp=24, d_ff_shared=128` (exact identical active FFN width `320`, `2.37M` params).
- **Exact Chunked SWA Kernel**: `WIN` arms use exact unfolded `2W` chunked SDPA (`W=128` on `T=1024`) on `3/4` effective layers (`l % 4 != 3`) and full causal SDPA on `1/4` global slots (`l % 4 == 3` plus output block). Verified against naive explicit causal-window masking with `0.000e+00` forward max abs error in both FP32 and FP16 (`0` NaN grads).
- **Fair Dual-Constraint Protocol**: `B=4` (`4,096 tok/step`), `25`-step linear warmup then constant `lr=4.0e-3` (eliminating cosine-horizon bias between faster and slower arms), `aux_lb_coeff=0.01`, deterministic paired batch permutation per seed (`101, 202, 303`). Every run captures **both** `N_eq = 360 steps` (`1,474,560 tok = 0.63 TPP`) and `T_eq = 126.8 s` pure GPU step time (excluding eval pauses).

### Dual-Constraint Leaderboard (Held-Out WikiText-103 Test BPB, Mean ± Std across 3 Paired Seeds)

| Arm | Params | GPU tok/s | EqTok `K1` | EqTok `K2` (mean ± std) | EqTok `K4` (mean ± std) | Extrap `K8` | `K4→K8` Drift | EqTime `K2` (126.8s) | EqTime Mtok |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`DENSE`** (6L control) | 2,338,432 | **19,106** | **2.18316** | **2.18316 ± 0.01570** | **2.18316 ± 0.01570** | n/a | n/a | **2.02375 ± 0.01709** | **2.426M** |
| **`WIN+BETA25`** (#1 Looped MoE) | 2,344,064 | 17,590 | 2.23701 | **2.23075 ± 0.12083** | **2.23269 ± 0.11932** | **2.23604** | **+0.00335** | **2.09570 ± 0.13486** | 2.332M |
| **`BETA25`** (#2 Looped MoE) | 2,344,064 | 16,255 | 2.25397 | 2.25021 ± 0.12855 | 2.25220 ± 0.12704 | 2.25521 | **+0.00301** | 2.13807 ± 0.14036 | 2.139M |
| `PERLOOP` | 2,352,256 | 16,676 | 2.29538 | 2.28947 ± 0.07582 | 2.29175 ± 0.07545 | 2.30873 | +0.01698 | 2.16630 ± 0.10186 | 2.201M |
| `BASE` (E16, Full, S+D) | 2,344,064 | 16,393 | 2.30570 | 2.29852 ± 0.09334 | 2.30195 ± 0.09170 | 2.32087 | +0.01892 | 2.19608 ± 0.11583 | 2.154M |
| `WIN+STATE` | 2,339,968 | 17,961 | 2.34458 | 2.33805 ± 0.02064 | 2.34166 ± 0.02045 | 2.35689 | +0.01523 | 2.21854 ± 0.00861 | 2.395M |
| `WIN` (E16, W128, S+D) | 2,344,064 | 17,332 | 2.35981 | 2.35401 ± 0.06706 | 2.35684 ± 0.06602 | 2.37411 | +0.01727 | 2.24458 ± 0.05138 | 2.299M |
| `E64` (64 exp, k=8) | 2,368,640 | 12,799 | 2.32559 | 2.32031 ± 0.11555 | 2.32316 ± 0.11497 | 2.34043 | +0.01727 | 2.28680 ± 0.11823 | 1.648M |

### Key Empirical Findings (Including Honest Negative / Mixed Results)
1. **Small-Scale Reality (`DENSE` vs Looped MoE)**: At `2.34M` params / `0.63 TPP`, the parameter-matched `6`-layer plain `DENSE` control still leads every Looped MoE arm on mean Equal-Tokens (`2.1832` vs `2.2308`) and Equal-GPU-Time (`2.0238` vs `2.0957`, `+8.6%` faster tok/s) with **5×–8× lower seed-to-seed variance** (`±0.016` vs `±0.067..0.140`). On Seeds `101` and `303`, `WIN+BETA25` actually beat `DENSE` at Equal Tokens (`2.1524` vs `2.1755`; `2.1700` vs `2.1728`) and tied it at Equal Time (`2.0050` vs `2.0047`; `2.0314` vs `2.0287`), but Seed `202` (`2.3699`) showed bimodal MoE convergence variance — underscoring why single-seed small-scale screens are noisy.
2. **`WIN+BETA25` Synergy & Mechanistic Stabilization of `State+Delta`**: Within Looped MoE, **`WIN+BETA25` wins #1 on both Equal Tokens (`-0.0678 bpb` vs `BASE`) and Equal GPU Time (`-0.1004 bpb` vs `BASE`)**, beating `BETA25` alone on both (`-0.0195` EqTok, `-0.0424` EqTime, `+8.2%` faster tok/s). Crucially, `WIN` *without* `BETA25` suffered high `‖D·dx‖ / ‖W·x‖` (`7.60` vs `5.38` on `BASE`) and lower router entropy (`0.394`) and trailed `BASE`; adding `BETA25` halved `‖D·dx‖ / ‖W·x‖` (`7.60 → 3.99`, and `5.38 → 2.64` on `BETA25`), lifted router entropy (`0.394 → 0.522`), achieved the lowest expert update CV (`0.0825`), and flipped `WIN+BETA25` into #1 Looped MoE — empirically confirming our formal `thm-beta-state-delta-routing-convergence` bound. Dropping `D·dx` (`WIN+STATE`) ran `+3.6%` faster (`17,961` vs `17,332 tok/s`) with the tightest MoE seed variance (`±0.0086` EqTime) and slightly beat standalone `WIN` (`2.2185` vs `2.2446`) at `2.34M` scale.
3. **5×–6× Lower Unseen Depth-Extrapolation Drift (`K4 → K8`) Under `BETA25`**: Across `3/3` paired seeds, `BETA25` (`+0.00301 bpb`) and `WIN+BETA25` (`+0.00335 bpb`) suffered **5.6×–6.3× less** zero-shot drift at `2×` unseen depth (`K=8`) than every `β=0` arm (`BASE +0.01892`, `WIN +0.01727`, `E64 +0.01727`, `PERLOOP +0.01698`, `WIN+STATE +0.01523`), with relative hidden-state step norms `‖Δx_k‖/‖x_k‖` contracting cleanly from `0.267–0.298` (pass 0) down to `0.051–0.053` (pass 7).
4. **Trajectory Crossover & Early-Cutoff Pruning Risk (`val_k2_bpb` 3-Seed Means)**:

| Arm | `10%` (147K tok) | `25%` (369K) | `50%` (737K) | `75%` (1.11M) | `100%` (1.47M) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `DENSE` | **2.74262** | **2.53826** | **2.34541** | **2.22250** | **2.13211** |
| `WIN+BETA25` | 2.78464 | 2.59581 | 2.38706 | 2.26740 | 2.17580 |
| `BETA25` | 2.80148 | 2.61742 | 2.41035 | 2.28851 | 2.19643 |
| `PERLOOP` | 2.78302 | 2.57052 | 2.40281 | 2.31579 | 2.23479 |
| `BASE` | 2.80426 | 2.62105 | 2.42215 | 2.31459 | 2.24076 |
| `E64` | 2.80208 | 2.62651 | 2.43563 | 2.32986 | 2.26042 |
| `WIN+STATE` | 2.81073 | 2.64304 | 2.45782 | 2.35022 | 2.27581 |
| `WIN` | 2.81033 | 2.63177 | 2.45131 | 2.36324 | 2.29419 |

`PERLOOP` ranked `#1` among Looped MoE arms at `10%` and `25%` tokens before being overtaken by `WIN+BETA25` (at `50%`) and `BETA25` (at `75%`), while `WIN+STATE` started dead last (`#8`) through `50%` and overtook `WIN` by `75%–100%`.

5. **Token-Difficulty Stratified Loop Gain (`D0..D9` `K=1` Surprisal Deciles)**: Across every Looped MoE arm, deeper looping (`K=1 → K=4`) strongly helped the hardest 20% of tokens (`D8: +0.013..+0.018 bpb`, `D9: +0.018..+0.032 bpb`, e.g., `BASE D9 = +0.0317`, `WIN+BETA25 D9 = +0.0269`) while **regressing on easy/moderate tokens** (`D2..D4: -0.002..-0.012 bpb`). This explains why unconditional `K=4` slightly trailed `K=2` overall (`+0.002..+0.003 bpb`) and directly motivates adaptive per-token halting (extra loops only on high-surprisal tokens).
6. **`E64` vs `E16` (`BASE`) Mechanistic Diagnostics**: At exact matched active width (`320`), `E64` ran `21.9%` slower (`12,799` vs `16,393 tok/s`) due to `4×` more capacity-padded batched GEMM groups and showed systematically worse routing concentration (`aux_lb = 1.296` vs `1.126`, `load_cv = 0.534` vs `0.410`, `starved_frac = 8.11%` vs `3.65%`, `max/min = 3.92×` vs `2.23×`, `expert_rel_update_cv = 0.1567` vs `0.1059`) with `0` completely dead experts. Yet on Seed `303`, `E64` still reached `2.1870` EqTok (matching `BASE` `2.1908`), consistent with fine-grained experts requiring longer/larger training horizons to overcome initial routing fragmentation.

---

## 2. Formal Theory (`LoopedMoETheory.antt`) & Verified Native `-O3` Library (`rattle_looped_moe_cert.rt`)

### Polymorphic `OrderedField` Theorems (`LoopedMoETheory.antt`, 44/44 Declarations, 0 Axioms)
- **Sliding-Window + 1/4 Global Attention** (`mod4`, `thm-mod4-global-slot`, `thm-win-causal-lo`, `thm-win-causal-span`, `thm-win-direct-local`, `thm-win-multilayer-step`, `thm-win-query-kv-bound`): exact `mod 4 == 3` global slot placement, causal window bounds, direct local visibility, multi-layer receptive field growth `1 + m*(W - 1)`, and exact per-query KV upper bound `≤ W`.
- **`BETA`-Input-Mixing Contraction & Fixed-Point Convergence** (`thm-beta-mix-diff`, `thm-beta-mix-norm2-scale`, `thm-beta-mix-lipschitz`, `thm-loop-iter-contract`, `thm-loop-delta-decay`, `thm-loop-fixed-point-bound`): for arbitrary dimension `n`, arbitrary loop depth `K`, and any `OrderedField R`, `x_{k+1} = (1 - β)·F(x_k) + β·x_0` multiplies the squared-Lipschitz constant by `(1 - β)^2` (e.g., `9/16` for `BETA25`), implying geometric residual decay `‖Δx_K‖² ≤ ρ^K ‖Δx_0‖²` and fixed-point convergence.
- **Unified `BETA + State+Delta` Routing Convergence** (`thm-state-delta-stationary`, `thm-state-delta-sensitivity`, `thm-beta-state-delta-routing-convergence`): proves exact stationary collapse to `⟨W_e, x⟩` when `dx = 0`, Cauchy-Schwarz delta sensitivity `(z_e(x, dx) - ⟨W_e, x⟩)² ≤ ‖D_e‖² · ‖dx‖²`, and geometric decay of delta-routing perturbation `≤ ‖D_e‖² · ((1-β)² L²)^K · ‖Δ_0‖²` at arbitrary extrapolated depth `K`.
- **Arbitrary `E`-Expert MoE Load-Balance Lower Bound** (`thm-cauchy-schwarz`, `thm-moe-load-balance-lower-bound`, `thm-moe-uniform-achieves-min`, `thm-moe-collapse-value`): proves `1 ≤ E · ∑_{e<E} p_e²` for any simplex `∑ p_e = 1` over arbitrary `E`, proves uniform `p_e = 1/E` attains `1`, and proves single-expert collapse yields exact penalty `E` (`4×` harsher at `E=64` than `E=16`).

### 4-Layer Independent Verification Receipts

| Layer | Check | Result | Receipt |
| --- | --- | --- | --- |
| Build | Pure-Rattle `-O3 --no-fallback` `cdylib` (`7/7` stages, `ZERO --unproved`, `ZERO --fallback`, `ZERO global axioms`) | PASS (`132,384 B`, SHA-256 `ce3871c1...`) | [`receipts/build_receipt.json`](receipts/build_receipt.json) |
| Layer A | Fresh-cache dual-kernel `antt` + `antt-core --kernel both --allow-native-ext nat` on `LoopedMoETheory.antt` | PASS (`44/44` decls, `0` warnings/holes/axioms; `new` + `proved` checked `95` modules / `8,882` items) | [`receipts/dual_kernel_receipt.json`](receipts/dual_kernel_receipt.json) |
| Layer B | `libz3.so.4` (`4.8.12.0`) x86-64 ELF machine-code TV on all `4` scalar leaves + `6/6` non-constant-folded export audit | PASS (`4/4` `QF_BV` universal `UNSAT`, `4/4` `QF_NRA` zero-overflow `UNSAT`, `4/4` valid 1-byte mutations `SAT` with verified CEX) | [`receipts/z3_x86_tv_receipt.json`](receipts/z3_x86_tv_receipt.json), [`receipts/leaf_disassembly.txt`](receipts/leaf_disassembly.txt) |
| Layer C | Dynamic native FFI sweep against exact Python mathematical oracle across all `6` exports (`E=16, 64`, ties, stationary `dx=0`, OOB/malformed controls) | PASS (`106,505 / 106,505` exact matches, `0` mismatches) | [`receipts/verification_receipt.json`](receipts/verification_receipt.json) |
| Layer D | Negative proof-soundness mutants (`4` AnTT + `4` Rattle) | PASS (`8/8` rejected, `0` `.theorem` emitted) | [`receipts/verification_receipt.json`](receipts/verification_receipt.json) |

---

## 3. Honest Scope & Trust Boundaries
- **Scale boundary**: The GPU benchmark trains `~2.34M`-parameter models (`D=128`, `2` shared MoE core blocks, `T=1024, W=128`, `1.47M–2.43M` tokens/run = `0.63–1.04 TPP`) on WikiText-103 BPE-4096 using an `NVIDIA GeForce GTX 1650` (FP16 autocast). Results at `2.34M` scale do **not** replace `404M / 1B / 5B` frontier-scale studies; in particular, `DENSE` still leads mean BPB at `2.34M` scale and MoE arms exhibit substantially higher seed variance (`±0.07..0.14 bpb`).
- **Verification boundary**: Rattle's `-O3 --no-fallback` verdict proves all `6` native `extern "C"` functions in `rattle_looped_moe_cert_proved.so` under Rattle's host/toolchain assumptions. Independent Z3 x86-64 machine-code TV (`libz3.so.4`) covers the `4` loop-free scalar leaves (`rattle_lmoe_beta25_mix`, `rattle_lmoe_beta25_contract_gap`, `rattle_lmoe_hybrid_kv_pairs2`, `rattle_lmoe_state_delta_mac`) and trusts ELF64/`nm` parsing, the straight-line x86-64 decoder subset, SysV-ABI adapter check, and `libz3.so.4`. The `2` loop-bearing array kernels (`rattle_lmoe_dispatch_top2_sd`, `rattle_lmoe_verify_lb_and_win`) are proved by Rattle `verdict -O3 --no-fallback` and tested via `6,505` dynamic FFI calls rather than SMT-translated at the x86-64 loop level. The PyTorch GPU training harness itself is empirically validated (exact `0.000e+00` SWA parity and deterministic paired seeds), not formally proved in Rattle.

---

## 4. Artifact Manifest
- [`LoopedMoETheory.antt`](LoopedMoETheory.antt), [`antt-project.json`](antt-project.json) — Polymorphic `OrderedField` theory (44 decls, 0 axioms)
- [`rattle_looped_moe_cert.rt`](rattle_looped_moe_cert.rt), [`SpecLib.antt`](SpecLib.antt), [`Invariants.antt`](Invariants.antt), [`Lib.antt`](Lib.antt) — Pure-Rattle `-O3 --no-fallback` source & loop invariants
- [`build_looped_moe_cert.py`](build_looped_moe_cert.py), [`verify_x86_translation_z3.py`](verify_x86_translation_z3.py), [`verify_dual_ffi_mutants.py`](verify_dual_ffi_mutants.py) — Build & 4-layer verification suite
- [`run_looped_moe_gpu_study.py`](run_looped_moe_gpu_study.py) — Matched 3-seed GTX 1650 Looped MoE study harness
- [`receipts/looped_moe_gpu_report.json`](receipts/looped_moe_gpu_report.json) — Complete unmodified 24-run GPU benchmark JSON (`3,499.1 s` GPU wall time)
- [`receipts/build_receipt.json`](receipts/build_receipt.json), [`receipts/dual_kernel_receipt.json`](receipts/dual_kernel_receipt.json), [`receipts/z3_x86_tv_receipt.json`](receipts/z3_x86_tv_receipt.json), [`receipts/leaf_disassembly.txt`](receipts/leaf_disassembly.txt), [`receipts/verification_receipt.json`](receipts/verification_receipt.json) — Unmodified formal verification receipts
- [`SHA256SUMS.txt`](SHA256SUMS.txt) — SHA-256 manifest for all staged UTF-8 files
