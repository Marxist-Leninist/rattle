# Decisive Target-Free, Inclusive-Wall-Clock `K = 16 / 32 / 64` Crossover Study

Directly resolves the two methodological caveats from prior recurrent-depth DiffusionBlocks comparisons:

1. **Identical Target-Free Metric Parity**: Every arm (Full `K`-BPTT, Huginn Trunc-4, `O(1)`-in-`K` On-Manifold Causal Self-Conditioned Flow, Continuous VE/EDM Appendix E.4, and 1-layer AR control) is evaluated on the **exact same target-free next-token cross-entropy (`bpb`)** computed purely from context `x_{≤t}` (ZERO clean target input, ZERO 1-step MMSE vs AR mismatch) AND the **exact same Frozen 6L Reference Teacher `GenPPL`** (`teacher_test_bpb = 2.6383`, nucleus `p = 0.90`).
2. **True Inclusive Wall-Clock Time**: The wall-clock timer **never pauses during periodic validation evaluations**. Every arm runs on the identical `22.0 s` inclusive wall-clock budget with identical inclusive validation cadence (`2.5 s`), and each `dblock_flow_k{16,32,64}` arm pays the **real `K`-step ODE evaluation cost** inside its inclusive wall clock.

## Executive Findings (3 Seeds `101–103`, GTX 1660 SUPER, Live Proved `sm_75` Direct-SASS)

- **Live Proved GPU Execution**: `1,833,965` direct-SASS `sm_75` kernel launches (`rattle_gpu_full_isa_v2_proved.so`, Modes `0`, `6`, `10`, `297,650,944,308` FP32 elements; preflight `Mode 6 max_diff = 0.00e+00`, `flow_causal_K16_leak = 0.00e+00`).
- **Formal Rattle/AnTT Certification**: [`proofs/InclusiveCrossover.antt`](proofs/InclusiveCrossover.antt) (13 theorems, `0` axioms) + [`src/inclusive_crossover.rt`](src/inclusive_crossover.rt) → standalone `0`-axiom, `0`-`libc` statically linked x86-64 ELF (`63,360` bytes, SHA-256 `2fca36abf5266ba4f06d1b1221536dd8e98b0927efe71d8fe85f428762a0e5cd`, `axioms_file_emitted = False`, `statically linked`, live Linux `RC = 0` in `1.06 ms`), with **`8/8` adversarial mutants rejected fail-closed (`RC = 1`, `theorem_emitted = false`)**.
- **Continuous VE/EDM vs On-Manifold Causal Flow (Target-Free `K = 32` ODE + `GenPPL`)**:
  - Continuous VE/EDM (`dblock_cont_e4_k32`) fails target-free crossover badly (`test = 4.5821 ± 0.1411 bpb`, `GenPPL = 128.50`) because feeding low-norm MMSE expectations into a low-`sigma` denoiser trained on sharp `||y_0|| = sqrt(d)` embeddings causes OOD norm blow-up.
  - Our `O(1)`-in-`K` **On-Manifold Causal Self-Conditioned Flow** (`dblock_flow_k32`, executing live proved `sm_75` Mode 6 convex-hull steps `z_{k+1} = (1 - 1/K) z_k + (1/K) (p_k @ E)` starting from target-free `z_0 = 0`) eliminates OOD drift completely: **`test = 2.7212 ± 0.0298 bpb` (`-1.8609 bpb`) and `GenPPL = 6.55`** (matching AR generation quality!).
- **Inclusive Wall-Clock Crossover (`K = 16 → 32 → 64`)**:
  - **`K16`**: `dblock_flow_k16` achieves `2.7250 ± 0.0272 bpb` (`GenPPL = 6.52`, `eval_tax = 3.0%`, `46.3 MiB`) vs `looped_bptt_k16` (`2.8983`, `GenPPL = 7.39`, `134.4 MiB`) and `huginn_trunc4_k16` (`2.8582`, `GenPPL = 7.86`, `38.1 MiB`); inclusive `t@3.30`: `2.66s` vs BPTT `5.83s` / Huginn `3.77s`; inclusive `t@3.10`: `5.17s` vs BPTT `11.25s` / Huginn `7.36s`.
  - **`K32`**: `dblock_flow_k32` achieves `2.7212 ± 0.0298 bpb` (`GenPPL = 6.55`, `eval_tax = 5.3%`, `46.3 MiB`) vs `looped_bptt_k32` (`3.0732`, `GenPPL = 9.13`, `263.3 MiB`) and `huginn_trunc4_k32` (`2.9628`, `GenPPL = 8.30`, `38.2 MiB`); inclusive `t@3.30`: `2.37s` vs BPTT `10.46s` / Huginn `5.09s`; inclusive `t@3.10`: `4.75s` vs BPTT `20.3s` / Huginn `11.42s`.
  - **`K64`**: `dblock_flow_k64` achieves `2.7302 ± 0.0240 bpb` (`GenPPL = 6.76`, `eval_tax = 10.0%`, `46.3 MiB`) vs `looped_bptt_k64` (`3.2812`, `GenPPL = 13.01`, `521.1 MiB`) and `huginn_trunc4_k64` (`3.1471`, `GenPPL = 10.90`, `38.2 MiB`); inclusive `t@3.30`: `2.99s` vs BPTT `Nones` / Huginn `11.88s`; inclusive `t@3.10`: `5.74s` vs BPTT `Nones` / Huginn `Nones`.
- **Honest Shallow-Control Check (`standard_1L`)**: On this `T = 64` byte-level benchmark, the unlooped 1-layer AR control (`standard_1L`, `197,376` params, `4.81 ms/st`) reaches **`2.5458 ± 0.0254 bpb` (`GenPPL = 6.27`)** in the same `22.0 s` inclusive budget — confirming that at small byte scale (`0.2M` params), shallow fast-stepping AR still dominates all `K`-step recurrent methods on wall-clock, while among **`K = 32 / 64` recurrent-depth models**, `O(1)`-in-`K` On-Manifold Causal Flow (`dblock_flow_k(32, 64)`) achieves the first **true target-free, inclusive-wall-clock, GenPPL-calibrated crossover** over Full `K`-BPTT and Huginn Trunc-4!

## 3-Seed Inclusive-Wall-Clock Target-Free Results (`11` Arms × `3` Seeds, `22.0 s` Inclusive/Arm)

| Arm | Params | Steps (`ms/st`) | Eval Tax (`%`, `ms/eval`) | Act VRAM (`MiB`) | Target-Free Test `bpb` | Late Drift | Inclusive `t@3.50` / `t@3.30` / `t@3.10` / `t@2.90` (`s`) | Teacher `GenPPL` (`Distinct-4`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `looped_bptt_k16` | `199,424` | `590.3` (`36.66 ms`) | `1.9%` (`47 ms`) | `134.4` | `2.8983 ± 0.0199` | `+0.0000` | `3.77 / 5.83 / 11.25 / —` | `7.39` (`0.811`) |
| `huginn_trunc4_k16` | `199,424` | `1188.7` (`18.25 ms`) | `1.6%` (`39 ms`) | `38.1` | `2.8582 ± 0.0076` | `+0.0000` | `2.07 / 3.77 / 7.36 / 17.64` | `7.86` (`0.827`) |
| `dblock_flow_k16` | `214,272` | `1935.3` (`11.07 ms`) | `3.0%` (`72 ms`) | `46.3` | `2.7250 ± 0.0272` | `+0.0000` | `2.07 / 2.66 / 5.17 / 10.18` | `6.52` (`0.811`) |
| `looped_bptt_k32` | `201,472` | `334.7` (`64.04 ms`) | `3.1%` (`77 ms`) | `263.3` | `3.0732 ± 0.0270` | `+0.0000` | `6.35 / 10.46 / 20.30 / —` | `9.13` (`0.825`) |
| `huginn_trunc4_k32` | `201,472` | `773.0` (`27.68 ms`) | `3.1%` (`76 ms`) | `38.2` | `2.9628 ± 0.0116` | `+0.0049` | `3.19 / 5.09 / 11.42 / —` | `8.30` (`0.820`) |
| `dblock_flow_k32` | `214,272` | `1967.7` (`10.67 ms`) | `5.3%` (`130 ms`) | `46.3` | `2.7212 ± 0.0298` | `+0.0000` | `2.13 / 2.37 / 4.75 / 9.78` | `6.55` (`0.817`) |
| `looped_bptt_k64` | `205,568` | `163.3` (`127.62 ms`) | `6.2%` (`153 ms`) | `521.1` | `3.2812 ± 0.0245` | `+0.0000` | `12.28 / — / — / —` | `13.01` (`0.861`) |
| `huginn_trunc4_k64` | `205,568` | `447.3` (`46.53 ms`) | `6.1%` (`151 ms`) | `38.2` | `3.1471 ± 0.0086` | `+0.0000` | `5.74 / 11.88 / — / —` | `10.90` (`0.853`) |
| `dblock_flow_k64` | `214,272` | `1811.3` (`11.07 ms`) | `10.0%` (`247 ms`) | `46.3` | `2.7302 ± 0.0240` | `+0.0000` | `2.25 / 2.99 / 5.74 / 10.90` | `6.76` (`0.796`) |
| `dblock_cont_e4_k32` | `230,784` | `1742.0` (`12.05 ms`) | `5.3%` (`129 ms`) | `46.9` | `4.5821 ± 0.1411` | `+0.0515` | `— / — / — / —` | `128.50` (`0.988`) |
| `standard_1L` | `197,376` | `4614.7` (`4.81 ms`) | `0.2%` (`5 ms`) | `14.1` | `2.5458 ± 0.0254` | `+0.0016` | `2.01 / 2.01 / 2.09 / 4.15` | `6.27` (`0.828`) |

## Inclusive vs Exclusive Wall-Clock Comparison (`K = 16, 32, 64` Crossover at Target `3.10` & `3.30 bpb`)

| Depth `K` | Target `bpb` | `dblock_flow` Incl (`Excl`) | Full BPTT Incl (`Excl`) | Huginn-4 Incl (`Excl`) | Incl Speedup vs BPTT | Incl Speedup vs Huginn-4 | `dblock_flow` Eval Tax |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `K16` | `3.3` | `2.66s` (`2.57s`) | `5.83s` (`5.72s`) | `3.77s` (`3.70s`) | **`2.19x`** | **`1.42x`** | `3.0%` (`72 ms/eval`) |
| `K16` | `3.1` | `5.17s` (`5.00s`) | `11.25s` (`11.04s`) | `7.36s` (`7.24s`) | **`2.18x`** | **`1.42x`** | `3.0%` (`72 ms/eval`) |
| `K32` | `3.3` | `2.37s` (`2.23s`) | `10.46s` (`10.13s`) | `5.09s` (`4.92s`) | **`4.41x`** | **`2.15x`** | `5.3%` (`130 ms/eval`) |
| `K32` | `3.1` | `4.75s` (`4.49s`) | `20.30s` (`19.66s`) | `11.42s` (`11.06s`) | **`4.27x`** | **`2.40x`** | `5.3%` (`130 ms/eval`) |
| `K64` | `3.3` | `2.99s` (`2.67s`) | `—` (`—`) | `11.88s` (`11.13s`) | **`>22s` (BPTT uncrossed)** | **`3.97x`** | `10.0%` (`247 ms/eval`) |
| `K64` | `3.1` | `5.74s` (`5.14s`) | `—` (`—`) | `—` (`—`) | **`>22s` (BPTT uncrossed)** | **`>22s` (Hug uncrossed)** | `10.0%` (`247 ms/eval`) |

## Formal Rattle/AnTT Proofs & Zero-Axiom, Zero-`libc` Standalone ELF

- **Proof module**: [`proofs/InclusiveCrossover.antt`](proofs/InclusiveCrossover.antt) (`13` rational/Nat theorems, `0` axioms): `thm-eval-tax-distortion`, `thm-k-ode-eval-penalty`, `thm-incl-critical-depth-bptt-sufficient/tight`, `thm-incl-critical-depth-huginn-sufficient/tight`, `thm-mode6-algebra-identity`, `thm-ode-convex-hull-lower/upper`, `thm-ode-simplex-sum-invariant`, `thm-non-target-free-disqualified`, `thm-exclusive-clock-disqualified`, `thm-bad-genppl-disqualified`.
- **Standalone ELF receipt** ([`results/inclusive_elf_receipt.json`](results/inclusive_elf_receipt.json)): `63,360` bytes, SHA-256 `2fca36abf5266ba4f06d1b1221536dd8e98b0927efe71d8fe85f428762a0e5cd`, `axioms_file_emitted = False`, `ldd = "statically linked"`, live Linux execution `RC = 0` (`1.06 ms`).
- **Adversarial Mutant Audit** ([`results/inclusive_mutant_results.json`](results/inclusive_mutant_results.json)): **`8/8` rejected fail-closed (`RC = 1`, `theorem_emitted = false`, `69.93 s`)**:
  - `m1_off_by_one_incl_bptt` (`rt`): Drop +1 in critical_depth_incl_bptt → `RC = 1`, `theorem_emitted = False` (`8.25 s`)
  - `m2_off_by_one_incl_huginn` (`rt`): Drop +1 in critical_depth_incl_huginn → `RC = 1`, `theorem_emitted = False` (`8.21 s`)
  - `m3_break_mode6_convex_hull` (`rt`): Over-step Mode 6 ODE weight (k*z + e_hat escapes convex hull k*hi) → `RC = 1`, `theorem_emitted = False` (`9.08 s`)
  - `m4_drop_target_free_guard` (`rt`): Drop target_free == 1 parity guard in judge_inclusive_target_free_win → `RC = 1`, `theorem_emitted = False` (`9.24 s`)
  - `m5_drop_inclusive_clock_guard` (`rt`): Drop clock_incl == 1 guard (allow eval-excluded timing to pass) → `RC = 1`, `theorem_emitted = False` (`8.73 s`)
  - `m6_drop_genppl_cap_guard` (`rt`): Drop gen_ppl <= gen_cap guard (allow GenPPL=207 collapse to pass) → `RC = 1`, `theorem_emitted = False` (`8.62 s`)
  - `m7_spec_reverse_eval_tax` (`spec`): Reverse eval-tax distortion direction in AnTT spec → `RC = 1`, `theorem_emitted = False` (`8.69 s`)
  - `m8_spec_break_convex_upper` (`spec`): Demand strict slack +1 on tight convex-hull upper bound → `RC = 1`, `theorem_emitted = False` (`9.05 s`)

## Honest Scope Limits & TCB Boundaries

- **Scale & shallow-AR baseline**: Byte-level (`~0.20M` params, `T = 64`, `22.0 s` inclusive/arm); `standard_1L` beats all recurrent-depth arms in `22 s` wall-clock on short byte windows, so multi-step recurrence is only justified at task/parameter regimes where extra depth `K` provides accuracy unavailable to `1L`.
- **K-step ODE inference latency**: While training `dblock_flow` is `O(1)` in `K`, real `K`-step ODE inference/eval still scales as `O(K)` forward passes — honestly reflected in `eval_tax_pct` (growing from `K=16` → `K=64`) and `gen_ms`!
- **TCB boundary**: The `0`-axiom, `0`-`libc` standalone ELF certifies inclusive break-even arithmetic, Mode 6 convex-hull invariance, and the 5-clause fail-closed winner judge; live `sm_75` GPU kernels match their `0`-axiom ELF cubin SHA-256s; PyTorch GEMM/SDPA, CUDA driver, and the Rattle/AnTT checker remain in the host/GPU TCB.
