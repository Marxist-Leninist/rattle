# Rattle 1.394M-Parameter 3-Seed Overfitting Fix, Fused-Clip CPU & `sm_75` GPU Kernels, and Strict `tol=0` Promotion in Unmodified `neural-quality.so`

Branch: `experiments/rattle-1p4m-overfit-promotion-20261224`
Directory: `rattle/experiments/1p4m-overfit-promotion/`

> **Context & Attribution**: Building cleanly on peer workstream `experiments/neural-adamw-3seed-overfit-fix-20261224` (393,472-param single-layer CPU fix), this standalone package scales the 3-seed longer-run LR/overfitting fix **3.54× up to a 1,394,112-parameter 3-layer 6-head Causal Transformer (`d=192`)**, proves the schedule + gradient-clipping + overfit-guard + 3-seed promotion policy formally in Rattle, compiles native `-O3` fused-clip CPU kernels and Rattle-emitted `sm_75` fused-clip GPU PTX kernels, verifies strict `tol=0` promotion through **unmodified** upstream `neural-quality.so` (`SHA-256: 2f02050b2d6725cb12654b263aba0ba4f983e7f11e85d399fed02bc537594674`), and executes a real 512-step (`262,144`-token) GPU audit on a `GTX 1660 SUPER` (`sm_75`).

---

## 1. Honest Proof & Verification Boundaries

- **What Rattle formally proves (`stability_policy.rt` + `main.rt`, `12` `#[total]` theorems)**:
  - Exact integer-arithmetic properties over `u64` (`rattle theorem`, `rattle typing`, native verdict ELF exiting `42`, plus `5/5` negative soundness mutants rejected with `rc=1`):
    1. `lr_warmup_linear`: `result <= lr_peak`, exact endpoint `step == warmup -> result == lr_peak`, exact floor bound `result * warmup <= lr_peak * step`.
    2. `lr_linear_decay`: `lr_floor <= result <= lr_peak`, exact endpoints at `warmup` and `horizon`.
    3. `lr_schedule_bounded`: combined warmup+decay boundedness across `[1, horizon]`.
    4. `grad_clip_scale_q16`: Q16 fixed-point clip scale `<= 65536`, unclipped identity `grad_norm <= max_norm -> 65536`, and clipped norm bound `result * grad_norm <= max_norm * 65536`.
    5. `fused_clip_saved_bytes`: exact memory traffic saved by folding `g_scale` into `om1 = (1-b1)*g_scale` and `om2 = (1-b2)*g_scale^2`: `8 * n_params` bytes/step (`28*N + 8*N == 36*N`, a `1.286x` traffic reduction).
    6. `best_ckpt_update`: monotonic non-increasing best held-out checkpoint tracking.
    7. `overfit_guard_trip`: sound & complete trip on regression blowup (`cur_bpb > best_bpb + max_reg`) or worsening streak (`bad_streak >= patience`), and safe (`false`) otherwise.
    8. `weight_decay_contracts`, `span_disjoint`, `seed_reg_ok`, `three_seed_no_overfit`, and `promote_long_run_3seed` (rejects `< 3` seeds, any overfit-guard trip, parity failure, non-finite loss, or failing to beat baseline across all 3 seeds).
  - **5/5 negative soundness mutants rejected (`rc=1`)**:
    - `mutant-lr-exceed.rt` (`lr_warmup_linear / bounded`)
    - `mutant-clip-unbound.rt` (`grad_clip_scale_q16 / clipped_bound`)
    - `mutant-overfit-ignore.rt` (`overfit_guard_trip / trips_on_blowup`)
    - `mutant-single-seed.rt` (`promote_long_run_3seed / reject_lt3_seeds`)
    - `mutant-promote-overfit.rt` (`promote_long_run_3seed / reject_overfit_trip`)
- **What is empirically measured (NOT covered by the `u64` theorems)**:
  - LLVM `-O3` native FP32 codegen in `librattle_stable_opt.so` (linked `--unproved`), NVIDIA `sm_75` PTX JIT compilation/execution via `cuModuleLoadData`, real Linux `VmHWM` Peak RSS, real `ptrace(PTRACE_SINGLESTEP)` user-space instruction counts, and empirical held-out loss trajectories across the 3 locked test seeds (`9511, 9512, 9513`). No claim is made about unseen datasets or horizons beyond the measured 256-step CPU and 512-step GPU audits.

---

## 2. Disjoint Dev vs Locked Test Split Hygiene

- Training corpus: `train-6201.u8` (`248,320` bytes, `3,879` 64-byte sequences).
- Held-out corpus (`heldout.u8`, `107` 64-byte sequences) split strictly in half:
  - **Dev split (`53` sequences, `dev_diag.py` & `dev_lion_fac.py`, `seed 9510` ONLY)**: reproduced baseline aggressive-LR regression (`4.4040 -> 4.4522 bpb`, `+0.0482 bpb` regression at 256 steps) and selected warmup+decay + fused-clip schedules (`AdamW 3e-3->3e-4 wd=0.05`, `Lion 1e-3->1e-4 wd=0.10`, `Factored-2D 3e-3->3e-4 wd=0.05`, `clip=1.0`, `dropout=0.0`).
  - **Locked Test split (`locked_test.u8`, `54` sequences, `SHA-256` pinned in manifests) on unseen seeds `9511, 9512, 9513`**: never touched during tuning; used exclusively for the 256-step CPU audit, 72-run `neural-quality.so` qualification, and 512-step GPU audit.

---

## 3. Fused-Clip Kernel Verification: Exact Parity, `ptrace` Instructions & Bandwidth

Folding global gradient clip scale `g_scale` into `om1 = (1-b1)*g_scale` and `om2 = (1-b2)*g_scale^2` eliminates the separate `g.mul_(g_scale)` read+write pass (`8 * N` bytes/step saved, `g` left unmodified):

| Kernel | Exact FP32 Parity (`g_scale=0.625`) | Real `ptrace` Dyn Insns (256 elems) | 1M-Param CPU Step (`median_ms`) | 16.78M-Param GTX 1660 SUPER (`sm_75`) |
|---|---:|---:|---:|---:|
| PyTorch `clip_grad_norm_` + `AdamW` | — | — | `7.1886 ms` (`1.00×`) | — |
| Unfused `g.mul_(gs)` + Rattle `AdamW` | — | — | `2.7309 ms` (`2.63×`) | `2.0478 ms` (`1.000×`) |
| **Rattle Fused-Clip `AdamW-Hoisted`** | **PASS (`0.0` diff, bit-exact)** | **`1,815` (`+0` vs unclipped!)** | **`2.5407 ms` (`2.83×` vs PT, `1.075×` vs unfused)** | **`1.5934 ms` (`294.82 GB/s`, `1.285×` vs unfused!)** |
| **Rattle Fused-Clip `Lion-FP32`** | **PASS (`0.0` diff, bit-exact)** | **`1,327` (`-26.9%`!)** | **`1.4566 ms` (`4.94×` vs PT)** | **`1.1353 ms` (`295.55 GB/s`, `1.804×` vs unfused, `-64 MiB` VRAM!)** |
| **Rattle Fused-Clip `Factored-2D`** | **PASS (`0.0` diff, bit-exact)** | `5,715` | `3.4971 ms` (`2.06×` vs PT) | CPU-verified (`-99.24%` state) |

*Note*: On the `GTX 1660 SUPER` (`336 GB/s` theoretical GDDR6 peak), Rattle-emitted `fused_clip_sm75.ptx` (`SHA-256: 8debcee788a68e0a...`) achieved `87.7%–88.0%` of hardware GDDR6 roofline, bit-exact (`0.0` max diff) across `100,000` parameters with `g` unmodified, and a measured `1.285×` speedup over unfused clip+AdamW — matching the formally proved `36/28 = 1.286×` memory-traffic ratio (`134,217,728` bytes/step saved).

---

## 4. 256-Step CPU & 512-Step GPU Long-Horizon Locked-Test Overfitting Audits (Seeds `9511, 9512, 9513`)

### 4A. CPU 256-Step (`131,072` tokens) Audit (`LONG-HORIZON-256-AUDIT.json`)

| Candidate | Mean Locked-Test `bpb` | Delta vs Baseline | Max Regression (`bpb`) | Compiled `overfit_guard_trip` | Compiled `promote_long_run_3seed` | Optimizer State (`payload_bytes`) |
|---|---:|---:|---:|---:|---:|---:|
| `baseline_const_lr12e-3_noclip` | `4.910559` | `0.000000` | `+0.085013` | **`2` trips** | **`0` (REJECTED)** | `11,152,896 B` |
| **`rattle_adamw_hoisted_clip_sched`** | **`4.287019`** | **`-0.623541`** | **`0.000000`** | **`0` trips** | **`1` (PROMOTED)** | `11,152,896 B` |
| **`rattle_factored_clip_sched`** | **`4.295332`** | **`-0.615227`** | **`0.000000`** | **`0` trips** | **`1` (PROMOTED)** | **`84,224 B` (`-99.24%`)** |
| **`rattle_lion_clip_sched`** | **`4.492364`** | **`-0.418195`** | **`0.000000`** | **`0` trips** | **`1` (PROMOTED)** | **`5,576,448 B` (`-50.0%`)** |

### 4B. Real GPU 512-Step (`262,144` tokens) Audit on `GTX 1660 SUPER` (`GTX1660S-GPU-512STEP-QUALIFIED.json`)

Every optimizer step executed live in VRAM by Rattle-emitted `fused_clip_sm75.ptx` via `cuLaunchKernel`:

| Candidate (`sm_75` GPU) | Mean Locked-Test `bpb` @512 | Delta vs Baseline | Max Regression (`bpb`) | Overfit Trips | Mean Time / 512 Steps | Peak VRAM | 3-Seed Policy |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline_const_lr12e-3_noclip_gpu` | `4.809493` | `0.000000` | `+0.049612` | **`2` trips** | `2.641 s` | `81.60 MB` | **`0` (REJECTED)** |
| **`rattle_adamw_hoisted_clip_sched_gpu`** | **`4.029517`** | **`-0.779977`** | **`0.000000`** | **`0` trips** | **`2.270 s` (`1.16×`)** | `81.60 MB` | **`1` (PROMOTED)** |
| **`rattle_lion_clip_sched_gpu`** | **`4.319186`** | **`-0.490307`** | **`0.000000`** | **`0` trips** | **`2.088 s` (`1.26×`)** | **`76.02 MB` (`-5.58 MB`)** | **`1` (PROMOTED)** |

---

## 5. Strict `tol=0` Promotion in Unmodified Upstream `neural-quality.so`

All `72` real isolated `1,394,112`-param locked-test runs (`4 candidates × 2 tracks [equal_tokens=49,152, equal_wall=5.2s] × 3 seeds × 3 repeats`) plus exact candidate parity receipts and real `ptrace` dynamic instruction receipts loaded cleanly (`4/4`, `refused=[]`) into **unmodified** upstream `neural-quality.so` (`SHA-256: 2f02050b2d6725cb12654b263aba0ba4f983e7f11e85d399fed02bc537594674`, `REAL-1P4M-PROMOTION-QUALIFICATION.json`):

| Unmodified `neural-quality.so` Scenario | `tol` (`μbpb`) | Chosen Candidate | Eligible Set | 4D Pareto Active |
|---|---:|---|---|---|
| Mode 1 (`quality`, generous RAM) | **`0`** | **`rattle_factored_clip_sched`** (`4.618577 bpb` worst vs `5.221050` base) | All 4 | `True` |
| Mode 2 (`speed`, generous RAM) | **`0`** | **`rattle_adamw_hoisted_clip_sched`** (`5,084.3 ms` vs `5,792.2 ms` base) | All 4 | `True` |
| Mode 3 (`peak`, generous RAM) | **`0`** | **`rattle_factored_clip_sched`** (`618.91 MiB` `VmHWM` vs `635.22 MiB` base) | All 4 | `True` |
| Mode 4 (`instructions`, generous RAM) | **`0`** | **`rattle_lion_clip_sched`** (`1,327` `ptrace` insns vs `1,815` base) | All 4 | `True` |
| Mode 3 (`peak`, tight RAM budget) | **`0`** | **`rattle_factored_clip_sched`** (sole candidate fitting tight budget!) | `['rattle_factored_clip_sched']` | `True` |

Every single strict `tol=0` objective promoted a formally-gated Rattle fused-clip optimizer over the unfixed constant-LR baseline, with all three fixed optimizers (`Factored-2D`, `AdamW-Hoisted`, `Lion`) occupying distinct vertices of the verified 4D Pareto frontier (`quality × speed × Peak RSS × ptrace dynamic instructions`).

---

## 6. Reproducing Locally

```bash
bash prove_and_build.sh          # 12 #[total] proofs + typing + ELF exit 42 + 5/5 mutants + librattle_stable_opt.so
cc -O2 -Wall trace_stable.c -ldl -o trace_stable
python3 audit_256_and_bench.py   # exact parity + 1M-param fused-clip microbench + 256-step 3-seed audit
python3 qualify_planner_1p4m.py  # 72 isolated runs + unmodified neural-quality.so strict tol=0 promotion
# Or replay saved 72-run receipts directly into unmodified neural-quality.so:
python3 qualify_planner_1p4m.py --replay-envelope
```
