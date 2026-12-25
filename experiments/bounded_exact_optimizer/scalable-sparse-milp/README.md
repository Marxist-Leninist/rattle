# Scalable Proof-Carrying Hybrid Sparse Rational LP/MILP Engine in Native Rattle

Removes the small-instance caps (`n <= 5`, `m <= 12`, `|a| <= 16`, `|b| <= 32`, `[-16, 16]`, 60-bit / 512-bit fixed ceilings) from `general-sparse-milp-20261225` and resolves the pure multiword-pivot throughput bottleneck from `rational-revised-fast-division-20261225` — **without weakening exact rational certification or relying on any external solver**.

## Architecture: Untrusted FP64 Basis Oracle + Exact Sparse Rational Certification

1. **Unrestricted Canonical Sparse Model & Parser (`parser_scalable.py`, `native_solver/model.rt`)**
   - Supports up to `65,535` variables, `65,535` normalized inequalities, `1,000,000` nonzeros, arbitrary exact rational/decimal coefficients (`<=`, `>=`, `=`, `min`/`max`, signed finite rational bounds, continuous + binary + general integer variables) across LP and free-format MPS formats.
   - Stored internally in dual CSR + CSC sparse format. Unsupported syntax, duplicate terms, or unbounded inputs fail closed.
2. **Native FP64 Schur-Complement Bounded-Variable Dual Simplex (`native_solver/simplex_fp64.rt`)**
   - Pure native Rattle (`-O3 --no-fallback`) — zero external solver dependency (no HiGHS, Clp, GLPK, or Python calls).
   - Exploits finite variable bounds to initialize at an always-dual-feasible all-slack basis (zero Phase I), factors only the $r \times r$ active structural/row Schur complement with sparse Eta updates, uses Harris two-pass + Bound-Flipping Ratio Test (BFRT), deterministic dual perturbation anti-cycling, warm-starting across B&B children, and early dual-bound cutoff.
   - Treated strictly as an **untrusted candidate basis oracle**.
3. **Exact Arbitrary-Precision Sparse Rational Certification & Polish Fallback (`native_solver/big_int.rt`, `native_solver/exact_cert.rt`)**
   - Zero-allocation `i128` fast path (`BigInt::Small(i128)`) with seamless promotion to arbitrary-precision little-endian `u32` limbs (`BigInt::Big`), cross-cancelled exact `BigRat` reduction, and binary Stein/Euclidean GCD.
   - Factors the $r \times r$ active submatrix once via Markowitz-ordered sparse exact rational LU to compute and verify exact primal $x^*$, exact nonnegative dual $y^* \ge 0$ with $A_{\text{ext}}^T y^* = c$ and strong duality $c^T x^* = y^{*T} b_{\text{ext}}$, or exact Farkas contradiction $A_{\text{ext}}^T y^* = 0, y^{*T} b_{\text{ext}} < 0$.
   - Whenever FP64 lands on a numerically imperfect basis (e.g., $10^{-11}$ near-parallel ill-conditioned constraints), seamlessly invokes warm-started **exact rational bounded-variable dual simplex polish** with Bland's anti-cycling rule. Zero approximate fallbacks.
4. **Native Proof-Carrying Branch-and-Bound (`native_solver/main.rt`)**
   - Runs natively inside the compiled Rattle solver with diving/best-bound hybrid search, pseudo-cost variable selection, exact rounding + continuous sub-LP primal heuristics, exact integer-objective floor pruning ($\lfloor y^T b \rfloor \le L$ strictly when every nonzero-cost variable is integer), and sound dual-subtree collapsing.
   - Emits a compact preorder sparse binary certificate (storing only nonzero dual multipliers with exact `BigRat` limbs).
5. **Two Completely Independent Zero-Search Exact Verifiers + Zero-`--unproved` Rattle/AnTT Formal Proofs**
   - **Independent Native Rattle Verifier (`native_verifier/main.rt`):** Compiled separately with zero solver/simplex/B&B code imported.
   - **Independent Pure-Python `Fraction` Verifier (`verify_scalable.py`):** Zero solver code; standard-library `fractions.Fraction` only.
   - **Formal Rattle + AnTT Proof Crate (`proof/`):** 11 AnTT soundness theorems (`SparseMilpCertBounds.antt`) + 9 `#[total]` bi-directional Rattle contracts (`sparse_milp_cert_contracts.rt`), verified with **zero `--unproved` flag** (`rattle theorem RC=0`, `rattle typing RC=0`, `rattle verdict RC=0` -> executable ELF `RC=0`), with **9/9 targeted adversarial negative mutants rejected (`RC=1`)**.

---

## Paired All-Case Same-Core Qualification (156 Models, 3 Alternating Warm Trials)

All benchmarks ran on the same single CPU core with preconstructed HiGHS inputs (`scipy.optimize.milp`, `mip_rel_gap=0`) alternating `[native, highs_default, highs_presolve_off]` across 3 warm trials per model. Both inclusive exact verification timings are reported:
- **Native+NVer**: native Rattle solve + independent compiled Rattle exact verifier (`rattle-cert-verify`).
- **Native+PyVer**: native Rattle solve + independent pure-Python `fractions.Fraction` verifier (`verify_scalable.py`).
- **HiGHS Default**: HiGHS solve-only (floating-point tolerance, no independent exact certificate).

| Benchmark Suite | Scale ($n$ vars) | Exact Certified | Native+NVer (s) | Native+PyVer (s) | HiGHS Default (s) | Speedup (NVer / PyVer) | Cases Faster vs HiGHS (NVer / PyVer) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`general-sparse-60`** (frozen) | $1 \dots 5$ | **60 / 60** | **0.0224** | **0.0390** | 0.1927 | **8.61× / 4.94×** | **60/60 / 60/60** |
| **`rational-simplex-48`** (frozen) | $10 \dots 50$ | **48 / 48** | **0.0666** | **0.1679** | 0.2131 | **3.20× / 1.27×** | **46/48 / 38/48** |
| **`fresh-40-60-12`** (frozen) | $40 \dots 60$ | **12 / 12** | **0.0302** | 0.0730 | 0.0627 | **2.08× / 0.86×** | **12/12 / 3/12** |
| **Combined 120 Frozen** | $1 \dots 60$ | **120 / 120** | **0.1192** | **0.2799** | 0.4685 | **3.93× / 1.67×** | **118/120 / 101/120** |
| **`unseen-large-36`** (new unseen) | $60 \dots 200$ | **36 / 36** | 15.7069 | 48.2325 | **3.0815** | 0.20× / 0.06× | **19/36** (med 1.33×) / 9/36 |

### Direct Comparison Against Prior Branches
- **All 6 previously slower cases on `general-sparse-60` eliminated (`60/60` faster, min ratio `4.09×`):**
  - `random_mixed_45`: `102.54 ms` (`0.114×`) -> **`0.620 ms`** (`7.46×` faster than HiGHS; `165×` faster than prior solver).
  - `random_mixed_33`: `42.92 ms` (`0.207×`) -> **`0.600 ms`** (`7.94×` faster than HiGHS).
  - `random_mixed_23`: `36.45 ms` (`0.727×`) -> **`0.622 ms`** (`10.23×` faster than HiGHS).
  - `random_mixed_35`: `14.81 ms` (`0.767×`) -> **`0.528 ms`** (`8.35×` faster than HiGHS).
  - `random_mixed_13`: `2.72 ms` (`0.878×`) -> **`0.350 ms`** (`9.54×` faster than HiGHS).
  - `flow`: `4.67 ms` (`0.883×`) -> **`0.281 ms`** (`11.14×` faster than HiGHS).
- **`rational-simplex-48` (previously `46/48` certified in `132.53s`):** Now **`48/48` certified** in **`0.0666s`** (`1,990×` faster than prior composite exact run, `3.20×` faster than HiGHS). Both previously unfinished models are now exact-certified faster than HiGHS: `signed_mixed_48` = **`12391/72`** in **`5.37 ms`** (HiGHS `10.92 ms`), and all six `KKT_sparse_50_0..5` certified in **`27.84 ms` combined** (vs `native_revised_fast` certifying `1/6` in `15.292s`).
- **Unseen `60..200`-variable models (`unseen-large-36`, `36/36` certified):**
  - Faster than HiGHS (inclusive of independent native exact verification) on **19/36** models: 6/6 Farkas infeasible LPs up to `n=200` (`1.92 ms` vs `6.22 ms`), 6/6 Set Cover binary MILPs up to `n=120` (`1.22 ms` vs `7.67 ms`), 4/4 Signed Mixed MILPs up to `n=120` (`2.74 ms` vs `6.74 ms`), plus 2/6 Fixed-Charge MILPs and 1/8 KKT LPs.
  - **Honest limitation where HiGHS remains faster:** On the 6 dense multi-knapsack binary MILPs (`unseen_mknap_60..120`, where HiGHS uses MIP presolve and Gomory/cover cutting planes not yet implemented here — e.g. `unseen_mknap_120_0` took `13,987` B&B nodes / `10.31s` vs HiGHS `1.57s`) and on dense `120..200`-variable KKT LPs (`unseen_kkt_120..200`, where exact multiword rational basis LU takes `25–210 ms` vs float-only HiGHS `10–17 ms`).

---

## Independent Verification, Forged Controls, Cutoffs, Polish & Parser Qualification

- **Adversarial forged-certificate rejection:** **`2,018 / 2,018` (`100.0%`)** forged/corrupted certificates across **48 distinct forgery classes** (status forgery, upper/lower bound tampering, negative/zero/duplicate/out-of-range dual multipliers, stationarity breaks, invalid integer splits, non-canonical zero-padded `BigInt` limbs, count mismatches, truncated/trailing frames) **REJECTED by BOTH** independent verifiers (`rattle-cert-verify` AND `verify_scalable.py`).
- **Budget cutoff & partial-tree bounds:** **`20 / 20`** passed across budgets `{0, 1, 2, 5}` covering `unknown`, `feasible_unproven`, and `optimal_certified` with exact independently verified frontier bounds and gaps.
- **Exact rational polish fallback:** Verified live on crafted $10^{-9}\text{--}10^{-11}$ ill-conditioned rational problems (`ill_cond_near_parallel_opt` triggered `polish_pivots=1` and certified exact optimum `1000000001`; `ill_cond_tiny_infeas_1e11` certified exact Farkas infeasibility; `ill_cond_big_den_rational` certified exact `30000011500000148/100000001`).
- **Unrestricted LP & free-format MPS parser:** **`20 / 20`** end-to-end exact solve+verify roundtrips across `n = 2 .. 200` (`unseen_kkt_200_0`, `unseen_farkas_200_0`, `unseen_setcover_120_0`, `unseen_signed_mixed_120_0`, `fixed_charge_50`, `signed_mixed_48`, etc.) + **`14 / 14`** malformed inputs rejected fail-closed.
- **Formal Rattle + AnTT proofs (zero `--unproved`):** `rattle theorem RC=0`, `rattle typing RC=0`, `rattle verdict RC=0`, verdict ELF exec `RC=0`, **`9 / 9`** targeted negative mutants rejected (`RC=1`). See `PROOF-SCOPE.md` for exact formal scope boundaries.

## Reproduction
```bash
# 1. Build native solver & independent native verifier with pinned Rattle compiler (-O3 --no-fallback)
RATTLE=/path/to/rattle RATTLE_LIBRARY=/path/to/rattle/library bash native_solver/build.sh
RATTLE=/path/to/rattle RATTLE_LIBRARY=/path/to/rattle/library bash native_verifier/build.sh

# 2. Run zero-`--unproved` formal proofs, verdict ELF, and 9 negative mutants
PROOF_BASE=/path/to/checked-proof-base bash proof/check.sh

# 3. Run full 5-part 156-model qualification & 2,018-forgery test suite
python3 run_full_qualification.py
```
