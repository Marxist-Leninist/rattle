# Rattle Proof-Carrying Branch-and-Bound Exact Optimizer

Compact proof-carrying Branch-and-Bound exact integer solvers and independent global-optimality certificate verifiers for **2-constraint binary ILP** and **cardinality-constrained Balanced Max-Cut**, formally proved in AnTT + Rattle and compiled via **unconditional `rattle-cdylib verdict -O3 --no-fallback`** (zero `--unproved`, zero FFI axioms).

## Motivation

In the earlier baseline (`experiments/bounded-exact-optimizer-20261225`), exhaustive DP / enumeration verification left total solve+verify slower than HiGHS solve-only (`30.95 ms` vs `27.20 ms` on `orion_36bin`; `760.38 ms` vs `403.96 ms` on `orion_20cut`), the `-O3` build failed a 3 GiB memory cap, and the native executable was compiled with `--unproved` and no theorem checks.

This experiment resolves all three gaps:
1. **Compact Proof-Carrying Certificates (zero exhaustive re-enumeration):**
   - **2-Constraint Binary ILP (`rattle_pcc_ilp2_solve` / `rattle_pcc_ilp2_verify`):** Pure-integer multi-scale dual pattern search (`D = 10,000`, zero floats, zero external LP library) + most-fractional Branch-and-Bound emitting a compact preorder binary partition tree whose leaves carry exact integer Lagrangian multipliers `(l1, l2, D)`. Verification checks witness feasibility/objective, preorder partition completeness, and exact Nat weak duality at every leaf in $O(|\mathcal{T}| \cdot n)$.
   - **Balanced Max-Cut (`rattle_pcc_cut_solve` / `rattle_pcc_cut_verify`):** Incremental $O(n)$ vertex-gain Branch-and-Bound using exact `alpha ∈ {0, 1, 2}` double-counting bounds (`2 * C_ff ≤ alpha * sum_{x=1} deg_F + (2 - alpha) * sum_{x=0} deg_F`) paired with an exact Nat Lagrangian cardinality threshold `T` (zero negative numbers, zero sorting in the verifier). Verification checks witness cardinality/cut, preorder partition completeness, and every leaf bound in $O(|\mathcal{T}| \cdot n)$.
2. **Machine-Checked Global Optimality Theory (`proof/ProofCarryingBnB.antt` + `proof/Lib.antt`):**
   - 22 dependent-typed AnTT theorems proving arbitrary-length `ProbList` Lagrangian weak duality, arbitrary-length `CutList` `alpha ∈ {0, 1, 2}` double-counting & threshold duality, inductive binary `CertTree` complete partition coverage, the **Global Optimality Theorem**, single-pass incumbent monotonicity, and certificate-vs-exhaustive verification work separation.
   - 807 MIR/overflow/bounds/predicate proof obligations discharged in `proof/Lib.antt` (`rattle-cdylib theorem` RC=0, `typing` RC=0).
3. **Unconditional `rattle-cdylib verdict -O3 --no-fallback` Shared Library:**
   - All 4 C-ABI exports (`rattle_pcc_ilp2_solve`, `rattle_pcc_ilp2_verify`, `rattle_pcc_cut_solve`, `rattle_pcc_cut_verify`) are safe, require-free, fail-closed functions unconditionally admitted by `rattle-cdylib verdict -O3 --no-fallback` (`pcc_bnb_proved.so`, 147,200 bytes, SHA-256 `64e4a02e3e5490f7c3273346062a6ab5d0d4565e8d0263c17a8c13420cdba131`, zero `--unproved`, zero FFI axioms).

## Single-Core Matched Benchmark vs HiGHS (`taskset -c 0`, 15 Alternating Warm Reps)

All benchmarks pin execution to CPU core 0 (`taskset -c 0`), alternate Rattle and HiGHS (`scipy.optimize.milp`, SciPy 1.17.0, `mip_rel_gap=0`) on every repetition after 2 warm-up reps, and assert exact objective agreement on every call.

| Benchmark | Exact Opt | Cert Nodes (Bytes) | Rattle Solve | Rattle Verify | **Rattle E2E (Solve+Verify)** | HiGHS Solve-Only | **E2E vs HiGHS** | **E2E vs Baseline v1** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`orion_36bin`** (36-var 2-cons ILP) | `810` | **3** (`96 B`) | `0.200 ms` | `0.060 ms` | **`0.235 ms`** | `17.524 ms` | **`74.5×`** | **`131.6×`** (vs `30.95 ms`) |
| **`orion_20cut`** (20v/81e Bal. Cut) | `627` | **279** (`8.9 KB`) | `0.536 ms` | `0.113 ms` | **`0.648 ms`** | `325.744 ms` | **`502.4×`** | **`1,172.7×`** (vs `760.38 ms`) |
| **`unseen_48bin`** (48-var 2-cons ILP) | `1429` | **341** (`10.9 KB`) | `5.385 ms` | `0.203 ms` | **`5.553 ms`** | `135.095 ms` | **`24.3×`** | — |
| **`unseen_22cut`** (22v/92e Bal. Cut) | `677` | **543** (`17.4 KB`) | `0.955 ms` | `0.228 ms` | **`1.219 ms`** | `661.326 ms` | **`542.6×`** | — |

- Certificate compression vs baseline v1: **`7,729×`** on `orion_36bin` (`3` nodes vs `23,187` DP states) and **`331.1×`** on `orion_20cut` (`279` nodes vs `92,378` assignments).

## Verification & Fail-Closed Negative Checks

- **Unconditional Build:** 7-step `rattle-cdylib` pipeline (`theorem`, `typing`, `bodies`, `object -O3 --no-fallback`, `imports --library`, `cc -shared`, `verdict -O3 --no-fallback`) passed with RC=0 in `47.2s` total (`receipts/BUILD_RECEIPT.json`).
- **8/8 Fail-Closed Proof & Compiler-Verdict Mutants Rejected (`receipts/MUTANTS_RECEIPT.json`):**
  - 4 AnTT theory mutants (`m1`..`m4`: dropping `1 ≤ D`, weakening `<` to `≤`, allowing `alpha = 3`, weakening cut bound) rejected at `theorem` (RC=1, zero `.theorem` emitted).
  - 2 Rattle `.rt` certificate-predicate mutants (`m5`, `m6`: off-by-one `lhs <= rhs`) rejected at `theorem` (RC=1, zero `.theorem` emitted).
  - 2 C-ABI export soundness mutants (`m7` `requires`-guarded export, `m8` `unsafe` export) rejected at `verdict` (RC=1, zero `.so` emitted).
- **16/16 Adversarial Certificate-Tampering Attacks Rejected (`receipts/STRESS_AND_TAMPER_RECEIPT.json`):** Inflated/suboptimal claimed objectives, infeasible/wrong-cardinality/symmetry-violating witnesses, corrupted dual multipliers, `D=0`, invalid `alpha=3`, corrupted threshold `T`, truncated trees, trailing garbage nodes, fake root `LeafInfeas`, and asymmetric edge weights all rejected with negative error codes.
- **200/200 Randomized Stress Parity (`receipts/STRESS_AND_TAMPER_RECEIPT.json`):** 100 random 2-constraint binary ILPs matched HiGHS (`scipy.optimize.milp`) exactly with `verify == 0`; 100 random Balanced Max-Cut instances matched exact brute-force enumeration with `verify == 0`.

## Layout

- `PROOF-SCOPE.md`: Exact formal vs empirical trust boundaries.
- `proof/ProofCarryingBnB.antt`: 22 machine-checked AnTT global optimality & complexity theorems.
- `proof/Lib.antt`: 807 machine-checked MIR/overflow/bounds/predicate proofs.
- `src/pcc_bnb_proved.rt`: Safe, require-free Rattle implementation of all 4 C-ABI exports.
- `fixtures/`: Frozen `orion_public_36bin.lp` and `orion_20cut_edges.json` fixtures.
- `bench/`: Portable scripts for reproducing the matched benchmark.
- `receipts/`: Machine-generated JSON receipts and compiler axioms summary.
