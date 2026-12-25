# Formal Proof Scope & Honest Verification Boundaries

This document explicitly separates what is **machine-checked in AnTT / Rattle with zero `--unproved` flag** from what is **compiled with `--unproved` as an untrusted certificate producer and verified at runtime**.

## 1. Machine-Checked Formal Proof Artifact (`proof/`, ZERO `--unproved`)

Verified using the pinned Rattle compiler (`sha256: e3139e4e16e06c7e297405d232fd7d6b14137e4082320cf549ba79e213cd67ae`) against the checked Rattle logic and pre-proved `core` crate:
- `rattle theorem`: **`RC=0`** (`sparse_milp_cert.theorem`, `sha256: e6a9ea6232c6c79a236e86f4baa5e05c7ced76e35fcc3d66ae497c3d65acb0f3`)
- `rattle typing`: **`RC=0`** (`sparse_milp_cert.typing`, `sha256: b13fbb2396fa282117c7710ad3144d3b050625a56946df6a3d6646dbf592d5e3`)
- `rattle verdict` (**NO `--unproved` flag**): **`RC=0`** (`sparse_milp_cert_verdict.elf`, `sha256: 7868382d9415db8dfd205bab79d11f58ecbd856097534ae951522db6d4478958`)
- Verdict ELF execution: **`RC=0`** (`1.54 ms`)
- Targeted adversarial negative mutants: **`9 / 9` REJECTED (`RC=1`)**

### Proved AnTT Theorems (`proof/SparseMilpCertBounds.antt` — 11 Theorems)
1. `weak-duality-row-monotone`: Nonnegative multiplier row monotonicity ($y \ge 0 \land ax \le b \implies y \cdot ax \le y \cdot b$).
2. `weak-duality-prunes-box`: Transitivity of dual upper bound to incumbent ($c^T x \le y^T b \le L \implies c^T x \le L$).
3. `farkas-strict-gap`: Strict negativity gap for unsigned-offset Farkas contradictions ($p < n \implies p + 1 \le n$).
4. `bnb-split-strict-progress`: Strict box width shrinkage on both children $[lo, k]$ and $[k+1, hi]$ for $lo \le k < hi$.
5. `bnb-split-disjoint`: Strict disjointness of integer branch partitions ($k < k + 1$).
6. `bnb-tree-node-envelope`: Binary B&B tree node envelope ($e \le B \implies 2e + 1 \le 2B + 1$).
7. `collapse-cross-monotone`: Cross-multiplication monotonicity for dual-subtree collapsing.
8. `limb-add-bound`: Exact `u32` limb addition carry bound ($a + b + c \le 2^{33} - 1$).
9. `limb-mac-bound`: Exact `u32` limb multiply-accumulate `u64` overflow-freedom ($a \cdot b + \text{acc} + c \le 2^{64} - 1$).
10. `neg-floor-tight`: Tight bounds on negative rational floor magnitude ($q d + r \le (q+1) d < q d + r + d$).
11. `int-obj-floor-prune`: Exact integer-objective floor pruning soundness ($c^T x \in \mathbb{N}, d \ge 1, c^T x \cdot d \le \text{num} < (\text{inc}+1) d \implies c^T x \le \text{inc}$).

### Proved `#[total]` Bi-Directional Rattle Contracts (`proof/sparse_milp_cert_contracts.rt` — 9 Contracts + `main`)
1. `rattle_limb_add_carry` — exact `u32` limb addition + carry bound.
2. `rattle_limb_mac_u64` — exact `u32` MAC overflow-freedom (`<= u64::MAX`).
3. `rattle_neg_floor_mag` — exact negative rational floor magnitude (`n <= result*d < n+d`, exact on `n % d == 0`).
4. `rattle_farkas_admit_gate` — bi-directional `iff` admission gate for Farkas witnesses (rejects non-positive multipliers, nonzero stationarity residual, or $y^T b \ge 0$).
5. `rattle_dual_prune_gate` — bi-directional `iff` admission gate for weak-duality pruning and dual-subtree collapsing.
6. `rattle_int_obj_floor_prune_gate` — bi-directional `iff` gate restricting integer-objective floor pruning strictly to `all_obj_int == 1 && inc_is_int == 1 && dual_num < (inc_int + 1) * dual_den`.
7. `rattle_bnb_split_guard` — bi-directional `iff` guard enforcing `var < n`, `is_int == 1`, and `lo <= k < hi`.
8. `rattle_milp_status_verdict` — bi-directional `iff` global MILP status classification (`unknown`, `feasible_unproven`, `optimal_certified`, `infeasible_certified`).
9. `rattle_tree_budget_gate` — bi-directional `iff` coverage and budget envelope guard (`expanded <= budget`, `1 <= nodes <= 2 * budget + 1`).

### Negative Mutants Rejected (`9 / 9`, `RC=1`)
- `m01_farkas_allow_zero` (`<` weakened to `<=`)
- `m02_farkas_skip_nonneg` (drops `all_y_nonneg == 1`)
- `m03_dual_flip_ineq` (slackens dual bound by `+ 1`)
- `m04_dual_skip_stationarity` (drops `stat_match == 1`)
- `m05_split_allow_hi_eq_k` (`k < hi` weakened to `k <= hi`)
- `m06_status_forge_optimal_open` (claims `optimal_certified` despite open frontier $> L$)
- `m07_neg_floor_off_by_one` (drops `+ 1` on nonzero remainder)
- `m08_limb_add_drop_carry` (drops incoming carry)
- `m09_int_floor_allow_cont` (drops `all_obj_int == 1` guard on integer-objective floor pruning)

## 2. What Is NOT Formally Proved End-to-End (Explicit Boundaries)

- **Native solver executable (`native_solver/`):** Compiled via `rattle build --unproved -O3 --no-fallback` using `std`/`alloc`/`Vec`/`f64`. Its FP64 Schur-complement dual simplex, Markowitz exact LU factorization, exact rational polish, and native B&B search are **not** formally proved by a single end-to-end Rattle theorem — they are treated strictly as an **untrusted certificate producer**.
- **Independent runtime verifiers (`native_verifier/` and `verify_scalable.py`):** `native_verifier/` is compiled separately with `--unproved` (zero solver code imported) and `verify_scalable.py` runs on CPython's `fractions.Fraction`. Neither verifier binary is itself compiled via `rattle verdict`; instead, **every single emitted certificate across all 156 benchmark models, 20 budget cutoffs, 3 ill-conditioned exact-polish cases, and 20 LP/MPS roundtrips was verified independently by BOTH verifiers**, and **2,018 / 2,018 forged certificates across 48 forgery classes were rejected by BOTH verifiers**.
- **No external or unobserved hardware claims:** All timings are same-core Linux x86-64 measurements on the host system, comparing preconstructed HiGHS (`scipy.optimize.milp`) solve-only against our solver + independent exact verification. No claim is made about unobserved hardware or dense industrial MIPLIB instances requiring presolve and cutting-plane separation.
