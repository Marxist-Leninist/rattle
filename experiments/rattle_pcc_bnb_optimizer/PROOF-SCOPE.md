# Proof Scope and Trust Boundaries

This document explicitly separates what is **machine-checked** by AnTT and `rattle-cdylib verdict -O3 --no-fallback` from what is **empirically validated** or part of the **trusted computing base (TCB)**.

## 1. Machine-Checked by AnTT (`proof/ProofCarryingBnB.antt`)

Checked by `rattle-cdylib theorem` (RC=0) with zero postulated axioms:
1. **Arbitrary-Length 2-Constraint Binary ILP Weak Duality (`ProbList`):**
   - `thm_lagrangian_list_sum`: For any binary assignment list `ps` and natural numbers `D, l1, l2`, `D * SumObj ps ≤ l1 * SumW1 ps + l2 * SumW2 ps + SumReducedPos D l1 l2 ps`.
   - `thm_lagrangian_weak_duality` & `thm_lagrangian_subtree_prune_sound`: For any `1 ≤ D`, if `D * zfix + l1 * rem1 + l2 * rem2 + SumReducedPos D l1 l2 ps < D * (zbest + 1)`, then every feasible completion satisfies `zfix + SumObj ps ≤ zbest`.
   - `thm_infeas_cap1_prune_sound` & `thm_infeas_cap2_prune_sound`: Exceeding either capacity rules out all completions (`⊥`).
2. **Arbitrary-Length Balanced Max-Cut Double-Counting & Threshold Duality (`CutList`):**
   - `thm_cut_alpha_free_free_bound`: For any `alpha ≤ 2`, if `cff ≤ d1` and `cff ≤ d0`, then `2 * cff ≤ alpha * d1 + (2 - alpha) * d0`.
   - `thm_cut_item_shifted_threshold` & `thm_cut_list_threshold_duality`: Exact Nat shifted-threshold upper bound without negative integers.
   - `thm_cut_subtree_prune_sound`: Combines free-free double-counting and shifted-threshold duality to prove `cfix + CutFixedFree xs + cff ≤ zbest` from the strict `< 2 * (zbest + 1) + r * M` certificate check.
   - `thm_cut_infeas_too_many_ones` & `thm_cut_infeas_too_few_remaining`: Cardinality infeasibility proofs (`⊥`).
3. **Inductive Binary `CertTree` Complete Partition Coverage & Global Optimality:**
   - `thm_cert_tree_covers_all_feasible`: Structural induction on `CertTree` proving that if every leaf satisfies its validity obligation, then every feasible assignment in the root domain satisfies `Obj x ≤ zstar`.
   - `thm_global_optimality_from_witness_and_tree`: Combines a feasible witness `xstar` with `Obj xstar ≡ zstar` and a valid root `CertTree` to establish `Feas xstar × ((x : Assign) → Feas x → Obj x ≤ Obj xstar)`.
   - `thm_monotonic_incumbent_preserves_prune`: Single-pass certificate emission soundness under monotonically improving incumbents.
4. **Certificate vs Exhaustive Verification Cost Separation:**
   - `thm_cert_tree_strictly_faster_than_exhaust` and `thm_exhaust_not_big_o_cert`.

## 2. Machine-Checked by `rattle-cdylib` (`src/pcc_bnb_proved.rt` + `proof/Lib.antt`)

Checked through `theorem` -> `typing` -> `bodies` -> `object -O3 --no-fallback` -> `verdict -O3 --no-fallback` (RC=0, zero `--unproved`, zero FFI axioms):
- **All 807 proof obligations** across all 14 functions in `src/pcc_bnb_proved.rt`, proving absence of integer overflow/underflow, absence of division-by-zero, and in-bounds indexing for every fixed-capacity buffer (`[u64; 64]`, `[u64; 1024]`, `[u64; 4096]`, `[u64; 16384]`).
- **Certificate-predicate postconditions (`#[total]`):**
  - `ilp2_leaf_prune_holds` returns `true` only when `1 ≤ d × d * z_fix + l1 * rem1 + l2 * rem2 + sum_red < d * (z_best + 1)`.
  - `ilp2_infeas_holds` returns `true` only when `(cap1 < used1) ⊎ (cap2 < used2)`.
  - `cut_leaf_prune_holds` returns `true` only when `2 * c_fix + sum_q + r * t_val + sum_exc < 2 * (z_best + 1) + r * m_shift`.
  - `cut_infeas_holds` returns `true` only when `(target_ones < ones_used) ⊎ (ones_used + free_cnt < target_ones)`.
- **Unconditional C-ABI Export Admission:** All 4 `#[unsafe(no_mangle)] pub extern "C" fn` exports are safe and carry zero `requires` clauses; malformed dimensions, out-of-range values, and invalid certificates return negative error codes.

## 3. Empirically Verified / Outside the Machine-Checked Boundary

- **Imperative Preorder-to-`CertTree` Refinement Bridge:** `ProofCarryingBnB.antt` proves global optimality over the inductive `CertTree`, `ProbList`, and `CutList` data types, and `pcc_bnb_proved.rt` formally proves the leaf-pruning predicates and full memory/arithmetic safety of the iterative stack-based preorder verifiers (`rattle_pcc_ilp2_verify` and `rattle_pcc_cut_verify`). The refinement correspondence between the imperative iterative preorder stack / incremental `g0/g1/deg_f` updates and the inductive `CertTree`/`ProbList`/`CutList` definitions is **not** mechanically refined inside AnTT; it is validated empirically via 16 adversarial certificate-tampering tests (16/16 rejected) and 200 randomized stress instances against HiGHS and brute-force enumeration (200/200 exact parity).
- **Problem Size & Value Caps:** The compiled C-ABI routines enforce fixed safe caps (`n ≤ 64`, `cert_nodes ≤ 4096`, `c[i], a1[i], a2[i] ≤ 10^6`, `w[u,v] ≤ 10^5`, `D, l1, l2 ≤ 10^6`); inputs exceeding these bounds fail closed with negative return codes.
- **Trusted Computing Base (TCB):** The `rattle-cdylib` compiler and logic kernel, C linker (`cc`), system `libc`/`libpthread`, Linux OS/CPU, Python `ctypes` FFI caller (which must supply valid non-null buffers matching the array sizes in the C-ABI signatures), and SciPy/HiGHS used as the external benchmark baseline.
