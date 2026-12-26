# General Polymorphic Linear Algebra, Native `-O3` Rattle `cdylib`, Dual-Kernel & Z3 x86-64 Translation Validation

**Branch**: `experiments/rattle-general-linalg-tv-20261226` (published identically on both `Marxist-Leninist/rattle` and `Marxist-Leninist/rattle-private`)  
**Date**: 2026-12-26  
**Compiler**: Pure Rattle `rattle-cdylib` (`-O3 --no-fallback`, **ZERO `--unproved`**, **ZERO global axioms**, **ZERO manual proof overrides**)

---

## 1. Overview

This work directly addresses the remaining open proof, compilation, verification, and benchmarking gaps noted in prior fixed-size Gram experiments:

1. **General Polymorphic Linear Algebra Library (`GeneralLinearAlgebra.antt`)** — **87 declarations admitted, 0 rejected, 0 holes, 0 warnings, 0 global axioms**, proved polymorphically over **any `OrderedField R`** (covering both exact rationals `ℚ` and Dedekind reals `ℝ`) for **arbitrary finite dimensions `m, n, k`**:
   - **Matrix Algebra & Inverses (`n × n`)**: `nat-dec-eq`, `if-eq`, `sum-cong`/`vanishes`/`swap`/`neg`/`sub`/`peel-zero`, Kronecker `delta`, `matvec-id`, `matmul-id-left`/`right`, `matmul-assoc`, **`thm-left-inv-injective`**, **`thm-inv-unique`**, **`thm-inv-solves`**, **`thm-inv-mul`**.
   - **Elementary Row Operations, Gaussian Elimination & LU (`m × n`)**: `row-add-mat`/`vec`, **`thm-row-add-preserves-sol`** and **`thm-row-add-converse`** (bidirectional solution invariance for `p ≠ q`), **`thm-lu-solve-sound`**.
   - **Arbitrary `k × k` `LDLᵀ` PSD, Realizability, Indefiniteness & Exact Schur Complement**: `PSD`, **`thm-ldlt-sym`**, **`thm-ldlt-quadratic-form`**, **`thm-ldlt-psd`**, **`thm-ldlt-realizable-by-sqrt`** (generalizes 2×2 real Gram realizability to arbitrary `k × k`), **`thm-ldlt-indefinite-witness`**, **`thm-schur-complement-identity`**, **`thm-schur-psd-suff`**, and **`thm-schur-psd-nec`** (exact inductive PSD bi-implication `G` PSD `⟺` Schur complement `S` PSD).
   - **Arbitrary-Rank Orthogonal Projection, Pythagoras, Bessel & Least Squares (`n, k`)**: `Orthonormal`, `proj`, **`thm-orthonorm-coord`**, **`thm-proj-orthog-residual`**, **`thm-proj-idempotent`**, **`thm-proj-symmetric`**, **`thm-proj-norm2-parseval`**, **`thm-residual-orthog-span`**, **`thm-pythagoras-proj`**, **`thm-bessel-inequality`**, **`thm-best-approximation`**.
   - **Exact `2×2` & `3×3` Determinants, Adjugate Identity & Cramer**: **`thm-adj2-mul`**, **`thm-adj3-mul`** (`A · adj(A) = det(A) · I`), **`thm-cramer3-sound`**.

2. **Native `-O3 --no-fallback` Rattle `cdylib` (`rattle_linalg_cert.rt` → `rattle_linalg_cert_proved.so`)**:
   - All 7 Rattle stages passed unconditionally (`bodies`, `object -O3 --no-fallback`, `imports`, `shared-image`, `theorem` `29.95s`, `typing` `2.48s`, `verdict -O3 --no-fallback` `4.79s`) with **`-O3` library tables fitting cleanly** (`138,576 B` ELF, SHA-256 `8ff3f80c0ee15ee8d4ad59105c7756ca07052da8269cbbb5222fdafea179dac7`).
   - Exports **10 non-constant-folded `extern "C"` functions**: 6 overflow-proved guarded scalar leaves (`rattle_la_checked_det2`, `schur_num`, `schur_off`, `dot2`, `row_elim`, `qform2`) and 4 arbitrary-dimension certificate verifiers (`rattle_la_verify_cramer3`, `rattle_la_verify_ldlt_psd`, `rattle_la_verify_indefinite_witness`, `rattle_la_verify_orthog_proj`).

3. **4-Layer Independent Verification & Matched `-O3` Benchmark**:
   - **Layer A (Dual-Kernel Check)**: Fresh isolated cache check (`antt` + `antt-core --kernel both --allow-native-ext nat`) verified by **both `kernel: new` and `kernel: proved`** across all **95 modules / 9,028 kernel items** with `0` extra axioms and `0` unchecked files.
   - **Layer B (x86-64 Machine-Code Translation Validation via `libz3.so.4 4.8.12.0`)**: Extracts actual compiled ELF64 machine bytes (`stub → trampoline → SysV adapter → leaf`) for all 6 scalar leaves, confirms all 10/10 exports are non-constant-folded (`20–288` insns), proves **6/6 `UNSAT`** universally over all `2^192`..`2^320` 64-bit inputs (Proof B1 `QF_BV` exact 64-bit equivalence + Proof B2 `QF_NRA` zero intermediate/final overflow over `ℝ ⊃ ℤ`), and catches **6/6** valid 1-byte machine-code mutations as **`SAT`** with independently Python-verified concrete 64-bit counterexamples.
   - **Layer C1 (Dynamic Native FFI Sweep)**: **`105,000 / 105,000`** calls (`0` mismatches) comparing `rattle_linalg_cert_proved.so` vs matched `c_linalg_baseline.so` (`gcc -O3 -Wall -Wextra -Werror`) vs exact Python `int` / `fractions.Fraction` oracles across all 10 exports (in-domain, corners, singular, arbitrary `n, k ≤ 8` rational `LDLᵀ` PSD, indefinite witnesses, Hadamard/3D/2D scaled orthogonal bases, and malformed/OOB controls).
   - **Layer C2 (Negative Proof-Soundness Mutants)**: **`8 / 8` REJECTED (`rc=1`, `0` `.theorem` emitted)** — 4 AnTT mathematical mutants + 4 Rattle contract/overflow mutants.
   - **Layer D (Head-to-Head Native `-O3` Benchmark)**: Zero-overhead C11 `dlopen` harness (`bench_harness.c`, 5 reps × 200k–10M calls) on `Intel Xeon Processor (Skylake, IBRS, no TSX)` vs `gcc 13.3.0 -O3`.

---

## 2. Verification Summary & Receipts

| Layer / Check | Measured Result | Receipt |
|---|---|---|
| Pure Rattle 7-stage `-O3 --no-fallback` build | **7/7 stages PASS** (`29.95s` theorem, `4.79s` verdict, `138,576 B` `.so`, `ZERO --unproved`, `ZERO axioms`) | `receipts/build_receipt.json` |
| Layer A: Fresh-cache AnTT dual-kernel (`new` + `proved`) | **PASS** (`87` decls, `0` warnings/holes/axioms; `95` modules / `9,028` items checked by BOTH kernels) | `receipts/dual_kernel_receipt.json` |
| Layer B: Z3 `4.8.12.0` x86-64 ELF machine-code TV | **6/6 leaves `UNSAT`** (`QF_BV` over `2^192..2^320` + `QF_NRA` zero-overflow); **10/10** non-constant-folded; **6/6** 1-byte machine-code mutations caught **`SAT`** with verified CEX | `receipts/z3_x86_tv_receipt.json`, `receipts/leaf_disassembly.txt` |
| Layer C1: Dynamic native FFI sweep (`Rattle .so == GCC .so == Python`) | **`105,000 / 105,000` bit-exact (`0` mismatches)** across all 10 exports (`60k` scalar, `15k` Cramer3, `10k` `LDLᵀ` PSD, `10k` indefinite, `10k` orthog-proj) | `receipts/verification_receipt.json` |
| Layer C2: Negative proof-soundness mutants | **8/8 REJECTED (`rc=1`)** (`4/4` AnTT mathematical mutants + `4/4` Rattle contract/overflow mutants) | `receipts/verification_receipt.json` |
| Layer D: Native `-O3` benchmark (`Rattle -O3` vs `gcc 13.3.0 -O3`) | **10/10 bit-identical checksums**; scalar leaves `3.77×–7.94×` slower (dominated by ~40 ns Rattle `_enter` C-ABI adapter boundary); matrix verifiers `1.43×–2.28×` of GCC `-O3` | `receipts/benchmark_receipt.json` |

### Layer D: Head-to-Head Native `-O3` Timings (Median of 5 Reps, `Intel Xeon Skylake`, `gcc 13.3.0 -O3`)

| Export | Calls / Rep | Rattle `-O3 --no-fallback` (ns/call) | GCC `-O3` (ns/call) | Rattle / GCC Ratio | Checksum Match |
|---|---:|---:|---:|---:|---|
| `checked_det2` | 10,000,000 | 56.35 | 10.51 | 5.36× | Exact |
| `checked_schur_num` | 10,000,000 | 44.52 | 8.11 | 5.49× | Exact |
| `checked_schur_off` | 10,000,000 | 50.36 | 7.86 | 6.41× | Exact |
| `checked_dot2` | 10,000,000 | 51.45 | 7.03 | 7.32× | Exact |
| `checked_row_elim` | 10,000,000 | 44.80 | 5.64 | 7.94× | Exact |
| `checked_qform2` | 10,000,000 | 55.96 | 14.84 | 3.77× | Exact |
| `verify_cramer3` | 2,000,000 | 107.33 | 48.99 | 2.19× | Exact |
| `verify_ldlt_psd_6x6` | 200,000 | 1543.45 | 675.72 | 2.28× | Exact |
| `verify_indefinite_witness_8x8` | 500,000 | 454.86 | 318.29 | 1.43× | Exact |
| `verify_orthog_proj_8x6` | 200,000 | 2426.95 | 1113.61 | 2.18× | Exact |

*Honest performance note*: Disassembly of `rattle_linalg_cert_proved.so` (`receipts/leaf_disassembly.txt`) shows that Rattle `-O3` emits compact straight-line leaf arithmetic (`20–34` instructions, including fused `lea rcx, [rdi+rsi*2]` in `qform2`), while the `extern "C"` FFI boundary runs a fixed ~38–44 ns wrapper (`PIC stub → trampoline → _enter` stack-limit check & register spill/reload → `call leaf`). On tiny 6–15 ns scalar calls that boundary dominates (`3.77×–7.94×` GCC `-O3`); on larger matrix verifiers it amortizes down to **`1.43×–2.28×`** of GCC `-O3`.

---

## 3. Honest Scope & Trust Boundaries

- **AnTT dual-kernel check (Layer A)**: Independently checks all 95 `.oantt` modules (`9,028` items) with both `kernel: new` and `kernel: proved` and zero global axioms; it still shares the AnTT surface-to-core elaborator and trusts the native `nat` extension (`--allow-native-ext nat`).
- **Z3 x86-64 translation validation (Layer B)**: Proves universal equivalence (`QF_BV`) and zero signed overflow (`QF_NRA`) on the **actual compiled x86-64 bytes of the 6 scalar leaf functions** plus structural verification of their PIC stubs, trampolines, and SysV C-ABI adapters; it trusts ELF64/`nm` parsing, our straight-line x86-64 decoder semantics (`cmp`, `jcc`, `movabs`, `mov`, `add`, `sub`, `imul`, `lea`, `ret`), and `libz3.so.4`. The 4 loop-bearing matrix verifiers (`cramer3`, `ldlt_psd`, `indefinite_witness`, `orthog_proj`) are proved in Rattle `verdict -O3 --no-fallback` and tested over 45,000 dynamic FFI calls rather than SMT-translated at the x86-64 machine-code level.
- **Native executable certificates**: The compiled `cdylib` enforces bounded integer domains (`|entry| ≤ 2^30`, `2^18`, `4096`, `1024`, or `64` depending on function) and `n, k ≤ 8` for fixed-buffer FFI safety, while the backing theorems in `GeneralLinearAlgebra.antt` hold for arbitrary finite dimensions `m, n, k` over any `OrderedField R`. Full compiler correctness across all Rattle features and Linux kernel / dynamic-linker semantics remain outside this experiment's proved scope.

---

## 4. Reproducing

```bash
# 1. Build & prove the native -O3 --no-fallback cdylib (ZERO --unproved):
python3 build_linalg_cert.py

# 2. Build the matched C11 -O3 baseline:
gcc -O3 -shared -fPIC -Wall -Wextra -Werror c_linalg_baseline.c -o out/c_linalg_baseline.so

# 3. Run Layer B (Z3 x86-64 machine-code translation validation + 6/6 1-byte mutations):
python3 verify_x86_translation_z3.py

# 4. Run Layers A (fresh dual-kernel), C1 (105k FFI sweep), C2 (8 negative mutants), and D (-O3 bench):
python3 verify_dual_ffi_mutants_bench.py
```
