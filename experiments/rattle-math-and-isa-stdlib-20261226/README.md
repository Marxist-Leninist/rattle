# Rattle Reusable Mathematical Libraries & Executable Machine-Semantics Coverage

**Branch**: `experiments/rattle-math-and-isa-stdlib-20261226` (published identically on both `Marxist-Leninist/rattle` and `Marxist-Leninist/rattle-private`)  
**Date**: 2026-12-26  
**Compiler**: Pure Rattle `rattle-cdylib` (`-O3 --no-fallback`, **ZERO `--unproved`**, **ZERO global axioms**)

---

## 1. Overview

This suite expands Scott's Rattle fork along both fronts needed to close the gap with general proof assistants while preserving Rattle's core strength (linking formal proofs directly to compiled native executables):

1. **Broad Reusable Polymorphic Mathematical Library (`ConvexAndOptim.antt`)** — proved polymorphically over **any `OrderedField R`** (covering both exact rationals `ℚ` and Dedekind reals `ℝ`), for **arbitrary finite dimension `n`** and **arbitrary iteration horizon `K`**, with **ZERO global axioms**:
   - **Finite Simplex & Convex Hull**: `SimplexW w n`, `simplex-const`, `simplex-shift`, `simplex-lower-bound`, `simplex-upper-bound`.
   - **Inequalities & Constructive Jensen's Inequality**: `am-gm-two`, `two-ab-le-sum-sq`, first-order supporting-hyperplane convexity (`ConvexSubgrad f g`), **`thm-jensen-finite`** (`f(∑_{i<n} w_i x_i) ≤ ∑_{i<n} w_i f(x_i)` for arbitrary `n`), `square-convex`, **`thm-weighted-moment-ge-mean-sq`** (`(E[X])² ≤ E[X²]`), and **`thm-weighted-variance-identity`** (`∑ w_i (x_i - μ)² = ∑ w_i x_i² - μ²`).
   - **Optimization Convergence**: **`thm-gd-descent-general`**, **`thm-gd-descent-half`** (`0 ≤ η, Lη ≤ 1 ⟹ f(x - ηg) ≤ f(x) - (η/2)‖g‖² ≤ f(x)`), and **`thm-gd-k-step-telescope`** (`∑_{t<K} (η/2)‖g_t‖² ≤ f(x_0) - f(x_K)` for arbitrary `n` and `K`).
   - **Fixed-Point / Contraction Dynamics**: **`thm-banach-contraction`** (`d_k ≤ ρ^k d_0` for arbitrary `k` and `0 ≤ ρ`).
   - **Information Theory**: **`thm-gibbs-kl-nonneg`** (**Gibbs' Inequality**: `KL(p ‖ q) ≥ 0` for arbitrary finite simplex distributions `p, q` under the tangent lower bound `p - q ≤ p · log(p/q)`).
   - **Norm Inequalities**: **`thm-holder-l1-linf`** (`|⟨x, y⟩| ≤ M · ‖x‖₁` whenever `|y_i| ≤ M`) and **`thm-l1-le-n-linf`** (`‖x‖₁ ≤ n · M`).

2. **Turing `sm_75` Hardware Scoreboard, Dependency-Barrier & Cross-Pipe Stall Semantics (`Sm75PipelineHazards.antt`)**:
   - Models the exact **24-bit Turing `sm_75` control word** (`stall`, `wr_bar`, `wait_mask`), 6 hardware dependency barriers (`0..5`), 64-bit register pairs (`(rd, rd+1)` for `IMAD.WIDE`/`LDG`/`STG`), and cross-pipe latencies observed on real GTX 1650 silicon (`4c` ALU→ALU, `5c` `FADD`→`FMNMX`, `6c` ALU→`MUFU`, `8c` `IMAD.WIDE`/ALU→`LDG`/`STG`).
   - Formally proves **all 5 direct `sm_75` SASS AI kernels** (`gelu_tanh`, `silu_bwd`, `softcap_tanh`, `softplus`, `kl_div`) **hazard-free** (`hazard ≡ false`).
   - Formally proves the model **catches both real GTX 1650 silicon bugs** we encountered empirically (`IMAD.WIDE → LDG` with 4-cycle stall and `FADD → FMNMX` with 4-cycle stall) plus missing `LDG` barrier 3 and `MUFU` barrier 0 waits (`hazard ≡ true`).

3. **Exact 64-Bit Modular Bitvector & x86-64 EFLAGS (`CF, OF, ZF, SF`) Semantics (`BitVec64AluSemantics.antt`)**:
   - Proves 15 universal theorems over `[0, 2^64)`: `add64`/`sub64` range, commutativity, identity, inverse cancellation (`sub64 (add64 a b) b ≡ a`, `add64 (sub64 a b) b ≡ a`), `neg64` involution, exact unsigned carry `CF` iff `a + b ≥ 2^64` iff `add64 a b < a`, signed two's-complement overflow `OF` boundary laws, and packed 4-bit EFLAGS bounds.

4. **Compiled Native Executable Rattle `cdylib` (`rattle_math_and_isa.rt` → `rattle_math_and_isa_proved.so`)**:
   - Compiled unconditionally (`-O3 --no-fallback`, `ZERO --unproved`, `131,104 B`, SHA-256 `8f0b9e0c428150b59ae162936653c69462e43a959741f1984b8eaac7e5e8e71c`).
   - Directly links executable `rattle_x86_add64_flags`, `rattle_x86_sub64_flags`, `sm75_*` decoders, `rattle_verify_sm75_cubin_hazards` (raw 2,984-byte ELF `.cubin` pipeline/barrier verifier), and `rattle_gd_descent_certificate_ok` to the AnTT specifications above.

---

## 2. Verification & Soundness Receipts

| Check | Result | Receipt |
|---|---|---|
| Pure Rattle `bodies` → `object -O3 --no-fallback` → `imports` → `theorem` → `typing` → `verdict` | **7/7 stages PASS** (`13.20s` theorem, `4.88s` verdict, `ZERO --unproved`, `ZERO axioms`) | `receipts/build_receipt.json` |
| Negative proof-soundness mutants (`rattle theorem`) | **7/7 REJECTED (`rc=1`, no `.theorem` emitted)** across all 4 files (`ConvexAndOptim`, `BitVec64AluSemantics`, `Sm75PipelineHazards`, `rattle_math_and_isa.rt`) | `receipts/verification_receipt.json` |
| Live native x86-64 `ADD64`/`SUB64` + EFLAGS (`CF,OF,ZF,SF`) oracle tests | **`200,242 / 200,242` bit-exact (`0` mismatches)** across `11×11` corner pairs + `100,000` random pairs | `receipts/verification_receipt.json` |
| Live native Turing `sm_75` ELF `.cubin` hazard audit (`rattle_verify_sm75_cubin_hazards`) | **5/5 clean AI cubins PASS (`rc=0`)**; **6/6 real silicon-bug & corrupted cubins CAUGHT** (`rc=308` IMAD→LDG, `rc=312` FADD→FMNMX, `rc=314` missing LDG/MUFU barrier waits, `rc=205` missing `@P0 EXIT`, `rc=100` bad ELF) | `receipts/verification_receipt.json` |
| Live exact `L`-smooth gradient descent certificates (`rattle_gd_descent_certificate_ok`) | **5,000/5,000 valid accepted**, **10,000/10,000 invalid/oversized rejected** | `receipts/verification_receipt.json` |

### Honest Proof Boundaries
- `ConvexAndOptim.antt` proves algebraic, convexity, optimization, contraction, and Gibbs/KL theorems parametrically over `OrderedField R` (for `thm-gibbs-kl-nonneg`, the real logarithm's tangent inequality `p - q ≤ p · log(p/q)` is taken as an explicit hypothesis rather than a global axiom).
- `Sm75PipelineHazards.antt` models the 13 core FP32/SFU/memory opcodes and single-block straight-line schedules used by our 2,984-byte direct-SASS AI cubins; branching/looping SASS kernels, warp-level divergence, and undocumented hardware micro-architectural quirks remain outside the proved model and continue to require physical GPU qualification.
- `BitVec64AluSemantics.antt` covers 64-bit modular `ADD`/`SUB` and the four core arithmetic flags (`CF`, `OF`, `ZF`, `SF`); `PF`/`AF`, SIMD/AVX, and full x86-64 memory/paging semantics are outside this module's scope.

---

## 3. Reproducing

```bash
# 1. Build & prove all 3 AnTT libraries + executable native cdylib (ZERO --unproved):
python3 build_math_and_isa.py

# 2. Run 200,242 ALU/EFLAGS checks, live sm_75 cubin hazard audit, 15,000 GD checks, and 7 negative mutants:
python3 verify_math_and_isa.py
```
