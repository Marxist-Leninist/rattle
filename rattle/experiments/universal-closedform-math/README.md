# Rattle Universal Closed-Form Mathematics Engine, Unbounded-Nat Induction Proofs & Impossibility Taxonomy

Expands Rattle with:
1. **Unbounded-`Nat` inductive closed-form proofs** wired directly into executable Rattle verification (`UniversalClosedForm.antt` + `Lib.antt` `mod proofs` + `main.rt`),
2. **A formal mathematical solvability / impossibility / undecidability classifier** encoding Abel-Ruffini (Galois), Liouville (Risch), and Richardson/Matiyasevich boundaries honestly (no single algorithm can produce elementary closed forms for all mathematics),
3. **A native compiled Rattle `-O3` signed `i128` exact-rational symbolic solver (`universal_solver.rt`)** covering 8 mathematical domains natively, and
4. **A live solver-to-proof auto-certificate round-trip (`generated_cert.rt`)** verified through `rattle theorem`, `rattle typing`, and `rattle verdict`.

## 1. Honest Mathematical Scope & Impossibility Boundaries

No algorithm can produce an elementary closed-form expression for "all mathematics":
- **Abel-Ruffini / Galois Theory:** General polynomials of degree `>= 5` (e.g. `x^5 - x - 1 = 0`, Galois group `S_5`) have no closed-form solution in radicals.
- **Liouville / Risch Obstruction:** Elementary functions such as `int exp(-x^2) dx`, `int x^2 exp(-x^2) dx`, and `int exp(x^3) dx` have no elementary antiderivative (requiring special-function extensions such as `erf`, `Ei`, `Si`, `Gamma`).
- **Richardson / Matiyasevich Undecidability:** Zero-equivalence of real elementary expressions with `|x|, sin, exp, pi, ln 2` and integer solvability of arbitrary multivariable Diophantine equations are undecidable.

Accordingly, Rattle's universal dispatcher classifies every input into 4 formally separated outcomes:
- `1 = SOLVED_ELEMENTARY` (exact closed form found and verified)
- `2 = SPECIAL_FUNCTION_EXTENSION` (Liouville/Risch non-elementary obstruction certified)
- `3 = IMPOSSIBLE_GALOIS_OBSTRUCTION` (Dedekind mod-2/mod-3 `S_5` Abel-Ruffini obstruction certified)
- `4 = UNDECIDABLE_OR_SINGULAR_REFUSED` (singular `det == 0`, zero leading coefficient, or undecidable class)

## 2. Formally Proved Artifacts (`PROOF-RECEIPT.json`)

- **Core proofs (`main.rt` + `Lib.antt` + `UniversalClosedForm.antt`):**
  - `rattle theorem` (`89e55a43`), `rattle typing` (`851da3ca`), `rattle verdict` -> `bench.elf` (`ae6e80bb`, exit `42`).
  - **10 Unbounded-`Nat` theorems in `UniversalClosedForm.antt`:**
    - `gosper-telescoping-ftc` (higher-order discrete Fundamental Theorem of Calculus for any monotone `F : Nat -> Nat` and all `n : Nat`)
    - `faulhaber-1-closed-form` (`2 * Sum k = n(n+1)` for all `n`)
    - `faulhaber-2-closed-form` (`6 * Sum k^2 = n(n+1)(2n+1)` for all `n`)
    - `faulhaber-3-nicomachus` (`4 * Sum k^3 = (n(n+1))^2` for all `n`)
    - `geometric-series-closed-form` (`(r-1) * Sum r^k + 1 = r^n` for all `r >= 1, n`)
    - `second-order-recurrence-closed-form` (`y(n+2) + r1*r2*y(n) = (r1+r2)*y(n+1)` for all `a, b, r1, r2, n`)
    - `cramer-row1`, `cramer-row2` (exact 2x2 Cramer residual identities for all `a..f`)
    - `bounded-sq-lt-u64` and `RattleAssembly.Machine` `LeastSteps 2` (`horner-fast-is-least-steps`)
  - **Wired directly into executable `main.rt` via `Lib.antt` `mod proofs`**, discharging `classify_math_problem`, `faulhaber_closed_form`, `cramer_2x2_exact_cert`, `risch_exp_linear_cert`, and `dedekind_s5_obstruction_cert`.
  - **5/5 deliberately broken negative mutants rejected (`rc = 1`):** `mutant_galois_bypass.rt`, `mutant_liouville_bypass.rt`, `mutant_cramer_wrong_sign.rt`, `mutant_faulhaber_bad_coeff.rt`, `UniversalClosedFormBad.antt`.
- **Live Solver-to-Proof Auto-Certificate (`generated_cert.rt`):**
  - Emitted directly from `librattle_universal_solver.so` solutions for `sum (3k^2+7k+4)`, `int (5+12x+9x^2)e^(3x) dx`, and `x^5 - x - 1 = 0`.
  - Passed `rattle theorem`, `rattle typing`, and `rattle verdict` (`gcert.elf` exit `42`); perturbed `generated_cert_bad.rt` rejected (`rc = 1`).
- **Unproved Native Engine Boundary:** `universal_solver.rt` is compiled via `rattle link --unproved` to native `-O3` `librattle_universal_solver.so` and verified by internal exact residual self-checks plus independent `fractions.Fraction` cross-verification across 11,400 problems (NOT covered by `rattle verdict`).

## 3. Native Rattle Multi-Domain Benchmark (`SOLVER-BENCHMARK-MEASURED.json`)

**11,400 / 11,400** exact cross-verified symbolic problems + **1,366 / 1,366** perturbed negative controls rejected (`0` mismatches):

| Domain | Native Rattle Solver (`universal_solver.rt`) | Verified Cases | Refused / Obstructed | Measured Native Time |
|---|---|---:|---:|---:|
| 1. Linear Algebra | `n x n` exact `i128` rational Gaussian elimination (`n <= 16`) | `2,000` | `250` singular (`rc=4`) | `15.43 ms / 400` (**5.60x** vs Python `Fraction` `86.45 ms`) |
| 2. Summation | Arbitrary-degree Faulhaber polynomial summation (`deg 0..8`) | `1,500` | — | `48.91 ms` |
| 3. Calculus | Exact polynomial `P'(x)` & `int P(x) dx` (`deg 0..12`, FTC check) | `1,500` | — | `20.75 ms` |
| 4. Algebra & Galois | Deg 1-4 + solvable deg-5 + **live Dedekind mod-2/3 `S_5` prover** | `1,100` | **`400` `S_5` unsolvable (`rc=3`)** | `2.82 ms` (400 quintics incl. `x^5-x-1`) |
| 5. Symbolic Integration | **Exact Risch `int P(x)e^Q(x) dx` & Liouville obstruction prover** | `1,000` | **`500` Liouville (`rc=2`)** | `14.06 ms` (catches `e^(-x^2)`, `e^(x^3)`) |
| 6. Differential Equations | 2nd-order linear ODE `a y'' + b y' + c y = P(t)e^(a*t)` (`m=0,1,2`) | `1,000` | — | `14.81 ms` (`334/333/333` resonance split) |
| 7. Recurrences | 2nd-order linear recurrence `a y_{n+2}+b y_{n+1}+c y_n = P(n)` (`m=0,1,2`) | `1,000` | — | `24.09 ms` (`334/333/333` resonance split) |
| 8. Constrained Optimization | Exact KKT / Lagrange Multiplier QP (`[H A^T; A 0]`) | `1,000` | `150` singular (`rc=4`) | `64.54 ms` |
