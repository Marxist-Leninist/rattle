# Rattle Universal Analytical Closed-Form Mathematics Suite

Extends our Rattle fork from algebraic/rational closed-form solving (`experiments/rattle-universal-closedform-math-20261224`) into **universal analytical closed-form mathematics**: symbolic transcendental differentiation, quadratic-pole `ln + atan` / partial-fraction integration, exact `i128` trigonometric-exponential and logarithmic integration, exact definite integrals (Gamma, Beta, Gaussian moments, Cauchy contour residues), analytical inverse Laplace transforms, nonlinear Bernoulli & resonant Cauchy-Euler ODEs, 1D Wave & Heat PDEs, and exact formal power-series Lagrange inversion (Lambert $W$, $\arcsin$, Catalan) plus generalized hypergeometric ${}_p F_q$ holonomic unification.

## Honest Mathematical & Proof Boundaries

No single algorithm can produce an elementary closed-form expression for every mathematical problem. This suite explicitly encodes and enforces the classical obstructions:

| Class | Meaning | Examples & Mechanism |
| --- | --- | --- |
| `1` — `ELEMENTARY_ANALYTICAL` | Solved in elementary functions (`exp`, `ln`, `sin`, `cos`, `atan`, `sqrt`, `sinh`, `cosh`, rationals) | Symbolic AST derivatives, rational `ln+atan`, $\int e^{ax}(P_c\cos bx + P_s\sin bx)\,dx$, $\int P(x)(\ln x)^k\,dx$, Bernoulli/Cauchy-Euler ODEs, Wave/Heat PDEs, 2nd-order inverse Laplace |
| `2` — `HOLONOMIC_SPECIAL_FUNCTION` | Non-elementary closed form in holonomic / special functions (Liouville-Risch boundary) | $\text{erf}(z)$, Bessel $J_0(z)$, Lambert $W(z)$, ${}_p F_q$ hypergeometric series, Gamma/Beta/Gaussian/Cauchy definite forms |
| `3` — `ALGEBRAIC_GALOIS_NONRADICAL` | Non-solvable Galois group (Abel-Ruffini $S_5$ boundary) | Quintics such as $x^5 - x - 1 = 0$ (requires Bring radical / elliptic theta; proved in `universal-closedform-math`) |
| `4` — `TRANSCENDENTAL_UNDECIDABLE_OR_NONINTEGRABLE` | Undecidable identity, Painleve non-integrable, finite-time blowup, or pole/domain singularity | Richardson zero-testing obstruction, Bernoulli finite-time blowup ($u \le 0$), divergent integrals, ${}_p F_q$ non-positive integer denominator poles |

### Proof Boundary Distinction

- **Formally Proved (`rattle theorem` + `rattle typing` + `rattle verdict` -> ELF exit `42`):**
  - `AnalyticalClosedForm.antt` + `Lib.antt` + `main.rt`: unbounded-$\mathbb{N}$ formal differential algebra (Leibniz product symmetry & associativity, **unbounded-$\mathbb{N}$ inductive Power Rule** $D(x^{n+1}) \equiv (n+1)x^n$), formal power-series Cauchy product linearity & scaling, Euler Gamma factorial recurrence & Beta symmetry, d'Alembert 1D Wave PDE operator annihilation $u_{tt} \equiv c^2 u_{xx}$, nonlinear Bernoulli ODE linearization, exact ODE integrability gate, 4-way analytical taxonomy classifier, and a `RattleAssembly.Machine` `LeastSteps 2` optimality certificate.
  - `bench.theorem` (`5.515s`, `368,988 KiB` RSS), `bench.typing` (`2.257s`), `bench.verdict` -> `bench.elf` (`3.009s`, exit `42`).
  - **5/5 negative mutants rejected** (`rc = 1`): `mutant_leibniz_missing_term.rt`, `mutant_dalembert_wrong_speed.rt`, `mutant_bernoulli_bad_factor.rt`, `mutant_richardson_bypass.rt`, and `AnalyticalClosedFormBad.antt` (false power rule).
  - **Live auto-emitted analytical certificate** (`generated_analytical_cert.rt`, emitted directly from `librattle_analytical_engine.so` outputs for trig-exp integration, Cauchy-Euler double resonance $m=2$, and Lambert $W(z)$ order-4 composition vanishing $W(z)e^{W(z)} = z + O(z^5)$): passed `rattle theorem` (`5.209s`) + `typing` (`2.084s`) + `verdict` (`3.057s`) -> `gcert.elf` exit `42`, with perturbed `generated_analytical_cert_bad.rt` rejected (`rc = 1`).
- **Compiled Native Library (`rattle link --unproved`, runtime & cross-verified):**
  - `analytical_engine.rt` -> `librattle_analytical_engine.so` (`-O3 --no-fallback`, `361 KB`, pure `no_std` Rattle with zero `libm` calls). Because it uses `rattle link --unproved`, it is **not** covered by a compiler-side machine-code theorem; every module is verified instead by internal analytical self-checks plus independent external cross-verification in `verify_analytical_engine.py`.

## Measured Cross-Verification Summary (`ANALYTICAL-BENCHMARK-MEASURED.json`)

**12,000 analytical problems verified + 1,500 singular/blowup/pole/perturbed controls rejected = 13,500 total checks (0 failures):**

| Module | Domain | Verified | Measured Accuracy / Speed |
| --- | --- | ---: | --- |
| 1 | Symbolic AST DAG Differentiation + Pure `no_std` Elementary Eval (`exp, ln, sin, cos, atan, sqrt, sinh, cosh`) | 2,000 | Max rel err `1.51e-15` ($f$), `2.60e-15` ($f'$); `22.62 ms` / 2,000 ASTs |
| 2 | Rational Quadratic-Pole Integrator (500 irreducible `ln+atan`, 500 double-pole, 500 distinct real poles) | 1,500 | Max rel Gauss-Legendre err `1.86e-14` |
| 3 | Exact `i128` Trig-Exp Integrator $\int e^{ax}(P_c\cos bx + P_s\sin bx)\,dx$ | 1,500 | 100% exact `Fraction` match; max quad err `1.23e-14`; **7.09x** faster than Python `Fraction` |
| 4 | Exact `i128` Logarithmic Integrator $\int P(x)(\ln x)^k\,dx$ | 1,500 | 100% exact `Fraction` match; max quad err `6.55e-15` |
| 5 | Exact Definite Integrals (375 Gamma, 375 Beta, 375 Gaussian moments, 375 Cauchy residues) | 1,500 | 100% exact `Fraction` match; max quad err `4.80e-12` |
| 6 | Analytical Inverse Laplace Transform (500 under-, 500 critically-, 500 over-damped) | 1,500 | IVT + Laplace integral + max 4th-order ODE residual `6.27e-10` |
| 7 | Nonlinear Bernoulli ODE (500), Exact `i128` Cauchy-Euler Resonance $m\in\{0,1,2\}$ (500), 1D Wave & Heat PDEs (500) | 1,500 | Bernoulli max residual `2.22e-15`; PDE max 4th-order FD err `2.35e-09` |
| 8 | Exact `i128` Lagrange Inversion (500: Lambert $W$, $\arcsin$, $\ln(1+z)$, Catalan) & Hypergeometric ${}_p F_q$ (500: $\exp, \ln, \arctan, \text{erf}, J_0$) | 1,000 | Exact Lambert $W$: `1, -1, 3/2, -8/3, 125/24, -54/5, 16807/720, -16384/315`; Catalan: `1, 1, 2, 5, 14, 42, 132, 429` |

## Reproducing on `geth`

```bash
python3 prove_analytical.py        # Formal Rattle theorem + typing + verdict + 5 negative mutants
bash build_analytical.sh           # Build -O3 native librattle_analytical_engine.so
python3 verify_analytical_engine.py # 12,000 problems + 1,500 controls + live auto-certificate verdict
```
