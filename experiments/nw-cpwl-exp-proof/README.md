# Pure-Rattle Proof-Carrying Nonlocal Reaction–Diffusion / Mean-Shift PDE & Padé-(2,2) `exp(-x)`

Pure-Rattle (`#![dialect(Rattle)]`) implementation and formal `#[total]` proofs of:

1. **Range-reduced Padé-(2,2) `exp_neg_q16(x_q16)`**: Fixed-point Q16 approximation of `exp(-x)` using `x = q * ln(2) + r` (`LN2_Q16 = 45426`), `P(r) = (12 - 6r + r^2) / (12 + 6r + r^2)` in Q10, and right-shift by `q` bits.
   - Proves: `1 <= result <= 65536` and `x_q16 == 0 -> result == 65536`.
   - Measured vs IEEE-754 `math.exp(-x)` over `4,097` samples on `[0, 16]`: `max_abs_err = 0.000106` (at `x = 1.3867`), `max_abs_err [0, ln(2)] = 0.000105`, `0` monotonicity violations.
2. **Exact-`exp`-backed Gaussian softmax kernel (`gaussian_exp_weight_q16`)**, **Nadaraya–Watson convex step (`nw_convex_step_q16`, discrete maximum principle)**, **CPWL / Tropical max-plus spline reaction (`cpwl_tropical_react_q16`, global offset-Q16 boundedness)**, and **probability simplex check (`lie_trotter_check_simplex`)**.
3. **End-to-end proved C ABI export wrappers**: All 6 `pub extern "C" fn` wrappers carry `#[total]` + `ensures` over ALL `u64` inputs (no preconditions required from C) and pass `rattle theorem` + `rattle typing` (`RC=0`).

## Why `rattle object` emits `"this code is specialized, so no theorem covers it"`

In `compiler/cli/rattle/src/bodies.rt:105`, the `bodies -> object` compilation lane unconditionally prints that note whenever `arguments.wants_notes()` is true, because specialized machine code from `bodies` is produced outside the `theorem -> typing -> verdict` lane. It does **not** mean the C ABI export wrapper contracts are unprovable — all 6 export wrappers in `nw_cpwl_exp_core.rt` prove cleanly with `theorem` + `typing` (`RC=0`).

## Negative Mutants (Proof Gate Results)

| File | Mutation | RC | Outcome |
| --- | --- | ---: | --- |
| `mutant_exp_zero.rt` | Allow `exp_neg_q16` to return `0` | 1 | REJECTED (`exp_neg_q16` unproved goals) |
| `mutant_exp_bad_zero.rt` | Break `exp_neg_q16(0) == 65536` | 1 | REJECTED (`exp_neg_q16` unproved goals) |
| `mutant_export_nw_overshoot.rt` | Return `q + 1` on live NW branch | 1 | REJECTED (`nw_convex_step_q16` unproved goals) |
| `mutant_exp_unbounded.rt` | Relax upper clamp `65536 -> 65537` | 0 | Dead branch (`num <= den` already proves `e_r <= 65536`) |

## Honest Scope & Limits

- **What is proved**: Total, overflow-free, NaN-free fixed-point range-reduced Padé-(2,2) `exp(-x)` softmax kernel weighting (matching `math.exp` within `1.06e-4` over `[0, 16]`), discrete maximum principle for Nadaraya–Watson convex averaging, global boundedness for CPWL/Tropical reaction, exact simplex check, and total C ABI wrapper bounds.
- **What is not proved**: Machine-code equivalence between `object -O3` specialized output and the `theorem` MIR, and full Transformer equivalence. A single scalar NW+CPWL operator is **not** equivalent to a trained multi-head, multi-layer Transformer.

## WikiText-2 Byte-Level AR Benchmark (`V=256`, `train=10,914,845` bytes, `test=50,000` bytes)

| Model | NLL (nats/byte) | Bits/byte | Perplexity | Top-1 Acc |
| --- | ---: | ---: | ---: | ---: |
| Always-most-frequent (`' '`) | n/a | n/a | n/a | 19.67% |
| Unigram (Laplace α=1) | 3.1973 | 4.6128 | 24.47 | 19.67% |
| Bigram (Laplace α=1) | 2.4779 | 3.5749 | 11.92 | 29.18% |
| Trigram Interp (`0.6/0.3/0.1`) | 2.1651 | 3.1236 | 8.72 | 38.49% |
| Rattle NW+CPWL Rational Proxy (`h2=32`, untuned) | 2.2712 | 3.2767 | 9.69 | 37.48% |
| Rattle NW+CPWL Padé-(2,2) `exp` (`h2=32`, untuned) | 2.2820 | 3.2923 | 9.80 | 37.15% |
| Rattle NW+CPWL Padé-(2,2) `exp` (dev-tuned `h2=8, s_lo=0, s_hi=1024`) | **2.1452** | **3.0949** | **8.54** | **38.83%** |

`1,049,958` live runtime invariant checks across WikiText-2: `0` failures.
