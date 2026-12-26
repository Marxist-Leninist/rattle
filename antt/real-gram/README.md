# Gram determinants of finite vectors

The main result is `realizable-iff` in [src/Lib.antt](src/Lib.antt).
For any real numbers x, y, z and every dimension n ≥ 2, there exist real
vectors f and g whose three dot products are x, y, z in that order if and
only if x ≥ 0, z ≥ 0 and xz − y² ≥ 0. The construction includes zero and
singular matrices. For n = 0 or 1 the determinant is always zero, so the
same sufficiency statement would fail.

## Proofs

A vector is a function from natural numbers to scalars, restricted to its
first n entries. The dot product uses the library's finite sum for indices
from 0 through n − 1. The following statements are universal in n.

* `dot-sym`, `dot-add` and `dot-scale` prove symmetry and linearity over any
  instance of the library's `OrderedField`, including ℚ and ℝ.
* `lagrange` identifies (f·f)(g·g) − (f·g)² with the sum over i < j < n
  of (fᵢgⱼ − fⱼgᵢ)². Induction adds one row of squared minors at a time.
  `gram_nonneg` and `cauchy-schwarz-squared` follow, including n = 0.
* `cauchy-schwarz` proves |f·g| ≤ ‖f‖ ‖g‖ for Dedekind reals.
* `necessary` proves the three inequalities from any such vectors.
  `gram-factor` constructs a symmetric square root of a two-by-two positive
  semidefinite matrix G. Put d = √(xz − y²) and t = √(x + z + 2d).
  The factor is (G + dI)/t when t is positive and zero when t is zero.
  `realize` pads its rows with zeros to every dimension from two upwards.

Deciding whether a real number equals zero would add a strong assumption.
Instead, `bounded-division` constructs q with tq = u and |q| ≤ t whenever
t ≥ 0 and |u| ≤ t². It takes a Cauchy limit of u/(t + ε) at positive
rational ε. The proof uses double negation for stable intermediate facts.
The returned quotient and the vectors in `realize` are actual witnesses.

## Reproduce

From this directory with the sibling `../lib` checkout available, run

```sh
ANTT=/path/to/antt python3 verify.py
```

The script checks canonical formatting, checks both projects with
`--no-cache` using one worker, then requires six altered proofs to fail at
their named declarations. Only negative cases can reuse cached imports.
[example/src/Lib.antt](example/src/Lib.antt) imports the public API for
rational and real vectors and exercises empty, one-dimensional, all-zero
and signed rank-one data. [receipt.json](receipt.json) records the check
counts and digests. The tested Git tree for `antt/lib` was
`82058a7546e6ff7d96b794b39bd4cdc6d8d00dff`.

The projects request no extra axioms and enable the trusted native
`nat` extension. These are formal statements about exact scalars.
They do not establish floating-point behaviour, compiled-code equivalence,
compiler or checker correctness, or factorization for larger matrices.
