# Finite matrices over an ordered field

For every rectangular matrix X with m rows and n columns,
`gram-psd` in [src/Lib.antt](src/Lib.antt) proves that XᵀX is symmetric
and positive semidefinite. It covers any instance of the AnTT library's
`OrderedField`, including exact rationals and Dedekind reals. Both m and
n can be zero. The proof imposes no rank or invertibility condition.

## Representations and theorems

A matrix is a function of two natural indices. Rows and columns in use
are the prefixes i < m and j < n. Matrix multiplication takes the common
dimension explicitly. For example, `matmul A B k i j` sums Aᵢᵣ Bᵣⱼ over
r < k. Its result is again a function, so either remaining dimension
can be selected later. `PSD G n` constrains symmetry within the leading
n-by-n block and requires uᵀGu ≥ 0 for every vector u of length n.

* `sum-swap` interchanges two finite sums by induction. `adjoint` uses
  that equality to prove ⟨Xu,v⟩ = ⟨u,Xᵀv⟩. The library also proves
  matrix-vector linearity, matrix multiplication associativity and the
  transpose law for a product.
* `gram-form` proves uᵀXᵀXv = ⟨Xu,Xv⟩. This gives both nonnegativity on
  the diagonal and the squared Cauchy–Schwarz bound in `gram-cauchy`.
* `congruence-psd` proves XᵀGX is positive semidefinite whenever G is
  positive semidefinite on its m-by-m block.
* `weighted-psd` proves the same property for XᵀWX with diagonal W and
  nonnegative row weights. Zero weights are permitted.

## Weighted least squares

Let L(b) be the sum of wᵢ(Xb − y)ᵢ². If XᵀW(Xb − y) = 0, `loss-gap`
proves L(b + d) = L(b) + dᵀXᵀWXd. This identity allows signed weights.
When all observed weights are nonnegative, `least-squares` proves
L(b) ≤ L(a) for every competing coefficient vector a. A solution of the
normal equations is a premise. Existence and uniqueness of such a
solution are outside this result.

## Checking

Place this directory beside [real-gram](../real-gram/) and the standard
library `../lib`. From here, run

```sh
ANTT=/path/to/antt python3 verify.py
```

The two positive checks use one worker and `--no-cache`. The importing
[examples](example/src/Lib.antt) instantiate rational and real fields,
include zero-sized dimensions and prove optimality for an exact fit.
Six mutations must fail at the expected declarations. Only the negative
controls may reuse cached imports. [receipt.json](receipt.json) records
counts, hashes and the errors for the mutations.

The checked dependency tree for `antt/lib` was
`82058a7546e6ff7d96b794b39bd4cdc6d8d00dff`. The SHA-256 digest of
`../real-gram/src/Lib.antt` was
`1d5fd3fc890461721578ab5dc1243bf075743600b9a988904ca423da8c96ede7`.
The projects enable the trusted native `nat` extension and add no
axioms. These exact algebraic results do not address floating-point
roundoff, compiled kernels or correctness of the checker.
