# Exact rational symmetric-matrix PSD certificates (source/oracle)

This is a general-size exact rational LDLᵀ reference and independent certificate verifier; test coverage is dimensions 1–5. It complements the finite-moments/Gram library. It does **not** claim an arbitrary-real theorem has been machine checked, a native Rattle general linear algebra library, FFI correctness or optimized native performance.

## Mathematical justification (ordinary mathematical argument)

For a symmetric rational square matrix A, the solver success certificate is a rational unit lower triangular L and nonnegative rational diagonal D, with exact A=L D Lᵀ. The checker recomputes the equality, diagonality and rank count. For any real vector x, xᵀAx = Σ Dᵢ (Lᵀx)ᵢ² ≥ 0, and since L is invertible the rank is the number of positive D entries. Multiplying L by sqrt(D) gives a real Gram factor, including only its positive columns. A real square-root factor does not imply a rational factor of the same rank: e.g. the one-dimensional Gram [2] has no rational one-dimensional factor. Thus PSD is a realizability certificate over the reals (for ambient dimension at least the rank), not proof of provenance from observed samples or rational realizability.

The negative certificate is a rational vector v with vᵀAv<0, independently checked. At each elimination the congruence transform preserves quadratic forms. With a positive pivot a, the remaining Schur complement is C−bbᵀ/a. For a zero pivot with a nonzero residual off-diagonal b, take a combination of the pivot basis vector and the other basis vector with coefficient t=−b/(|c|+1), where c is that diagonal residual. Then 2bt+ct²<0. A negative pivot itself supplies a witness. A zero pivot with all residual row/column entries zero can be skipped. These cases prove termination after n pivots and certificate coverage for finite rational symmetric input. This is a written proof, not a checked AnTT theorem.

## Independent oracle

`node oracle.mjs` runs exact BigInt rational construction and verifies every generated certificate; independent principal-minor testing by recursive determinant expansion checks PSD classification (all principal minors nonnegative). 900 seed cases, four extra boundary examples, 512 PSD (334 rank-deficient), 388 negative, 1,417 malformed/altered controls, all classified correctly. The solver uses O(n³) rational arithmetic operations, independent principal-minor oracle exponential (only test dimensions ≤5); no bit-complexity or measured speed claim.

`schur.rt` is a bounded candidate Rattle primitive verifying the exact local signed cross-numerator relation a*c−b*d=y for integer split magnitudes, positive pivot, and explicit domains. The oracle separately checked 2,400 exact signed cross-sums and their +1 corruptions, and counted cases exposing omission of a mixed term. Native theorem/typing/verdict for this new primitive and both named mutants **not yet run**. Native arbitrary rational factorization, finite-sum provenance proof, AnTT real-valued PSD/factorization theorem, and compiler/kernel/FFI boundaries remain open.

`receipt.json` is the actual independent source-oracle result. Source-only experiment; not part of main or the default build.
