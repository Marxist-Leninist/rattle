# Exact finite moments and Gram certificates (bounded experimental library)
Reusable code/proof API for nonnegative shifted integer observations 0..512, up to 64 observations; signed input -256..256 is translated by +256, which leaves centered scatter/covariance invariant. Incremental count, sum, square sum, product sum and merge; population/sample rational variance denominators; magnitude/sign split for exact covariance; diagonal-nonnegative and 2x2 Gram PSD checks. No floating arithmetic, arbitrary-size guarantee, data-realizability guarantee, distributional assumption, numerical approximation or full linear algebra theorem. These functions require callers to maintain aggregate provenance and stated bounds. A certificate checks mathematically necessary conditions, not that a supplied moment tuple came from real observations.

For x_i,y_i and n, define s_x=Σx_i, q_x=Σx_i² and p=Σx_i y_i. D_x=n q_x−s_x²; C=n p−s_x s_y. Then D_x=Σ_{i<j}(x_i−x_j)² and C=Σ_{i<j}(x_i−x_j)(y_i−y_j). C²≤D_xD_y by ordinary Cauchy-Schwarz. With n>0 population variance = D_x/n² and covariance = C/n²; sample variance for n>1 is D_x/[n(n−1)]. For disjoint nonempty groups A,B, n_A n_B D_(A∪B)=n(n_B D_A+n_A D_B)+(n_B s_A−n_A s_B)². The latter identity is checked with independent arbitrary-precision exact oracle, not yet a general formal induction. Arithmetic bounds: s≤32768, q≤16777216, n≤64, n q and s²≤2^30, Gram products ≤2^60. Runtime Rattle primitives are preconditioned; caller must reject arbitrary out-of-range inputs before invoking. 


## Qualification status
The Python oracle ran independently on 17,828 exact signed-vector pairs, including exhaustive tiny cases and fixed-seed bounded boundary cases. The emitted JSON reports 53,484 pairwise identities, 53,429 merge checks, 17,774 pooled identities, 35,654 population comparisons, 17,774 sample comparisons, 17,828 Gram checks. 17,828 impossible-Gram and 17,828 off-by-one controls rejected; an aggregate nonrealizability control shows why the checks are not sufficient to authenticate moments. These checks are not execution of the Rattle implementation. No Rattle theorem, typing/MIR, native verdict, or native mutant rejection has yet been recorded for this version. The Rattle code is staged with intended contracts; compilation may require source refinement. 

## Native qualification next step
Use the exact compatible Rattle checked core bundle (compiler, all checked logic sources and hashes, core interface/contracts, theorem and native verification objects). No --unproved fallback. Run theorem, typing, then verdict under x86_64-linux, with this crate's unique name and Lib.antt. Accept only exact native exit42 and named theorem failures of the three deterministic mutations below. After compiling a callable native library, compare actual Rattle outputs with the independent Python integer/Fraction oracle; no Python oracle result alone is native evidence.

Named deliberately false variants for separate native theorem attempts:
- `append_square_sum`: replace body `q + x * x` by `q + x`: x=2 is a counterexample.
- `scatter_numerator`: replace body `n * q - s * s` by `n * q`: n=3,s=6,q=14 is a counterexample.
- `gram_psd_gate`: replace `<=` by `<` in comparison: dx=6,dy=24,c=12 is equality and must be admissible.

No external dataset, model, FFI, kernel or crypto dependency. General unbounded proof of provenance and finite-sum induction remains an open extension. The reuse target is exact stats, Gram checks and numerical-analysis certificates beyond the existing polynomial and recurrence work.

