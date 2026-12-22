# Normalized kernel regression and Transformer attention

A mathematical comparison, not a replacement claim.

For fixed projected queries q, keys k_i and values v_i, one scaled dot-product attention head is exactly the normalized kernel estimator
```
K(q,k) = exp(q·k/sqrt(d))
A(q) = sum_i K(q,k_i) v_i / sum_i K(q,k_i)
```
A non-neural implementation can store centers/values and evaluate this expression directly. If all keys have equal Euclidean norm, expanding the squared distance shows that Gaussian weights with variance sqrt(d) differ from exp(q·k/sqrt(d)) only by a positive factor common to every key; normalization cancels it. Unequal key norms need the corresponding key-dependent correction. Learned Q/K/V, positional encoding, multiple heads, residuals, feed-forward layers and stacked contextual computations are not reduced to a single fixed kernel estimator.

## Separate constructive approximation result (ordinary mathematics, not machine-proved here)

Let compact K be a nonempty subset of R^d, and f:K→R continuous. Given epsilon, uniform continuity provides delta>0 such that |f(x)-f(y)|<epsilon/2 for |x-y|<2delta. Choose a finite delta-net x_1,...,x_N in K, set v_i=f(x_i), and use positive Gaussian weights exp(-||x-x_i||²/(2 sigma²)). Every x∈K has a center at distance at most delta, so the total normalized mass of centers at distance at least 2delta is bounded above by N exp(-3delta²/(2 sigma²)). With M=sup_K|f|, the uniform error is bounded by epsilon/2 + 2M N exp(-3delta²/(2 sigma²)). For sufficiently small sigma the second term is below epsilon/2 (f≡0 is trivial). Thus adjustable finite normalized Gaussian kernel estimators are uniformly dense in C(K). Apply coordinatewise to vector values. This is an existence result, not a parameter, inference, extrapolation, training, or sequence-length efficiency equivalence to Transformers. Other non-neural families, e.g. polynomials on compact Euclidean subsets, also approximate continuous functions; no metric-free unique closest function exists.

Transformer universality has specific domains and hypotheses, not a claim that a fixed finite trained Transformer approximates every conceivable function. See [Yun et al., ICLR 2020](https://arxiv.org/abs/1912.10077) and [Katharopoulos et al., ICML 2020](https://proceedings.mlr.press/v119/katharopoulos20a.html).

## Rattle checked finite arithmetic

The exact discrete rational estimator is represented by a numerator and a denominator (no floating-point division). In the tested two-key experiment each weight and value is an unsigned integer ≤255; the first weight is positive for the denominator contract. The Rattle compiler theorem and typing phases checked that both multiplication-and-sum operations are free of overflow, the numerator equals w0*v0+w1*v1 and is ≤130050, and the denominator equals w0+w1, is positive, and is ≤510. The proof is relative to the selected checked core; it does not check exp, Gaussian kernels, real-number approximation, general-dimensional softmax, a full network, or native execution. 

Proof SHA256: f69801d20d5ed9f79bded5651de04b659e7c55838231154eaf0688833ffba9a2
Typing SHA256: 53d43746d72f42c6f87a8ddc3f42f6f07b422573d1994a7dd524e28d0b956d06

The filenames and crate name ffi_core are retained from the tested compiler invocation; the arithmetic is independent of any FFI.

For a compatible existing compiler, checked core, source tree and proof helper, set RATTLE_BIN, RATTLE_PROOF_SOURCE, RATTLE_CORE_CACHE and optionally RATTLE_PROOF_HELPER, then run python3 prove.py. The proof/checker and source were actually run on an isolated existing compiler installation; the portable helper is adapted from the established fork helper and not independently run itself.

## Independent numeric checks

Run `node test.mjs`. The independent test evaluated 20,750 bounded rational weighted-mean cases (including convex bounds and 20,000 scaling invariance checks) and 1,000 floating-point weighted-sum-versus-softmax-sum cases; maximum absolute numerical discrepancy 1.6653345369377348e-16. These are arithmetic reference tests, not tests of a Rattle-built binary or a training/inference performance benchmark.

### Extended machine-checked constant reproduction

The subsequently checked source includes `constant_numerator`, whose ensures clause proves w0*v + w1*v = (w0 + w1)*v with the same overflow bound. Together with the positive denominator proof, this implies that the exact rational estimator reproduces a constant value for two equal-valued keys. This is finite bounded arithmetic; real uniform universality remains a separate mathematical argument. Combined theorem SHA256 f8429f68923b1f9723b5cf89b7967102a8ce68b9c5ce20556269f1d28c8e2327; typing SHA256 c9ab20e85918132b0d0fc40acb2f65f02dc62c55611aa3ce5443a67d891a3107. The earlier hashes above refer to the initial two-function revision.
