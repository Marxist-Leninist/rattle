# Weighted finite moments in AnTT

[Lib.antt](src/Lib.antt) proves inequalities and exact error identities for arbitrary finite lists of samples. The sample type is any `A : Type 0`. Weight and feature functions map each sample to a natural number. A single list keeps all coordinates aligned, including duplicate samples.

[The example](example/src/Lib.antt) imports this library as a separate project. For samples 1, 3 and 5 with weights 1, 3 and 5, the first feature is the sample and the second is seven minus the sample. The optimal through-origin slope is 92/153. At denominator 153, increasing the numerator from 92 to 93 increases the scaled squared error from 1,139,544 to 1,139,697. Both numbers follow by exact evaluation. The proof of optimality applies to all candidate natural numerators.

## Results

Write $D = \sum_i w_i f_i^2$, $N = \sum_i w_i f_i g_i$, $Q = \sum_i w_i g_i^2$. Let $E(a,b) = \sum_i w_i (a f_i - b g_i)^2$. The definition of squared distance takes both directions of natural subtraction, so a negative residual contributes its full square.

| Theorem | Result |
| --- | --- |
| `dot_append`, `dot_add`, `dot_comm`, `dot_scale` | Concatenation, additivity, symmetry and scaling of weighted dot products |
| `distance2_expand`, `young`, `error2_expand` | Exact expansion of squared differences, the bound $2ab \le a^2+b^2$, and $E(a,b) + 2abN = a^2D + b^2Q$ |
| `lagrange`, `cauchy_schwarz` | $DQ = N^2 + L$ where $L$ sums $w_i w_j(f_i g_j - f_j g_i)^2$ over $i<j$, hence $N^2 \le DQ$ |
| `variance`, `weighted_mean_square`, `centered` | With $g=1$, mass $M$ and weighted total $S$, the pairwise spread $P$ satisfies $P+S^2=MD$ and $E(M,S)=MP$ |
| `merge_variance`, `merge_spread` | Combine two batches by their masses, totals, second moments and spreads without division |
| `residual_decomposition` | $D E(a,b)=b^2 L + (aD-bN)^2$ |
| `fit_gap`, `least_squares` | $E(a,D)=E(N,D)+D(a-N)^2$, hence $N$ minimizes this error at scale $D$ |

The identities include empty batches, zero weights and zero scale. Interpret $P/M^2$ as weighted population variance only for $M>0$, and $N/D$ as a fitted slope only for $D>0$. The proofs use exact arithmetic. A fixed-width or floating-point training kernel needs a separate proof of arithmetic and rounding behaviour.

## Import and check

Mount `antt/finite-moments` as `moments`, alongside the fork's `std` and `native` projects, and enable the native `nat` extension. The [consumer manifest](example/antt-project.json) gives working relative paths.

```antt
from moments use cauchy_schwarz, dot, least_squares, merge_spread, variance
```

Use the fork's AnTT checker. From `antt/finite-moments`, with `antt` on PATH or its path set via `ANTT`, run the complete check.

```sh
python3 verify.py
```

The [recorded run](receipt.json) checked 27 library declarations, including 17 public theorem statements, and 12 consumer declarations with the cache disabled. The consumer includes an empty list, a zero-weight case and the exact result $(2^{32})^2=2^{64}$. Both checks admitted every declaration with zero holes. Six altered statements were individually rejected at the expected proof. Only the negative controls may reuse cached dependencies. The checker, native natural arithmetic and imported library form the trust base. The project declares no additional axioms.

The run used the `antt/lib` Git tree `82058a7546e6ff7d96b794b39bd4cdc6d8d00dff`. The checker binary and source hashes are in the receipt.
