# From finite observations to Gram matrices

A valid Gram determinant alone cannot authenticate a set of observed data. This package separates three questions.

| Question | Result | Evidence |
| --- | --- | --- |
| Do the six totals computed from an actual list satisfy the covariance bound? | Yes, for every finite list of natural coordinate pairs, including the empty list. | [AnTT proofs](src/Lib.antt) |
| Can a rational symmetric 2×2 matrix with nonnegative diagonal be a Gram matrix of rational columns? | Exactly when the determinant is nonnegative. The number of rows is free. | `realize_signed` and `signed_determinant` |
| Can given sums and products arise from exactly n real observations? | For n > 0, the centred scatter must be positive semidefinite with rank at most n − 1. The code constructs a symbolic witness or supplies a reason for failure. | [Exact Python implementation](exact.py) and [test results](exact.json) |

See also [real vectors and constructive factorisation](../real-gram/README.md) and [arbitrary rectangular matrices](../gram-matrix/README.md).

## What AnTT checks

The six fields are count, two sums, and the three distinct entries of the sum of outer products. `provenance` equates a recursive accumulator with those six finite sums. `collected_gram` proves both nonnegative diagonal inequalities and the squared covariance bound for the accumulator. The key intermediate theorem `signed_cauchy` represents signed values as differences. It works for arbitrary natural weights, including zero. `covariance_gram` applies it to the centred columns scaled by the total mass.

`stats_bounds` is parametric in the coordinate ceiling. `prefix_bounds` and `final_bounds` specialise to shifted observations between 0 and 512 for the first 63 and all 64 entries. They establish the input limits used by the scalar library. The AnTT fold and the executable were checked separately. The bridge below tests their arithmetic correspondence.

For a rational matrix with entries a/q, b/q, c/q and a positive leading diagonal, take s = aq and d = ac − b². Use s copies of (a,b) and sd copies of (0,1), then divide every coordinate by s. The implementation handles a = 0 separately and flips the second column for negative cross terms. This proves existence. The number of rows may be large.

The extra `sumsq_bound` excludes the example n = 2, sum = 1, sum of squares = 2 for nonnegative integer observations. Real observations can meet those moments. The package leaves the general bounded-integer feasibility problem open.

## Exact certificate algorithms

`factor` uses symmetric elimination with exact fractions. A zero diagonal and a nonzero incident entry give an explicit negative direction. Success gives independent rational rows with positive weights. `check` verifies their pivots and reconstructs the input, or checks the negative quadratic form. `rational_rows` expands a positive weight p/q into a sum of rational squares using the base-four digits of pq.

For first sums s, second sums T and n > 0, define A = nT − ssᵀ. The centred sample columns must be perpendicular to the all-ones vector. For sufficiency, factor A into weighted rows (wᵢ,vᵢ). For each one-based i, use a contrast hᵢ with i ones followed by −i and zeros. These contrasts have zero sum and squared norm i(i+1), and they are pairwise orthogonal. Sample j is

```text
s/n + sum_i h_i[j] sqrt(w_i / (n i (i+1))) v_i
```

`check_samples` verifies the radicands through exact products and the contrast identities without approximating square roots. At n = 0 all supplied totals must vanish. The certificate algorithm runs in Python and has separate tests. It has no AnTT verification claim.

## Replay

From this folder, set ANTT and ANTT_CORE to matching executables. Build them in the parent AnTT workspace with `cargo build --locked --release -p antt -p antt-core` on Linux. For the final command use the [pinned FFI experiment](https://github.com/Marxist-Leninist/rattle/tree/5bb2850aa9309caf3b4e041881b53f92c998d3c6/rattle/experiments/finite-moments-gram/native-ffi) in a separate checkout and its matching shared library.

```sh
python3 -B verify.py
python3 -B dual.py
python3 -B test_exact.py
python3 -B bridge.py /path/to/native-ffi /path/to/moments.so
```

- [Local verification](receipt.json) rechecks 42 declarations without the cache and requires all 11 mutations to fail at the intended declarations.
- [Dual kernel verification](dual.json) reconstructs a fresh set of core objects for the three libraries. Both AnTT kernels accepted 10,475 items across 119 modules including dependencies. The native natural-number extension answered 3,005 items. Both kernels share assumptions about extensions and the route from source to terms. Agreement provides a second check and leaves checker correctness open.
- [Executable checks](test_exact.py) compare every symmetric matrix of dimensions zero through three with entries from −2 to 2 against direct principal-minor enumeration. They also test dimensions up to eight, rational examples, rank failures and altered certificates.
- [Native bridge](bridge.json) unshifts the six native totals, compares them with signed sums from the original rows, constructs fixed-count real witnesses, and tests a changed cross term. These checks exercise the specific linked image.
