# Same-source rational closed-form certificates

The exact annotated Rattle source passed theorem checking, MIR typing and
the native verdict (exit 42), with all three independently changed machine
programs refused on their named theorem obligations. See the measured
`progress.json` and `RECEIPT.json`. The original runnable source is unchanged.

- For nonnegative integer coefficients up to 1,000, require a*d>b*c,
  b*f<=e*d and e*c<=a*f. The Cramer function actually returns the common
  positive denominator and both rational numerators with proved bounds and
  both exact substituted linear equations. All intermediate row products
  and sums are bounded. `cramer_valid` is a sufficient admission gate, not
  a complete signed or singular-system classifier.
- For q<1,000,000 and k<=1,000,000, the affine fixed-point routine returns
  k/(1,000,000-q), with positive bounded denominator and exact cleared
  substitution equality for x'=(q/1,000,000)x+k/1,000,000.
- For bounded positive quadratic coefficient and denominator, the gap
  routine returns the absolute cross-numerator |a*u-b*v| (not its square);
  the minimizer check proves the zero-gap certificate for b/a. The exact
  rational squared-loss identity is independently tested by the oracle.

The generated proof obligations use explicit bounded subtraction and
row-product/sum helpers plus AnTT natural-number algebra lemmas grounded
in native multiplication, order and cancellation laws. This does not
prove arbitrary nonlinear solving, signed/singular systems, unbounded
machine integers, the full Rattle compiler or host OS. The verdict checks
the finite native fixtures; it is not a timing or exhaustive native test.

Run `python3 exact_oracle.py` and `python3 supported_oracle.py` for independent
Fraction-based exact references. In addition to 3,136 quadratic,
12,800 signed nonsingular and 2,100 affine equalities, the supported-domain
oracle covers 9,170 nonnegative Cramer systems, rejecting 9,170 perturbed
row checks, and 48 affine boundary pairs with 48 false controls. The
broader signed oracle is not evidence of native signed coverage. No Python
implementation substitutes for proved Rattle source.

With compatible compiler and checked logic, set RATTLE, LOGIC_ROOT,
CALL_TABLE, LOGIC_HASHES and CHECKED_LOGIC, then run
`python3 prove-one.py rational` in an isolated resource-limited environment.
This checks the theorem, MIR, native verdict and three negative controls.
