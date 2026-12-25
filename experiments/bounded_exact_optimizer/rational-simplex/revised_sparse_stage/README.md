Source-only exact revised simplex prototype. Original signed sparse columns,
initial identity basis, product-form eta updates, exact transpose to obtain dual
multipliers, fixed 32-eta refactor using fraction-free Bareiss inversion with
residual check before adoption. No full tableau, no duplicate transform.
Rank-full slack columns guarantee a real clean-out pivot when artificial
basis value is zero. Arithmetic uses Fraction; per-rational/integer arithmetic
counts not directly comparable to previous native charged limb steps. Explicit
normalized bit, temporary integer bit, fill and pivot/operation budgets.
This is a staged producer for independent LP/MILP tree checker. It is not
qualified until actual oracle/test runs, not native Rattle, no speed claim.
