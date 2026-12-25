# General bounded sparse rational LP/MILP — actual native Rattle prototype

Independent exact engine for general linear objectives and sparse linear
constraints, continuous and integer variables, max/min and exact rational
normalization. Not restricted to special knapsack/cut structures. Deliberately
small-domain prototype, not industrial or unrestricted. No proprietary code.

Strict LP/free-format MPS front end: explicit signed/decimal terms, <=, >=,
equality, finite bounds, binary/general and MPS integer markers, single
RHS/bound vector; sparse row encoding and exact objective scale/direction.
Unsupported syntax, duplicate terms, unbounded models fail closed. Native
Rattle admits n<=5, <=12 normalized inequalities, integer row/cost coefficients
|a|<=16, |rhs|<=32, finite integer variable bounds [-16,16]. Continuous
variables take rational values. Sparse rows become tiny dense exact bases.

LP relaxation enumerates active bases, signed exact integer determinant/Cramer
primal and dual candidates, validates primal and emits nonnegative rational dual
upper bound or Farkas witness. General B&B splits fractional integer variables.
Independent Python Fraction checker does no LP search: verifies each dual/Farkas
witness, exhaustive disjoint partition coverage, incumbent, objective, expanded
node count, global frontier upper, absolute/relative gap and status.

Native distinguishes optimal_certified, infeasible_certified, feasible_unproven,
unknown. Node/basis cutoff preserves valid frontier bounds; global optimum only
when verified coverage dominates/infeasibilizes every remaining box. No
incumbent means no lower bound or relative gap; relative gap denominator
max(1,|lower|). External hard timeout without certificate is unknown. Node cap
20,000; basis cap2,000,000; benchmark budgets0,1,300.

## Actual frozen native qualification
- 60 independent exact LP/MPS roundtrips +14 malformed parser rejections;
  checker hand-built4 statuses +5 wrong proofs before native.
- 28 pilot models including production mix, facility, transport, knapsack,
  decimal blending, set cover, flow equality, signed bounds, infeasible,
  zero, fractional mixed LP, explicit MPS; 32 distinct heldout random mixed.
- All60 certified at budget300. Across180 cut-off/full cases:103 optimal,
  12 infeasible,39 feasible-unproven,26 unknown. 720 forged status/count/
  upper/truncated proofs rejected, plus6 malformed native frames in pilot.
  Named proof examples in hex, all heldout budget proofs recorded. Median125B
  proof, max356B, max9 nodes. No hidden answer or external solving by native.
- Original heldout floating reference assertion on random_mixed_45 occurred
  because HiGHS default presolve reported24.333334033333333 with integer
  x1=1.9999997. Native exact certificate and independent exact Python rational
  partition of64 LPs both give **73/3**, same primal(-1,2,2,-2/3,-1). HiGHS
  presolve disabled24.333333333333336. Thus reference tolerance discrepancy,
  not native defect. Original failure preserved, both approximate witnesses
  recorded. Unchanged binary subsequently passed all32 heldout exact rational/
  exhaustive reference checks; no weakened exact gate.

## Paired all-case actual timing
Three alternating warm trials on all60 same one-core problems, preconstructed
HiGHS input, Rattle solve+proof and independent exact verification inclusive,
HiGHS solve-only. No cross-machine/Orion speed claim.
- HiGHS default: native inclusive faster54/60, slower6/60; median case ratio
  8.86x; sum of case medians native0.296s vs HiGHS0.469s (1.58x aggregate).
  Min ratio0.114x (native slower8.79x), max75.5x.
- Presolve-off: faster56/60, slower4/60, median12.64x, sum0.296s vs0.680s
  (2.30x aggregate). Separate five-repeat off-only run faster55/60, aggregate
  1.76x; variation retained rather than cherry-picking.
Only these small bounded models/machine; industrial solver has different
capabilities. No guarantee of larger model speedup.

## Actual scoped theorem/code
Pinned compiler f33002fbf311d44a0c1d4df229dbcbed5bdb06e401a992fb12f615fdc35747e0.
Native executable SHA62cb7b0a4303ed643c57345d44aba1a9fc75cfcd35a3fe14d57f1a65422eed6a.
Native arithmetic_bounds.rt (used in signed ratio comparison and negative
fractional branching) is byte-identical to scoped-proof-v1/proof.rt.
All3 scoped theorem/MIR functions passed (cross magnitude, dot term, exact
negative-floor magnitude), three deliberate false mutants rejected. Theorem
afb0a43fba4772cdee876052df0547d87f058593161c2afa304b65bbbe616e92,
MIR 5a06de44ffe297d892998d11d2d1f2b75832df7a6729496d55979064f0d3d663.
Admitted 5x5 Leibniz determinant absolute bound5!*16^5=125829120, Cramer
numerator<=251658240, objective numerator<=20,132,659,200, cross products
<=2.54e18 (< signed64 max). Farkas support<=6, normalization row ones.
Mathematical domain bounds, checked helper contracts and independent checker
are separate evidence. Dev native executable explicitly --unproved. No whole
engine, determinant recursion, parser, ABI, compiler or executable theorem.

## Reproduce
Base branch pinned compiler/stdlib paths RATTLE and RATTLE_LIBRARY, then
bash native/build.sh; python PARSER_TEST.py; python checker_smoke.py;
python run_native.py pilot; python exact_reference.py (heldout exact).
Original run_native.py heldout reproduces default reference discrepancy.
python matched_general.py; python matched_general_v2.py.
Scoped proof requires checked core/logic PROOF_BASE matching pinned receipts;
bash scoped-proof-v1/check.sh. Python benchmark numpy/SciPy; exact checker
stdlib only. No credentials, private data or executable binaries included.
