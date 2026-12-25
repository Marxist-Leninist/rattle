Source-only certificate warm-start research. HiGHS numerical LP produces
an approximate primal and dual active-set hint, not proof. Choose a candidate
basis prioritizing approximate positive dual support then active rows using
frozen thresholds. Exact sparse rank selection; exact fraction-free basis
solve for primal and transpose dual. Check all original inequalities,
nonnegative dual and exact primal/dual objective equality with independent
checker. Any floating failure, wrong active set, singularity, negative dual,
inexact result, or resource cap abstains. Never convert approximate returned
float values into final certificate. Numerical infeasible status cannot
certify infeasibility. Separate no-hint exact native solver remains fallback;
do not claim pure Rattle or speed vs HiGHS when using it as hint engine.

Current telemetry: native fast 50-variable exact one/6, 5 hit100M limb cap
at87–98 pivots; Python eta exact6/6 needs100–123 pivots and 697k–1.110M
charged rational ops per model. Existing native completion max108bit,
unknown110–144bit, far below512 normalized cap, evidence points to limb
operation cost and repeated pivot arithmetic rather than bit capacity.
No per-function native profile was recorded; do not fabricate breakdown.
A good floating hint could replace ~100 pivots by two exact basis solves.
This Python implementation is stage-only; eventual native certificate
reconstructor would consume a candidate row-id ordering, not floating
values. Actual numerical hint time, exact reconstruct time, independent
verify and all fallback attempts counted. Same native cap not directly
comparable to Python arithmetic units. No compiler/run yet.
