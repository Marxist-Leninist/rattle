# Native Rattle exact certificate reconstruction from numerical hints
Actual native build under pinned compiler --unproved. Numerical HiGHS
candidate row IDs only, no numerical result trusted as certificate.
Native sparse rank, fraction-free primal and dual basis solves, exact
residuals and whole primal/dual stationarity/nonnegative/strong-duality
checks; independently repeated exact Fraction certificate checks.
Actual planted-vertex96 oracle (correct row hints, not realistic numerical
hint benchmark) all exact,192 wrong or missing candidate controls
all abstain. Separate fresh15 models40/60/90 variables (no overlap with
Python15 warm-start experiment): 7/12 feasible exact optima certified,
3 each40 and60, one90 optimum89833/300; 80,064,821 charged limb steps.
Two other near-active candidates rejected as not exact, three90-variable
cases operation cap at100M (one near-active), three numerical infeasible
statuses abstain (no Farkas certificate). No false optimality claim.
All15 missing-hint controls and60 forged status/bounds/frontier controls
passed. Native 512-bit normalized/2*bits+64 temporary integer caps,
100M charged limb ops per instance, bounded storage, no fallback.
Seven certified inclusive sum2.676296s, numerical hint0.110660s,
native wire/reconstruction/internal exact check2.522809s,
orchestration0.020339s, independent final checker0.022489s.
All15 inclusive8.136855s, numerical hint0.180794s, native7.897103s,
orchestration0.033657s, final independent0.025301s. Single-core
single serial trial, not direct benchmark against pure HiGHS or other
hardware; numerical hint is indispensable for these completed cases.
Native Rattle reconstruction is not a pure Rattle optimizer. Scope is
exact empirical certification of supplied row ordering, not universal
capacity or formal proof of whole program. Prior scalar limb theorem
helpers byte-identical; new fraction-free and native checks not
machine-checked end-to-end.
