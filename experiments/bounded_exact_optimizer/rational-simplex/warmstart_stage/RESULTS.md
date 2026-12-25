# Fresh exact certificate reconstruction from numerical hints (Python)
Fresh15 frozen models: 12 feasible known-optimum and3 contradictory,
dimensions30,50,80. Actual numerical HiGHS approximate candidate row
ordering followed by exact sparse rank selection, two fraction-free
basis solves and independent exact primal/dual certificate validation.
No approximate objective, primal or dual accepted as proof.
9/12 feasible exact optima certified (3 at each dimension), three
near-active distractor feasible cases rejected by exact checker.
Three numerical infeasible hints abstain (no exact Farkas witness
constructed in this branch). All15 wrong hints abstain; 60 forged
status/bounds/frontier controls rejected. Zero simplex pivots.
Nine certified total1.236619s, hint0.130741s, reconstruction plus
internal checks1.075704s, final independent verify0.030174s.
All15 inclusive1.621658s, hint0.167233s, reconstruction/internal
1.422883s, independent verify0.031542s. Single-core single serial
run, no repeated confidence intervals. Python exact reconstruction
uses HiGHS as numerical hint; not pure Rattle, not a fair speed
comparison with HiGHS, no claim universal capacity or solution on
rejected cases. Native exact reconstruction is not yet qualified.
