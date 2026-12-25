# Native sparse-pivot qualification
Actual Rattle native candidate with signed-slack row-transform elimination and
nonzero pivot-row index list. Narrow empirical qualification; full simplex,
native compiler and dynamic rational operations are not formally proved.
Prior scoped six scalar limb proofs apply to identical source; native build
uses --unproved. Conservative original reported cell charge and 100M
charged limb-step, 512-bit and 1500-pivot limits are unchanged.

Independent Python algebraic oracle: 1,600 randomized matrices, 19,200 exact
pivot and multiplier equivalences; skip-column/incorrect entering column/
double-sign mutations distinguished 14,041/14,041/17,650 times respectively.
Non-distinguishing trials not misleadingly counted as rejections.

Frozen eight pilot: six certified, two honest unknown. Reused 32-case
diagnostic: 28 certified (24 optimal, four infeasible), four unknown unchanged;
100% agreement on same 28 complete exact objectives/status. Earlier canonical
single-core serial run vs sparse diagnostic: 22.303 -> 15.027 s all cases
(includes abstentions); same28 completed 10.730 -> 7.657 s (1.40x), median
ratio1.276x,21/28 faster. 554580046 -> 503439936 charged limb steps. Separate
serial sweeps, no repeated samples; not universal hardware performance.
Four previously capped 50-variable feasible examples progress 65->71,
57->62,61->66,55->58 pivots, all still unknown. Focus and remaining receipts
are disjoint and together exactly32. Four status mutations per case.

New independent 12-case suite (40/50/60-variable known exact certificates,
frozen before native execution): both baseline and sparse certify 3 infeasible;
all nine feasible LPs remain unknown under unchanged op cap, not optimal.
Nine unfinished workloads advance 4–7 additional pivots; sum elapsed
19.209->16.792 s is an abstention-inclusive diagnostic, not solve speedup.
No new full LP capacity claim.

Separate Python fraction-free sparse-map basis factorization prototype:
168 nonsingular exact matches and 24 singular rejected versus independent
dense Fraction elimination, 72318 integer updates. Actual separate 12-case
20–60-dimensional solve test, three right-hand sides, exact output and
residual; same-core fraction-free 0.701 s versus dense Fraction 6.095 s
total (8.70x, median paired8.90x). Python vs Python, no native Rattle
implementation or complete revised simplex yet. No implication of 8.70x
full solver speed or unknown hardware equivalence. This motivates next
revised simplex factorization design, not a promotion to general LP result.
