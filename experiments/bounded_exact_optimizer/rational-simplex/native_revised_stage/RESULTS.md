# Exact revised simplex: separate Python and native Rattle qualification
Python Fraction sparse original matrix columns, product-form eta updates,
optional periodic fraction-free Bareiss inverse refresh (fixed 32, explicit
residual validation), two-phase primal/dual/Farkas, existing independent
exact LP/MILP checker. 96 independently generated known feasible/infeasible
LPs, both eta-only and forced refresh3: 192 exact certificates and192
finite-budget cutoff controls passed.

Six 50-variable known feasible LPs formerly native dense/sparse resource
unknown: both Python eta and refactor32 certified all six exact optima:
260, -245/18, 7811/12, -203/6, 4229/36, 799/9. Single-core inclusive totals
50.971 and43.021 seconds respectively, 5.075M/9.775M counted operations summed
with 2M per-case cap, 512 normalized bits. These operations are not comparable
to native charged limb operations; no speed claim against unresolved models.

Native separate eta-only Rattle build (not periodic refactor), same rational
limbs as canonical optimizer, explicit 100M charged limb step/512 bit/
1500 pivot/250k storage accounting per case. Native oracle 96 exact known LP
outcomes and96 finite cutoff controls. Six reused 50-variable engineering
diagnostics: one new certified optimum 7811/12, 106 pivots, 95,670,505
charged limb steps, 2.672s inclusive. The other five remain unknown at
operation cap, not optimal. Their progress improves from prior sparse pivot
61/59/62/66/58 to91/82/87/90/90 pivots. 24 forged status/count/bound controls
rejected. Native same input/wire/checker and explicit cap, but storage
counts now conservative sparse original/eta/history/scratch accounting,
not prior dense cells. No claim of speedup for unresolved cases.
Native build --unproved; prior six scoped limb scalar theorem/MIR helpers
remain byte-identical; dynamic rational operations, revised engine,
compiler/runtime/checker not formally proved end-to-end.
