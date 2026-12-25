Source-only eta-only fast rational candidate; negative refactor not selected.
Shift-subtract multiword division starts r=a, q=0; each iteration chooses
maximal k with d=b*2^k<=r, sets previously unset q bit, subtracts d.
Invariant a=b*q+r, remainder nonnegative and strictly decreases; maximal k
strictly decreases after subtraction. Final r<b gives unique Euclidean
quotient/remainder. Existing u64 and one-word divisor paths unchanged.
Actual arithmetic via existing charged limb shifts/subtractions, one charge
per quotient-bit iteration. Duplicate bit or zero divisor fails closed.

Additional exact canonical rational fast paths: ±1, reciprocal product,
same numerator/denominator comparison, same-denominator signed addition
with single canonical reduction; raw multiply-by-one one charged step.
No arithmetic budget inflation or hidden fallback. Normalized 512-bit and
100M charged native limb steps unchanged, temporary 2*bits+64 cap unchanged.
Whole solver still --unproved, scoped scalar limb proof unchanged.

Qualification plan: existing 972 exact arithmetic cases and cap/domain
controls; independent targeted720 raw quotient/remainder cases from 32 to
1024 bit divisor including sparse/dense quotient and nonzero remainder,
~1600 targeted rational equality/unit/reciprocal operations; 2160 forged
quotient/remainder controls (checker controls, not compiled mutants).
Then integrated native96 LP oracle + cutoff controls; same six reused50
focus diagnostic. For a genuine improvement independently qualify fresh
12 frozen cases separately after no tuning. No source-stage speed or
cap progress claim; exact proof of loop not yet machine-checked.
