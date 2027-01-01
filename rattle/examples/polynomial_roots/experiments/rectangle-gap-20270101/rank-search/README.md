# Proved dynamic ordered-rank search

This companion experiment to the exact rectangle-gap contracts finds the
adjacent bracket around a key in a vector of unsigned order ranks. The
native Rattle function preserves the original numerical semantics, even
where duplicate rank values represent equal rational endpoints.

The total function has an explicit strictly decreasing interval-width
measure, safe midpoint arithmetic/indexing, and two adjacent-boundary
postconditions. It accepts any input vector. If the input is sorted
nondecreasingly, these two adjacent-boundary conditions imply the
ordinary lower-bound result: all earlier values are strictly below the
key and all later values are at least the key. This implication follows
by transitivity; global sortedness, exact rational rank compression, and
the active-set insertion/removal container are NOT yet proved here.
The function consumes its Vec; no borrowed production integration or
wall-time speed claim is made.

Pinned Preview 4, Linux x86-64; exact proof 5 steps, native witness exit
42, ordinary runtime boundary test passed. The deliberately wrong
return-0 implementation was rejected at the right-boundary postcondition,
not because of a compilation error. The test-only copy in
`tests/oracle-main.rt` adds a separate exhaustive runtime check: all
19,531 vectors of lengths 0..6 over ranks 0..4, keys 0..6, checking
adjacent bracket conditions for arbitrary order and an independently
scanned lower bound after sorting. 136,717 pairs passed in the native
test runner; the original function body is unchanged. To repeat, copy
the test-only source to src/main.rt in a disposable project copy and run
cargo-rattle test. The theorem and native proved executable correspond
to the original src/main.rt, not the test-only extension.

The package qualification used a restricted address space and
non-optimized library tables. Compiler, proof kit, and target model
remain trusted. It is not a proof of the entire polynomial solver.
