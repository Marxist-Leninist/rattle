# Exact rank interval admission for polynomial root certificates

This isolated experiment is a step toward replacing the quadratic disjointness
scan in the polynomial-roots verifier (upstream merged commit
8858553cf6ec7995d9985cd2a27a6ad37c0c812f). It does not change the solver.

For finite positive-area rectangles with exact rational coordinates, compress
each axis by sorting distinct endpoints exactly; replacing endpoints by their
order ranks preserves strict and non-strict comparisons, including ties.
At an x start event, every prior active rectangle has an x interval that
strictly overlaps the incoming rectangle. End events must precede starts at
equal x. In an active set whose y intervals are sorted and pairwise
interior-disjoint, checking the adjacent predecessor end and successor start
is sufficient: earlier ends are at or below the predecessor start and later
starts at or above the successor end. The left/right transitivity contracts
capture those implications. With absent neighbors use rank extrema as
sentinels; no arithmetic is done on coordinate values.

The four total Rattle functions prove bounded rank admission, both directions
of the local gap predicate, strict common-x overlap and boundary-touch
behavior, and both transitive implications. The proof does not establish
the correctness of a complete rational rank compression, sorted container,
event traversal, contour winding, certificate acceptance or the entire
polynomial solver. The rank-domain limit is u32. Boundary-touch handling is
appropriate only with independently root-free contours.

## Qualification
Pinned public Preview 4, commit 9e57822798fe1ee3dd8db771fc9cd88ac631c053,
Linux x86-64. Actual `cargo-rattle prove --offline -j 1 --no-cache` gave
five proof steps and a proved native executable (exit 42); two runtime
tests passed. Both one-line strictness mutants were rejected by proof
(exit 101): change left_end <= lo to left_end < lo in gap, or later_start <
earlier_end to later_start <= earlier_end in common_x. The counterexamples
are the smallest valid touching intervals. Compiler and proof-kit trust
remain; bounded address-space run used unoptimized library tables. No GPU,
Windows, ARM64 or whole-solver proof claimed.
