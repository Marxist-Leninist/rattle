# Rattle bounded exact optimizer

Independent research implementation of bounded rational LP, MILP and binary QUBO
optimization. No proprietary solver implementation or external service is used.
The objective is maximization with explicit variable bounds and integer/rational
input. The strict text LP subset supports explicit signed integer coefficients,
one objective line, named <= rows and a Binary section; the canonical Python
interface supports bounded signed integer, rational LP, mixed-integer and
binary-quadratic cases. It rejects unsupported syntax instead of approximating it.

## What is implemented and checked
- Rational bounded LP: exact basis enumeration; an independently checked
  nonnegative dual certificate proves optimum, or Farkas witness proves infeasibility.
- General bounded integer and binary QUBO: branch-and-bound partition tree, exact
  feasibility/objective bounds and a separate exact checker that verifies every
  split/prune/leaf. May fail closed at node cap.
- Mixed continuous/integer LP: full finite integer domain partition with exact
  rational LP primal/dual or infeasibility certificates for each assignment;
  detects missing/repeated assignments. Deliberately small dimensions/domains.
- Binary nonnegative two-resource knapsack DP and weighted balanced max-cut:
  actual Rattle native ABI implementation, independent dense DP and exhaustive
  vectorized checking. Native specialization is not a generic LP/MILP solver.

## Frozen public synthetic fixtures, actual results
- 36 binaries, two capacities 204 and185, deterministic seed20261225:
  objective810, 23,187 reachable final resource states, assignment verified.
- 20 vertices,81 weighted edges, exactly10 selected, vertex1 fixed zero:
  objective627, 92,378 exact balanced assignments, assignment verified.
- Python:120 cases,121 malformed/wrong certificate rejected; 27 additional real
  mixed-integer cases,27 missing assignment certificates rejected; exact rational
  examples20/3 and2/3. HiGHS comparisons use SciPy1.17.0.
- Actual Rattle binary SHA256
  8f71953cbb7a15603c912e61fe3c31cf1c0046e728157645c26535b170259f5f.
  96 random binary resource DP +96 random balanced cut +40-item zero-resource
  edge case; 17 malformed frames rejected. Fixed public optima and witness exact.
- Nine repeated, alternating one-core warm solver measurements, preconstructed
  HiGHS input, Rattle framing included: native13.281 ms vs HiGHS27.198 ms
  (36bin), native111.975 ms vs HiGHS403.964 ms (20cut). Exact independent
  verification medians17.396 ms and648.403 ms. Solve+verify therefore does not
  outperform the HiGHS solve-only baseline in those measurements. A separate
  revised cut checker measured old1.088s/new.173s and native+new.350s in a
  different session; do not compare that figure to an earlier HiGHS number as
  a matched speed test. 80 fresh random checks and wrong-count rejection passed.

## Reproduce
Python 3 with numpy and scipy; `python run.py`, `python mixed_test.py`.
Rattle compiler source upstream anthropics/rattle pinned
3237c1496bb7566637d2bacf51c67d8c984d4e56; public bootstrapped archive
https://github.com/CS21B043/rattle-bench/releases/download/rattle-3237c1496/rattle-3237c1496-x86_64-linux.tar.zst
SHA256 05c736b843a8db2713e532f3c047bb35ba4d3f7d05e24341dc5c36dc4b74af8d,
compiler binary f33002fbf311d44a0c1d4df229dbcbed5bdb06e401a992fb12f615fdc35747e0.
Set RATTLE and RATTLE_LIBRARY, run `bash native-dev/build.sh`, then
`python native_oracle.py`, `python matched.py`, `python fast_verify_test.py`.
The original O3 build exceeded a 3GiB virtual-address limit before compiling
(table reservation ≥9GiB); dev build succeeded at original cap. No hidden
optimized fallback. Source contains scoped arithmetic contracts in bounds.rt;
**native build uses --unproved, no theorem was run here**, and these are not a
formal proof of the parser, loops, solver, compiler or ABI. The independent exact
numerical certificates and source contracts are distinct evidence types.

This is a limited research benchmark, not an industrial solver, proof assistant
or performance claim about Orion or any unknown hardware. All fixtures and
code here are original synthetic engineering artifacts; no proprietary code,
private data, tokens or machine identifiers are included.
