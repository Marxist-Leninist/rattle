# Full 2D rectangle sweep-line invariant and overlap soundness

This additive experiment completes the remaining outer-loop step of
`experiments/rectangle-gap-20270101`: composing the previously proved event
generation, sorting, uniqueness, event resolution, active y-interval splice,
source binding, and active-ID uniqueness components into a whole-program proved
2D interior-disjointness verifier (`sweep_disjoint`). It does not modify the
`polynomial_roots` solver or any prior experiment directory.

## What is proved

For `N < 2^32` positive-area `u32` rank rectangles `(x0[j], x1[j]) × (y0[j], y1[j])`
with `x0[j] < x1[j]` and `y0[j] < y1[j]`:

- **Full sweep invariant (`SweepFacts.FullSweepInv`)** at every step `0 ≤ i ≤ 2*N`:
  - active parallel arrays `(s, e, ids)` have matching length, valid positive
    y-intervals (`s[a] < e[a]`), strict separation (`e[a] ≤ s[b]` for `a < b`),
    and exact source binding (`ids[j] < N`, `s[j] == y0[ids[j]]`, `e[j] == y1[ids[j]]`);
  - **exact prefix bijection**: every active slot `ids[a]` has a start event in
    `events[0..i]` and no end event in `events[0..i]` (`ActiveFromPrefix`), and
    every rectangle `r` started in `events[0..i]` without an end in `events[0..i]`
    appears in `ids` (`PrefixToActive`);
  - **started-pair disjointness** (`DisjointStarted`): every distinct pair of
    rectangles whose start events appear in `events[0..i]` is 2D interior-disjoint.
- **End-event non-failure (`SweepFacts.end_cannot_fail`)**: an end event at step
  `i` must find its rectangle already active, eliminating the `end_missing`
  failure path (`ok == 0` can only arise on a start-event y-interval conflict).
- **Soundness of acceptance (`sweep_disjoint` `ensures disjoint`)**: when
  `result.0 == 1`, every distinct pair `(a, b)` with `a, b < N` satisfies
  `x1[a] ≤ x0[b] ⊎ x1[b] ≤ x0[a] ⊎ y1[a] ≤ y0[b] ⊎ y1[b] ≤ y0[a]` (boundary
  touching allowed).
- **Soundness of rejection (`sweep_disjoint` `ensures overlap`)**: when
  `result.0 == 0`, `(result.1, result.2)` is a concrete witness with
  `result.1 < N`, `result.2 < N`, `result.1 ≠ result.2`, and strict 2D interior
  overlap in both `x` and `y`.
- **Empty active set at loop exit (`assert_active_empty` via `SweepFacts.active_empty_at_exit`)**:
  discharged directly before returning `(1, 0, 0)`.

Together, `flag`, `disjoint`, and `overlap` establish full bidirectional
decidability on positive-area rank rectangles: `sweep_disjoint` returns `(1, 0, 0)`
if and only if all distinct pairs are 2D interior-disjoint.

## Qualification

Pinned public Preview 4, `rattle 0.1.0-preview.4` (commit
`9e57822798fe1ee3dd8db771fc9cd88ac631c053`), Linux x86-64:

- **Whole-program `--no-cache` proof (`package-qualify.py`)**: 5 steps, 0 reused
  steps, 24/24 contracted functions proved (`0` unproved, `0` foreign, `0`
  assumptions), 80.107 s wall (50.5 s proof time), 920,736 KiB peak sampled
  process-group RSS; proved native ELF exited `42`
  (`sha256: 7ec3d8c2ae4cdf9d2a99ac1f9dfb0c46dcffbf439d8069fcf3ea93ac648a469e`).
- **Independent native `O(N^2)` oracle (`native-oracle`)**: 4/4 tests passed
  (2.163 s, 32,700 KiB peak RSS): 47,989 exhaustive small rectangle lists
  (`N ∈ 0..4` on `{0,1,2,3}`: 7,101 disjoint, 40,888 overlapping), 5,000
  deterministic random and tiled instances (`N ∈ 2..22`), 1,000 step-by-step
  prefix-bijection replays verifying exact active-set equality and end
  non-failure, and 12 boundary/touching/`u32::MAX` edge cases.
- **Negative controls (`generate-controls.py`, byte-equal regeneration verified)**:
  all three mutations rejected by `cargo-rattle prove --no-cache --no-unfold`
  (`RC=101`) and contradicted by failing native counterexample assertions (`RC=101`):
  1. `wrong-touch-reject`: weakening `>` to `>=` in `admit_interval` (rejected at
     `admit_interval-returns-then-read_rank-lo-clause-rejected`; native fails on
     y-touching rectangles).
  2. `wrong-phase-tie`: swapping start/end phase bits in `pair` (rejected at
     `pair-returns-clause-first` / `pair-returns-clause-last`; native panics on
     premature end event).
  3. `wrong-disjoint-claim`: weakening `sweep_disjoint` `disjoint` guard from
     `result.0 ≡ 1` to `result.0 ≤ 1` (rejected at
     `sweep_disjoint-returns-then-ok-eq0-clause-disjoint`; native fails on an
     overlapping pair).

Exact receipts and SHA-256 digests are in `qualification.json`.

## Reproducing

Run from this directory with the official Preview 4 kit:

```sh
python3 package-qualify.py /path/to/rattle-x86_64-linux
python3 package-controls.py /path/to/rattle-x86_64-linux test native-oracle
python3 generate-controls.py
python3 package-controls.py /path/to/rattle-x86_64-linux prove wrong-touch-reject
python3 package-controls.py /path/to/rattle-x86_64-linux prove wrong-phase-tie
python3 package-controls.py /path/to/rattle-x86_64-linux prove wrong-disjoint-claim
# Native counterexample tests must fail at the expected assertion (receipt rc=101;
# runner exits nonzero because mode 'test' expects rc=0).
python3 package-controls.py /path/to/rattle-x86_64-linux test native-wrong-touch-reject
python3 package-controls.py /path/to/rattle-x86_64-linux test native-wrong-phase-tie
python3 package-controls.py /path/to/rattle-x86_64-linux test native-wrong-disjoint-claim
```

`package-controls.py` automatically stages standalone test packages outside any
ancestor `MODULE.bazel` so `cargo-rattle test` works both inside a repository
checkout and in an isolated directory.

## Scope and limits

This proves the complete 2D sweep-line verifier on `u32` rank rectangles
(`N < 2^32`) under Preview 4 on Linux x86-64. It does **not** prove exact
rational-to-rank coordinate compression, `polynomial_roots` contour winding or
solver integration, `O(N log N)` tree structures (the active y-set uses `Vec`
insertion/removal), termination of allocating `Vec` operations, or Windows /
ARM64 / GPU execution. The proof rests on Preview 4's unverified compiler
checker, logic, and prebuilt standard-library contracts (`RLIMIT_AS=4 GiB` used
unoptimized library tables).
