# Actual-core wrong-return control

The compiler rejected an intentionally incorrect return value in the actual selected core `greatest_divisor` function. The rejection names its return proof and the unchanged functional postcondition. Fresh interfaces and contracts had already passed, and the theorem process completed normally with exit code 1. No negative theorem artifact was created.

This adds evidence that the selected function is really checked. It does not establish a complete core theorem, a native executable verdict, compiler correctness or Linux correctness.

## Files

- `negative-only.patch` changes only the final return expression from `one` to `0` in `src/slice/disjoint/unproved.rt`.
- `result.json` records input and output hashes, the original and reviewed statuses, command semantics, resource measurements and the diagnostic. Private source-root prefixes are removed from the displayed diagnostic.

The patch is deliberately invalid and belongs only in an isolated negative test source tree. The exact contract remains `ensures { result ≡ gcd one other }`. The loop, its invariant and all proof files are unchanged.

## Baseline and input binding

The baseline is the selected actual-core package at `rattle/library/child_process/verification/core/gcd` in `Marxist-Leninist/rattle`, commit `4dc633f9d4988f1ef8232f0f9603259134395325`. Its accepted raw receipt has SHA-256 `43e1695c5afaff6f04acd76237b5dbeac5867cb8ce44bef57eb6fe623302489c`.

An independent review rehashed all eight baseline outputs, 38 pinned input files, 3,114 checked-logic cache files and the source bindings for 41 logic libraries. The large theorem and typing objects were streamed from the nested archive and matched their original hashes. This review did not rerun the accepted positive theorem. The candidate core patch is a review artifact; this result does not claim that it is integrated into the published core tree.

The negative test used a private source copy, fresh core interfaces, fresh contracts and a fresh contracts cache. It reused the unchanged checked-logic inputs read-only. Before and after observations matched the peer source, proof and cache fingerprints. These byte comparisons are not immutable snapshots or authenticated provenance.

## Commands and result

All three stages used the pinned compiler, one compiler thread and search depth 128. The interface stage used maximum type depth 128. Contracts and theorem used maximum type depth 2. The theorem used `--only slice-disjoint-unproved-greatest_divisor`, the same 29 proof entries as the accepted baseline, and ordinary callee checking. There was no `--trial`, `--no-callees`, `--sliced`, `--unproved` or `--unproved-module`, and no added axiom.

| Stage | Result | Elapsed seconds | Peak child RSS, bytes |
| --- | --- | ---: | ---: |
| Fresh core interface | Passed | 0.803 | 189,673,472 |
| Fresh core contracts | Passed | 74.674 | 2,706,812,928 |
| Selected theorem with wrong return | Expected return-proof rejection | 64.063 | 3,261,460,480 |

The unchanged public verifier's worker mode supplied command validation and resource supervision. A separate negative-only harness bound the intentionally changed source. The positive verifier, positive hash pins and peer files were preserved. Raw command hashes and semantic parameters are recorded in `result.json`; this small evidence package does not add another public runner.

The process had an 8 GiB address-space limit, a sampled 4 GiB RSS stop threshold, 1 GiB host-memory and output-filesystem floors, and a 480-second stage timeout. Sampling is software supervision, not a hard RSS or cgroup cap. No timeout, resource stop or abnormal termination occurred.

## Exact rejection and review

The compiler reported:

```text
error: list a lemma about the terms that it did not look into — `grind` found no proof.
slice-disjoint-unproved-greatest_divisor-returns known = grind (gcd_zero known.euclid.one)
```

It explicitly identified the failing `slice-disjoint-unproved-greatest_divisor-ensures-as-written` goal with returned value `0`, at `proofs/Sequences/DisjointArithmetic.antt:22:58`. The raw log contains exactly one error.

The original automatic classifier did not recognize the wording “`grind` found no proof,” so its raw receipt says `negative_control_not_established`. That receipt is preserved with SHA-256 `3134d82f56530500aa70160581f97efca7f8c96fdfa00b978c99853b7e0d3a23`. A separate diagnostic-review receipt binds the log, metrics and raw commands and records the classifier false negative; its SHA-256 is `127257fb09a673fb894d9b99a04469541299d26ff984d6b2021591600d121736`. The reviewed result is an expected named return-proof rejection. The classifier and compiler were not rerun to change the historical status.

The diagnostic warns that some terms were not expanded. Its displayed symbolic valuation is not claimed to be a realizable program input or a solver-produced concrete counterexample. Separately, hand reasoning gives a simple discriminator: input `(one=1, other=0)` performs no loop iterations, requires `gcd(1,0)=1`, and the mutated body returns `0`. This arithmetic observation was not a separate runtime test.
