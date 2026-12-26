# Finite interval-union proof

## Accepted result

The Rattle checker accepted a complete AnTT normalization algebra containing **25 general propositions** and **12 concrete arithmetic propositions**. The enclosing Rattle crate also passed its theorem and required typing steps. Three deliberately incorrect variants were rejected.

The principal theorem is `normalized-union-size`: for any finite list of valid nonempty half-open spans, and any natural-number bound `cap` containing their upper endpoints, the sum of normalized span lengths equals the number of positions below `cap` present in the original union. The theorem quantifies over arbitrary finite lists; it is not a bounded enumeration of test inputs.

`Span` records a lower endpoint, an upper endpoint and a proof that the lower endpoint is strictly smaller. `insert` merges intersecting or adjacent spans by structural recursion. `normalize` repeatedly inserts spans. `contains` specifies membership and `count` gives its finite cardinality. `count` is used in the statement and induction, not to enumerate the millions of bytes in the concrete snapshot checks.

Established corollaries include preservation of membership, strictly separated normalized spans, no increase from duplicate input, invariance under adjacent swaps, extensional equality for lists with equal membership, idempotence of the measured size, monotonicity under set inclusion, and a size bounded by `cap`.

## Scope and assumptions

This is an AnTT mathematical normalization kernel checked through the Rattle proof pipeline. The production Python parser and sweep implementation have not been proved to refine this kernel. Their tests and validation are separate evidence. Artifact identity, file parsing, coordinate conversion, proof receipt authenticity, operating-system behavior and continuous runtime integrity are not established by these arithmetic theorems.

The proof harness loads receipt-bound core interfaces and contracts plus the existing checked logic. It does not establish the complete core theorem. The algebra directly imports `Prim.Native.Nat`, `native.Bool`, `std.Bool`, `std.List` and `std.Path`; it adds no axioms. Acceptance still trusts the Rattle/AnTT checker, its input and cache machinery, the loaded logic and the stated native-number extension. The tiny Rattle `identity` function is only the checked container for the AnTT module; it is not a replacement implementation of the ledger.

No whole-native executable or kernel theorem is claimed. Before/after input hashes bind the observations in this run; they are not an immutable build snapshot or independent authentication of the receipt.

## Concrete snapshot checks

The copied public manifest is pinned by SHA-256:

`924a98122d96ea8b45c92a35038a44743b85ad1830845dbd8ccdbf9777f1192e`

`write_cases.py` renders exact interval lists from that manifest. `verify.py` regenerates their expected source and binding in memory and rejects stale or changed input. The checker evaluates normalized lengths directly; it does not expand byte ranges.

| Measurement | Unique selected count | Denominator count |
| --- | ---: | ---: |
| C bridge instruction selection | 161 | 1,076 |
| AnTT instruction locations | 18 | 177 |
| C and AnTT location union in the same linked ELF | 179 | 1,253 |
| Disk-kernel selection | 68 | 23,068,672 |
| This runtime capture bundle | 44 | 68 |
| Pinned source-line bundle | 223 | 11,084 |

The C and AnTT selections use the same linked-ELF coordinate space and are disjoint in this snapshot. Disk-kernel bytes, captured bytes and source lines remain separate. These are exact selection counts; they are not semantic-correctness percentages.

## Validation

| Required check | Observed result |
| --- | --- |
| union_theorem | Accepted; exit 0; 2.635 s |
| union_typing | Accepted; exit 0; 1.064 s |
| kept_overlap | Rejected as required; exit 1; 2.22 s |
| closed_right_endpoint | Rejected as required; exit 1; 1.98 s |
| incorrect_snapshot_count | Rejected as required; exit 1; 1.91 s |

The negative controls retain overlapping intervals, change the half-open right endpoint to a closed endpoint, and change the known 161-byte count to 162. The first two fail the intended arithmetic/normalization claims. The last reduces to the rejected equality `161 ≡ 162`.

Fixed verification index: **100/100 = 5/5 required checker outcomes**. This is a verification-run outcome index, not a compiler/kernel proof-coverage percentage. The final run used one compiler thread, a 3 GiB virtual-address cap and a separately sampled 1 GiB RSS stop. Its maximum sampled compiler RSS was 456597504 bytes. No proof job remains running.

## Named facts

| Module | Accepted propositions |
| --- | --- |
| Algebra.antt | `join-has`, `contains-insert`, `normalize-membership`, `after-weaken`, `after-insert`, `separated-insert`, `normalize-separated`, `count-span`, `count-or-disjoint`, `contains-after`, `count-empty`, `count-separated`, `before-insert`, `normalize-before`, `clipped-measure`, `count-congr`, `normalized-union-size`, `count-bound`, `normalized-size-bound`, `duplicate-no-gain`, `adjacent-swap-preserves-size`, `normalized-extensional`, `normalized-idempotent-size`, `count-monotone`, `normalized-monotone` |
| Cases.antt | `c-bridge-count`, `c-bridge-denominator-count`, `antt-sites-count`, `antt-sites-denominator-count`, `native-location-union-count`, `native-location-union-denominator-count`, `kernel-disk-count`, `kernel-disk-denominator-count`, `kernel-capture-count`, `kernel-capture-denominator-count`, `linux-source-count`, `linux-source-denominator-count` |

## Reproducing

Use `verify.py` with an existing matching compiler, full source inputs, checked-logic bundle and locally prepared core interface/contracts. Supply the successful preparation receipt and the pinned input/receipt helpers; the runner validates their fingerprints before reuse. Choose a new work directory for every accepted run. The required arguments are listed by `python3 verify.py --help`.

Original prepared artifacts retain source-path dependencies. On a different machine, prepare matching artifacts against that machine’s actual source paths rather than silently rewriting tracked paths or treating copied contracts as relocatable.

Run `write_cases.py path/to/manifest.json` only when intentionally changing the bound snapshot, then run the full checker again. The renderer writes the copied manifest, its binding record and `proofs/Cases.antt`. The accepted general algebra is in `proofs/Algebra.antt`.

`run-final/receipt.json` records exact commands, all fixed input and dependency hashes, accepted outputs, mutation input hashes, log hashes, timing and memory observations. Source files and final evidence files are listed in `file-inventory.json`; development attempts are not part of the release source.
