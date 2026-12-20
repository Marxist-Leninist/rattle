# Checked interval consumer loop

The new total Rattle function `union_ordered` consumes the same ordered interval
sequence that the accounting CLI previously accumulated in its unproved Rust
dialect `main`. The isolated new `main.rt` parses and collects the pairs, calls
this function, and prints its result or follows the existing rejection path.
The original five functions and their contracts remain byte-for-byte unchanged.

## Complete contract

For a slice of pairs of `u64`, let an interval cover integer positions `p` with
`lo <= p < hi`. Let `S` be the set of positions covered by any supplied interval.
The function returns exactly:

- `Some(|S|)` if every `lo <= hi` and the starts are nondecreasing;
- `None` if any interval is reversed or any start descends.

This is an equality with the complete `Option` result, not only a
`Some`-implies-correct condition. It imposes no input precondition. Empty input
returns `Some(0)`. Degenerate intervals, duplicates, nesting, adjacency and the
maximum `u64` endpoint are included. Parsing numbers outside the `u64` domain
belongs to the native CLI, rather than this typed source contract.

`specs/Lib.antt` defines acceptance as a Boolean predicate over the entire list.
Its cardinality definition counts point membership below the greatest endpoint:
`count (highest rows) (covers rows)`. It does not define the result by the
implementation's accumulator recurrence. The auxiliary `checked_fold` and
`remaining` definitions connect the loop to that independent specification.

## Checked reasoning

`proofs/Algebra.antt` proves the ordered residual sweep equals the cardinality
of the covered positions at or above the current high mark. The central
membership equation splits those positions into the next interval's new part
and the remaining list's positions at or above the new high mark. These parts
are disjoint. The sorted-start condition is essential to this equation.

The generic count-congruence and disjoint-count inductions follow the earlier
`interval_union` algebra at commit `82419885d32730949cac948907b744e05abeee6e`.
The new work connects the ordered sweep, including empty intervals, to that
point-counting semantics and then to actual Rattle iteration. It does not
relabel the older insertion/normalization proof as a proof of this loop.

The loop invariant records `total <= high` and equality between the remaining
state's complete checked fold and the original input's fold. The unchanged
`extend` contract establishes both the new contribution and
`contribution + old_high <= new_high`. Together these prove the addition cannot
overflow. The slice iterator's finite-remaining contract supplies termination.

The full helper crate's theorem and typing were accepted at type/search depth
128 with one compiler thread. There are no new axioms, no `--only` selection,
no sliced theorem and no excluded helper functions. The checked core interface
and contracts are reused only after exact receipt/source/artifact/cache checks.
They remain assumptions for this helper result: this run does not establish
the full core theorem or the correctness of the Rattle compiler.

## Evidence and controls

[fold.summary.json](fold.summary.json) binds the new source result. The final
portable verifier accepted the theorem and typing, and rejected all five
deliberate source mutations:

| Mutation | Required outcome |
| --- | --- |
| Double-count overlapping bytes in `extend` | Theorem rejected |
| Admit unequal samples | Theorem rejected |
| Ignore an existing resource charge | Theorem rejected |
| Replace the loop's accumulated total with the latest contribution | Theorem rejected |
| Ignore descending starts | Theorem rejected |

These mutations are checked against the unchanged full contract and invariant.
The last two exercise obligations introduced by the complete loop.

[fold-native.summary.json](fold-native.summary.json) records a separate native
build and execution test. The existing `build.sh` recipe builds the actual new
`main.rt` and ledger code, with serial Rattle compilation and its existing
`--unproved` link. The resulting executable is bound by SHA-256. This is not a
native proof verdict or a general C/Rattle compilation theorem.

The native test uses explicit Python sets of covered integer positions,
independent of either high-mark sweep implementation. It executes all 1,111
sequences of length zero through three drawn from ten half-open intervals over
endpoints 0 through 3, including unsorted sequences. With reversed intervals
and boundary cases, 1,128 native union queries pass: 434 are accepted with the
exact expected number and 694 are rejected. Three very large interval cases
use separately stated closed-form expected values instead of enumerating
billions of positions. The existing Python ledger consumer's 64 controls also
pass unchanged: 48 Boolean decisions, seven resource edges, three unions and
six malformed inputs. A descending list whose union count would still be zero
is explicitly rejected, so merely obtaining the right number cannot mask the
missing sorting check.

The theorem check took 3.018 seconds with a 524,075,008-byte measured child peak
RSS; typing took 1.146 seconds with 276,549,632 bytes. The serial native build
took 5.566 seconds and its sampled process-group RSS peak was 188,739,584 bytes.
These are observations of this run, not promised resource bounds or comparative
compiler benchmarks.

## Reproduce

`verify.py` preserves the prior accounting verifier's command-line interface:

```sh
python3 -B "$a/verify.py" --compiler "$RATTLE" --source-root "$SOURCE" \
  --checked-logic "$LOGIC" --core-artifacts "$PREP/core" \
  --preparation-receipt "$PREP/receipt.json" \
  --input-helper "$v/rattle_lifecycle/verify.py" \
  --receipt-helper "$v/core/verify.py" --work-dir "$WORK/fold-proof"
```

It now includes all `specs/` files through `--spec`, all handwritten proof files,
and the new invariant. It requires the reviewed resource helper whose SHA-256
is recorded in the verifier. Before every compiler launch it requires 4 GiB of
host `MemAvailable`; it uses a real 8 GiB address-space limit, a sampled 2 GiB
compiler-RSS threshold, and 1 GiB host-memory and filesystem floors. The RSS
threshold is software supervision, not a hard cgroup cap. Source, dependency,
generated mutant and output bindings are rechecked before/after and before
success; these are observations rather than immutable execution snapshots.

For the native integration and independent oracle, use fresh output directories:

```sh
python3 -B "$a/native.py" --compiler "$RATTLE" --library "$RATTLE_LIBRARY" \
  --build-script "$LIBRARY/child_process/build.sh" \
  --supervisor "$v/core/verify.py" --main "$a/src/main.rt" \
  --proof-receipt "$WORK/fold-proof/receipt.json" \
  --input-helper "$v/rattle_lifecycle/verify.py" --out "$WORK/fold-native"
python3 -B "$a/test_native.py" --ledger "$WORK/fold-native/build/app" \
  --proof-receipt "$WORK/fold-proof/receipt.json" \
  --native-receipt "$WORK/fold-native/receipt.json" --consumer "$a/ledger.py" \
  --out "$WORK/fold-native-tests"
```

The native build sampler measures the owned build process group's RSS sum and
retains its leader unreaped until teardown. Tool wrappers execute exact bound
compiler paths with direct parent-death signaling. Processes that deliberately
leave that group are outside its sampled total. The wrappers and observation
machinery are trusted engineering, not part of the source theorem.

The CLI parser, vector allocation, sorting in Python, input provenance,
compiler and native linking remain outside the loop theorem. Historical
accounting receipts and monitor counts retain their original bindings; the
new result is stored separately rather than overwriting their provenance.
