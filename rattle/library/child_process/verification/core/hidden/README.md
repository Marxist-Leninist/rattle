# Selected actual-core hidden-address proof

The actual core function `object::unproved::address_of_hidden` now has an
accepted by-hand proof and an accepted typing check. Its Rattle source and
contract are unchanged. The new proof opens the existing `RefDyn` ownership
definition, executes the actual field extraction, and justifies the call to
`NonNull::as_ptr` using its existing contract and body proof.

This establishes the selected function's safety, totality and ownership
obligations under its existing contract. That contract has no explicit
functional `ensures` clause equating the return value with a hidden address.
This result therefore does not introduce such a public postcondition. It is
also not a complete-core, compiler-native, libc, kernel or whole-system proof.

## What the patch changes

`core-hidden.patch` is a reviewable two-file addition to the previously checked
GCD core candidate. It adds `rattle/library/core/proofs/HiddenAddress.antt` and
exports the selected body proof from the canonical `proofs/Lib.antt`. No
Rattle function, contract, ownership definition, axiom or trusted exclusion is
changed. `changed-files.json` records the expected before/after file hashes.

The new module contains the exact existing `NonNull::as_ptr` body proof so the
focused replay can supply the actual callee without loading unrelated proof
families. The canonical core root already exports that callee from its original
module, so the integration patch exports only the new hidden-address proof.
The accepted focused root exports both. The full canonical root with this
integration patch has not been replayed: the accepted result uses the explicit
focused map included here.

## Why ownership matters here

`RefDyn` has a custom logical value and ownership definition. Treating it as an
ordinary pair of freely accessible fields does not justify the actual MIR
projection. The proof obtains its established two-word representation from
`open_object`, using the existing `RefDyn` ownership law. The equality `w.are`
then rewrites the actual input value to that representation. `past_words`
checks the real field-extraction transition, after which the normal callee
contract supplies the raw-pointer result.

The first development drafts exposed the representation successfully but used
the wrong helper for clauses that have no explicitly written plain condition.
The accepted version uses the ordinary `asking_nothing` and `plain_result`
helpers. It neither weakens the source contract nor replaces a proof goal with
an assumption.

## Exact accepted scope and results

The theorem command selects exactly `object-unproved-address_of_hidden` with
`--only`; required callees remain included. It uses no `--trial`, `--sliced`,
`--no-callees`, additional axiom, or unproved-module flag. The focused map has
30 files and retains the 35 mandatory core by-hand laws, their required
parametricity witnesses, two existing GCD answers, the new selected proof and
the existing `as_ptr` proof. A selected check does not count the rest of core
as proved.

| Required gate | Result | Seconds | Wait-accounted peak child RSS, bytes |
| --- | --- | ---: | ---: |
| Actual selected theorem, type depth 2 | Exit 0 | 67.394 | 3,254,972,416 |
| Typing of its theorem, depth 128 | Exit 0 | 2.114 | 753,823,744 |
| Invalid ownership-rewrite control | Expected exit 1 | 67.399 | 3,257,024,512 |

The combined verification-pipeline index is **3/3 required gates passed**. Its
ordering is: **1. accepted ownership proof; 2. invalid identity rewrite,
rejected as intended**. This index measures the stated checks. Compiler-wide
and whole-system semantic coverage percentages remain unavailable.

The positive receipt SHA-256 is
`8fdc5f0223cdc2f6690ea97fe2387f901618726db5ad28c6df2df9ce8128c261`.
The accepted proof-source SHA-256 is
`54030bf8c6ad4c2942a6c690c0f1711bed6a009c31d96d93ac655b94925d5f15`.
`summary.json` also records the exact runner, compiler, proof map, source,
dependency receipt and output hashes, resource measurements and limitations.

### Negative control

`negative-control.patch` changes just
`rewriting 0 refl (sym w.are)` to `rewriting 0 refl refl`. This removes the
ownership-derived representation equality needed to connect the actual input
to the field projection. The checker rejected the mutated proof at
`past_words refl`, reported that the comparison does not hold, and finished
with two errors. It exited normally with code 1; there was no timeout or
resource stop and no theorem output.

The negative receipt SHA-256 is
`f06d714f393080a1ca260d840460e64a5abffb02615a4e285c5ebcf0120f8574`.
`check_control.py` checks this precise diagnostic, unchanged dependency
fingerprints, the one-source mutation, and normal checker failure. It refuses
to count a resource stop as the control. This is an invalid-proof rejection,
not a behavioral counterexample. In particular, the old raw-pointer contract
does not require every wrong-pointer implementation mutation to fail.

## Dependency reuse and resource bounds

The run reuses only six interface/contracts artifacts and checked logic bound
to the successful prior GCD receipt. The prepared core interfaces use type
depth 128 and contracts use depth 2. The selected theorem uses depth 2;
typing and search depth are 128. The runner checks the successful prior
interface/contracts stages, their exact commands and outputs, all inherited
fixed inputs, the current compiler and resource helper, source trees, logic
manifest and cache, proof entries and generated commands. It rechecks relevant
inputs after each compiler invocation and before reporting success.

The theorem and typing outputs were fresh. A dedicated dependency prefix
exposes only the six checked artifacts, with no adjacent old compiler cache.
No old theorem cache was reused. This run does not claim to have regenerated
the contracts. Hash checks detect observed changes and bind evidence; they
do not prove checker soundness, authenticate a receipt's origin, or lock the
filesystem against an unobserved concurrent change.

Each compiler step is serial and has an 8 GiB virtual-address-space limit,
480-second timeout, sampled stop at 4 GiB compiler RSS, and 1 GiB host-available
memory and output-disk floors. Samples are taken every 0.05 seconds when
scheduled. The RSS threshold is a software observation, not a hard cgroup cap.
The reviewed helper covers the direct worker/compiler parent-death chain and
cleans owned process groups during orderly shutdown. No shared system limit
or runtime was changed.

## Reproduction

Use the matching hydrated input bundle and a successful replay of the GCD
candidate. The GCD replay produces the source tree, six dependency artifacts
and receipt expected by this runner. On a new machine, replay that preparation
at the new paths first: existing receipts and contracts record their original
absolute locations, so this runner intentionally does not rewrite their
provenance after relocation. The public code has no operational path defaults.

The variables below are paths supplied by the caller. `HIDDEN_PACKAGE` is this
extracted directory. `GCD_NEW_OUTPUT_DIRECTORY` is the successful GCD replay's
output directory; all its recorded input files must remain available unchanged.

```sh
python3 -B "$HIDDEN_PACKAGE/verify.py" \
  --input-bundle "$RATTLE_INPUT_BUNDLE" \
  --source-root "$GCD_CANDIDATE_SOURCE" \
  --resource-helper "$CORE_RESOURCE_HELPER" \
  --dependency-receipt "$GCD_NEW_OUTPUT_DIRECTORY/receipt.json" \
  --prepared-core "$GCD_NEW_OUTPUT_DIRECTORY/core" \
  --proof-package "$HIDDEN_PACKAGE" \
  --work-dir "$HIDDEN_NEW_OUTPUT_DIRECTORY"
```

The output directory must not exist. The input bundle includes `source/`,
`checked_logic/`, `toolchain/compiler` and the existing lifecycle input helper.
The compiler used for this result has SHA-256
`31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a`.
Allow about 1.4 GB for the fresh theorem/typing artifacts and their cache in
addition to the existing dependencies and the required 1 GiB free-space floor.

To reproduce the invalid-proof control, make the exact one-line change from
`negative-control.patch` in a separate copy of `HiddenAddress.antt`, then use:

```sh
python3 "$HIDDEN_PACKAGE/prepare.py" \
  --base-package "$GCD_PACKAGE" \
  --draft "$NEGATIVE_PROOF_FILE" \
  --out "$NEGATIVE_PROOF_PACKAGE"
```

Run the same verifier command with that package and a different fresh work
directory. An ordinary exit 1 is expected. Then classify the actual receipt:

```sh
python3 "$HIDDEN_PACKAGE/check_control.py" \
  --accepted-receipt "$HIDDEN_NEW_OUTPUT_DIRECTORY/receipt.json" \
  --rejected-receipt "$NEGATIVE_OUTPUT_DIRECTORY/receipt.json" \
  --accepted-source "$HIDDEN_PACKAGE/entries/HiddenAddress.antt" \
  --rejected-source "$NEGATIVE_PROOF_FILE"
```

## Integration recommendation

Apply the patch to a separate core-review branch after the GCD candidate.
Preserve the exact checked module bytes. The selected replay uses the included
focused proof map; a new combined or complete-core check is still required
before claiming that larger result. Receipts that pin the old proof tree must
be regenerated for any changed inputs; replacing their recorded hashes would
not establish a new proof run.

Other unresolved core obligations, compiler-to-machine correctness and full
native composition remain separate work. No updated whole-core failure count
is inferred from this selected success.
