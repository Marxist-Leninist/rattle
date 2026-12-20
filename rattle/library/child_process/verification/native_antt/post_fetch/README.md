# Checked post-fetch execution for the child-process adapters

This component proves six AnTT statements about the upstream `runFetched`
semantics for the three MOVSXD byte strings used by the native adapter checks.
It composes the accepted `WaitExecution` instruction result with the actual
post-fetch wrapper: instruction-pointer wrapping, interrupt-shadow clearing,
resume-flag (RF) clearing, the data-breakpoint wrapper and single-step handling.

The checked source is `src/Lib.antt`, mounted as `FetchedExecution`. The exact
imported instruction-execution source is retained under
`dependencies/WaitExecution/Lib.antt`, mounted as `WaitExecution`. Both modules'
source digests and the required compiler/model inputs are in `pins.json`.
Existing `native_antt` modules are unchanged.

## Statements and premises

| Statement | Checked result |
| --- | --- |
| `watching_empty` | The data-access wrapper returns the instruction semantics when its active-breakpoint result is empty. |
| `no_single_step` | Single-step handling returns without a trap when TF is clear both before and after the instruction. |
| `movsxd_fetched` | Actual `runFetched` performs the MOVSXD register update after the specified RF, shadow and instruction-pointer preparation. |
| `rdi_bytes_fetched` | Bytes `48 63 ff` decode and execute through that post-fetch wrapper. |
| `rsi_bytes_fetched` | Bytes `48 63 f6` decode and execute through that post-fetch wrapper. |
| `rax_bytes_fetched` | Bytes `48 63 c0` decode and execute through that post-fetch wrapper. |

The execution theorems require CET branch-target admission, TF clear in the
starting and current states, and an empty active data/port-breakpoint result in
the prepared state. The byte theorems also require a 64-bit starting decoder
mode. These are explicit propositions that a larger proof still has to
establish. The active-breakpoint premise has not been replaced with an assumed
OS fact.

The original check accepted all six statements in 25.65 seconds using one
compiler thread and about 568 MiB peak RSS. `evidence/summary.json` binds the
source, imported proof, checked interface, compiler, receipt and cache digests.
The imported `WaitExecution` source digest is
`708b1658089ca20ef50422f67c63a8317773dfdcfe0d6c424536611a518de6c6`;
its admitted receipt digest is
`c4466c82d4881cb425c6fed6f4ecafa7ab4cd4752c886ec6f914feea3c9c7be4`.

## Reproduce the component check

Start from an admitted `compiler logic` receipt containing the existing
`WaitAdapter` decoder/body library and the exact pinned model. The receipt's
original source, manifest, compiler and checked cache must still be accessible.
The helper used to fingerprint those inputs is the existing
`verification/rattle_lifecycle/verify.py`.

```sh
python3 check.py   --base-receipt /path/to/admitted-receipt.json   --base-receipt-sha256 EXPECTED_SHA256   --output /path/to/new-post-fetch-check
```

The runner validates the base cache and every logic source, snapshots the two
bundled modules, copies the base cache, checks both modules with one compiler
thread and records exact inputs and output interfaces. It adds no axioms and
uses none of `--trial`, `--only`, `--sliced` or `--untracked`. If either module
already exists in the base, its digest must match the bundled source.

For an isolated cache that belongs to the caller, `--reuse-owned-cache` avoids a
second large cache copy. This option changes that cache in place. Do not use it
on another agent's active or retained cache. `--input-helper` can identify the
same pinned helper when checking outside the repository layout.

## Semantic negative control

`rf_negative.antt` contains exactly one named theorem,
`FetchedExecutionNegativeV2.rf_preserved_true`. It deliberately asks for RF to
be true after the same actual execution. The checker rejects its proof at the
Boolean mismatch: the expected field is true and the actual field is false.
This is a semantic rejection, not a parse or scope failure.

```sh
python3 negative.py   --positive-receipt /path/to/new-post-fetch-check/receipt.json   --positive-receipt-sha256 EXPECTED_SHA256   --output /path/to/new-rf-negative-check
```

This runner uses the caller-owned positive cache without cloning it. It retains
the baseline metadata, receipt and interface, checks the single false theorem,
then moves the rejected outputs into its own result directory and restores the
baseline cache byte for byte. It requires the diagnostic to identify the
expected-true/actual-false contradiction. The accepted baseline interface and
cache were unchanged after the recorded control.

| Verification ranking | Case | Result |
| --- | --- | --- |
| 1 | Actual post-fetch behavior | Six statements accepted. |
| 2 | Incorrect RF=true postcondition | Named theorem rejected. |

This ordering concerns this component's verification result. It is not a
performance or whole-program safety score.

## Remaining proof boundary

This component ends at `runFetched`. It does not prove instruction fetching,
page-table access, a complete processor cycle, machine-state commit, stack and
return-address behavior, the complete ABI adapter, foreign-call composition,
the C bridge, the Child wrapper, process creation or Linux kernel behavior.
It creates no whole-native verdict and does not authorize removing
`--unproved` from the monitor build. The proof-cache contents and proof checker
remain trusted inputs; observed hashes bind bytes rather than excluding
concurrent filesystem writes.

The packaged positive and negative runners were also exercised on the admitted
owned cache. Their receipt digests and outcomes are recorded separately in the
evidence summary; the cache was restored after the negative check.

## Negative-control baseline provenance

Before running the compiler, the negative runner requires an admitted positive
receipt with unchanged input observations and an explicit empty added-axioms
list. It compares the present compiler, original logic manifest and imported
logic sources with that receipt. It checks the compiler, receipt, helper,
original manifest and sources again afterward, alongside exact cache restoration.

`test_negative_preflight.py` uses small dummy inputs and a mocked compiler-call
sentinel. The unchanged fixture reaches that sentinel. A changed compiler,
changed imported source, changed manifest, unobserved baseline or axiom-bearing
baseline is rejected before the call. All six tests passed; no real compiler is
run by those dummy tests. The unchanged admitted baseline was then used once for
the actual semantic RF negative, which still rejected the false postcondition
and restored the original cache and interface.

```sh
python3 test_negative_preflight.py -v
```
