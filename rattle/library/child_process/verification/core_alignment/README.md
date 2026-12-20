# Checked panic condition for the actual raw-pointer alignment methods

The two actual core methods on `*const T` and `*mut T` passed a selected
Rattle/AnTT theorem and the subsequent typing check with this stronger contract:

```rattle
panics_only_if { ¬ specs.unsigned.IsPowerOfTwo align }
```

The previous contract allowed a panic unconditionally. The executable body,
signature and input requirements are unchanged. In the checked Rattle model,
the strengthened contract excludes a panic when the supplied alignment is a
power of two. The returned offset has no functional postcondition here. The accepted theorem
also checks the methods' existing conditional totality under fair scheduling
and the model's panic-report and resource/layout qualifications. See the
[totality clarification](TOTALITY.md), which corrects the earlier narrower
description without changing any proof artifact or rerunning the checker.

The accepted source snapshot consists of the original hydrated core source,
the earlier checked GCD changes, and the one-line alignment contract change.
`changed-files.json` and `changed_sources/` identify all seven changed files.
Only the alignment contract is new in this work. This package checks that
specific snapshot; it does not assert a whole-core result for a later merged
repository state.

## Actual results

| Evidence | Result |
| --- | --- |
| Both actual pointer methods and their required callees | Theorem accepted, 69.697 s |
| Typing of the accepted theorem | Accepted, 2.841 s |
| False unconditional no-panic contract, with fresh interface/contracts | Rejected at both actual `abort-allowed` goals |
| Preparation reuse and clean-prefix regression methods | 11 passed |
| Portable source staging | Produced the complete core-tree fingerprints recorded by the accepted theorem run |

The two selected compiler names are
`ptr-addresses-impl-const-T-2-align_offset` and
`ptr-addresses-impl-mut-T-align_offset`. The theorem command has both `--only`
arguments and keeps normal callee checking enabled. It uses no `--trial`,
`--no-callees`, unproved-module exclusion or added axiom.

The focused proof map has 48 input entries and 51 required exports. It includes
the real upstream panic-reporting, slice, pointer, type/ownership and integer
proof dependencies. Two small automatic proof bodies are copied verbatim from
upstream: the `usize` power-of-two test and `RefStr::as_bytes` UTF-8 fact. Supplying
only those needed proof bodies avoids importing unrelated text-loop proof
goals. The selected functions' actual callees remain checked.

The semantic control changes only the panic condition to `⊥`, keeps the same
executable body and requirements, and generates fresh contracts. Its interface
and contracts steps pass. The theorem then fails normally with exactly these
two obligations:

```text
ptr-addresses-impl-const-T-2-align_offset: abort-allowed: top implies bottom
ptr-addresses-impl-mut-T-align_offset:     abort-allowed: top implies bottom
```

This is one deliberately false contract variant, rejected for both methods.
It is a semantic proof failure, rather than a resource stop or stale-source
binding failure. The control does not add a contradictory input requirement.

## Reproduction

Use the original verified input bundle, its successful fresh-logic preparation
receipt, and the reviewed core resource supervisor. The required tool hashes
are recorded in `summary.json`. Python 3 and the existing pinned compiler are
sufficient; these commands install or download nothing.

```bash
alignment_inputs=/absolute/path/to/inputs
alignment_logic_receipt=/absolute/path/to/fresh-core-depth2/receipt.json
alignment_supervisor=/absolute/path/to/verification/core/verify.py
alignment_work=/absolute/path/to/new/alignment-work
mkdir -p "$alignment_work"

python3 -B stage_source.py \
  --original-source "$alignment_inputs/source" \
  --output "$alignment_work/source" \
  --receipt "$alignment_work/staging.json"

python3 -B verify.py \
  --input-bundle "$alignment_inputs" \
  --source-root "$alignment_work/source" \
  --resource-helper "$alignment_supervisor" \
  --logic-receipt "$alignment_logic_receipt" \
  --work-dir "$alignment_work/positive"

python3 -B verify_negative.py \
  --input-bundle "$alignment_inputs" \
  --resource-helper "$alignment_supervisor" \
  --logic-receipt "$alignment_logic_receipt" \
  --work-dir "$alignment_work/negative" \
  --output "$alignment_work/negative.assessment.json"

python3 -B test_prepared_reuse.py -v
```

Each source/output directory must be new. The positive reproduction prepares a
fresh interface at type depth 128 and contracts at depth 2, checks the selected
theorem at depth 2, and checks typing at depth 128. Compiler threads are fixed
at one. The supported smaller proof depth does not lower the typing step.

Allow at least 4 GiB of free work-filesystem space for a full fresh positive run
and its generated artifacts. The runner enforces an 8 GiB virtual-address limit
and samples the compiler's RSS against a 4 GiB threshold. It also monitors
1 GiB host-memory and filesystem-free floors. This is sampled software RSS
supervision, not a hard RSS/cgroup cap. A resource stop cannot count as success.
Each step has a configurable timeout, 480 seconds by default.

For a proof-map-only iteration, `--prepared-receipt` may point to an earlier
completed attempt with successful interface and contracts steps. The complete
earlier attempt may have a failed theorem. The runner validates the exact
successful preparation commands, logs, final measurements, source/tool/logic
bindings and six artifact hashes; it never turns the failed theorem into
evidence. Reuse requires the original recorded paths and a filesystem that
supports hardlinks between the artifact directory and the new work directory.
Otherwise use fresh preparation. Do not edit serialized artifacts to relocate
their recorded source paths.

In both fresh and reuse modes, the theorem receives a clean directory containing
only the six verified artifact files. An old sibling `core.contracts.cache`
is not imported. Exact directory membership, regular-file status and artifact
bytes are checked before/after the proof steps and before success. Every theorem
attempt uses a new output cache.

`verify_negative.py --assess-only RAW_RECEIPT --output NEW_ASSESSMENT` checks an
existing negative receipt without starting a proof. That mode was exercised
against the recorded real negative run. The portable source stager was checked
against the complete core-tree fingerprints of the accepted positive run. The
new negative reproduction wrapper was not itself used to launch an additional
compiler run; the real control used the same frozen verifier with an isolated
source/metadata package.

## Evidence and earlier diagnostics

The accepted positive receipt has SHA-256
`d55f0f4628b26f74b2b6f31cb63c485dba5a8d69467270ff5de94f156fdc286c`.
The negative raw receipt has SHA-256
`b0b53c56ba0ec1aed178a62994de7745e9f7c9196af0ec43c8a7a83d981b61ec`.
`summary.json` contains the exact theorem/typing hashes, sizes and measurements.
The stage metadata and frozen-input hash file in this package are historical
checker inputs; their staging status is not the final proof verdict.

Private evidence preserves commands, logs, measurements, source snapshots,
receipts and the accepted proof objects. Large completed outputs and caches
were compressed, fully read back and compared with their hashes before their
generated originals were removed. Archive manifests and preservation receipts
record how to restore the original artifact names. The original positive source
and execution receipts were retained unchanged.

The initial attempt lacked some upstream callee proof entries. A second attempt
was interrupted after finding the unbound sibling-cache reuse issue. Two later
attempts reported proof-module header/dependency errors. None of those attempts
is counted as accepted evidence. The final positive attempt used the corrected
map and a clean six-artifact prefix.

## Composition boundary and remaining work

This closes a real panic-contract boundary for `aligned_run`: its existing
`align_of::<U>()` contract supplies `IsAlignment`, whose exponent and equality
give the power-of-two witness required here. The surrounding caller still needs
its own checked arithmetic/ownership proof. This result does not establish
`aligned_run`, `align_to`, `align_to_mut`, offset minimality, cross-type byte
initialization or aliasing safety.

It also does not establish all of core, compiler correctness, the native
backend, FFI/libc/Linux semantics, or deployed machine-code behavior. The
compiler/checker, supplied logic, source-level semantics and ordinary execution
environment remain part of the trust boundary. The runner and receipts provide
before/after observations; they are not authenticated immutable execution
snapshots. No native build is claimed for this contract-only change.
