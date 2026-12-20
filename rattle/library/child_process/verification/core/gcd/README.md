# Selected actual-core greatest-divisor proof

This candidate gives the existing private core function
`slice::disjoint::unproved::greatest_divisor` a zero-safe Euclidean loop, an exact
greatest-common-divisor contract, and a decreasing termination measure. It adds
no caller precondition. The source remains in core, under core's `#![total]`.

The actual selected-core theorem and typing check have succeeded using fresh
contracts from the patched core source. This is stronger than the earlier
standalone exact-body check: it checks the real core function in its original
namespace and supplies the mandatory core type and ownership laws. It is still
a selected-function result, and does not establish the complete core theorem,
native compiler correctness, or a Linux/process termination theorem.

## Patch contents

`core-gcd.patch` changes six tracked files. It preserves the core source symlink
and edits its canonical tracked target in `third_party/rust/core`. The other
changes add and export the actual loop invariant and proof answers.

The contract is `result ≡ gcd one other` for every pair of `usize` values,
including either argument being zero. The loop checks `other != 0` before
computing a remainder. Its invariant preserves `gcd one other`, and its rank is
the current second argument. The proof uses existing `native.Gcd` and
divisibility lemmas. This is functional verification of the standard Euclidean
algorithm, with no change to its mathematical foundations.

`changed-files.json` records the expected before/after hashes and the canonical
and logical source paths. The patch SHA-256 is
`00de4fa0d3e82c22579ea1ad3e46d228dc20d22abde18ab0e2fddef5c6cda341`.

## Scope of the accepted check

The command selects exactly
`slice-disjoint-unproved-greatest_divisor` using `--only`. It also checks the
callees that the compiler requires. It does not use `--trial`, `--no-callees`,
`--sliced`, `--unproved-module`, `--unproved`, or an additional axiom flag.

Core requires crate-wide type and ownership laws even when checking one
function. The focused proof map therefore includes 35 existing by-hand laws,
the five required parametricity witnesses, and the two explicit GCD proof
answers. The map has 29 files: 16 exact upstream/candidate proof files and
13 focused entry/container files. Container files only declare and export
modules. The GCD invariant is copied exactly from the candidate, with its
original generated-goal type. No proof obligation is replaced by a postulate.

The first minimal attempt failed because it omitted these mandatory laws.
The revised attempt passed the theorem and typing steps. The earlier failed
theorem cache was never reused. Successful fresh interface/contracts outputs
were separately checked and bound before reuse. The final portable-runner
replay then regenerated all four stages from fresh outputs and passed:

| Required stage | Result | Seconds | Peak child RSS, bytes |
| --- | --- | ---: | ---: |
| Core interface, depth 128 | Exit 0 | 1.192 | 176,459,776 |
| Core contracts, depth 2 | Exit 0 | 77.345 | 2,696,372,224 |
| Selected actual-core theorem, depth 2 | Exit 0 | 66.133 | 3,241,480,192 |
| Typing, depth 128 | Exit 0 | 1.947 | 734,928,896 |

The defined pipeline index is **4/4 required stages passed (100%)**. It measures
this fixed verification pipeline; it is not a semantic coverage percentage.
The exact final receipt and output hashes are listed in `summary.json`.

All receipts bind the compiler, source/proof files, logic manifest, checked
logic cache, generated commands, dependency artifacts, and final outputs by
before/after hashes. These observations do not lock the filesystem or prove
the compiler, checker implementation, or input authenticity.

## Reproduction

Use the matching hydrated proof input bundle and the project's existing core
resource helper. The bundle contains `source/`, `checked_logic/`,
`toolchain/compiler`, and `verification/rattle_lifecycle/verify.py`. Supply the
successful distinct core-dependency preparation receipt that binds this logic
cache and original core source. The compiler hash used for the accepted result
is `31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a`.

The environment-variable names below stand for paths chosen by the caller;
none is a machine-specific default.

```sh
python3 prepare_source.py \
  --base-source "$RATTLE_INPUT_BUNDLE/source" \
  --destination "$GCD_CANDIDATE_SOURCE"

python3 -B verify.py \
  --input-bundle "$RATTLE_INPUT_BUNDLE" \
  --source-root "$GCD_CANDIDATE_SOURCE" \
  --resource-helper "$CORE_RESOURCE_HELPER" \
  --logic-receipt "$CORE_PREPARATION_RECEIPT" \
  --work-dir "$GCD_NEW_OUTPUT_DIRECTORY"
```

`prepare_source.py` makes an independent hydrated copy and verifies all six
changes. To apply the reviewable patch to a normal Git worktree instead, use
`git apply core-gcd.patch` from the repository root; the tracked symlink is
preserved by that patch.

The portable verifier creates fresh core interfaces at type depth 128, fresh
contracts at depth 2, the selected theorem at depth 2, and typing at depth 128.
Search depth is 128 throughout. Rattle documents that a theorem at a smaller
type depth also holds at larger depths. The checked logic cache alone is
reused from the successful preparation receipt. Existing theorem directories
are rejected.

The compiler is serial. Each step has an 8 GiB virtual-address-space cap and a
480-second timeout, with sampled stops at 4 GiB compiler RSS, below 1 GiB host
available memory, or below 1 GiB output-filesystem space. Sampling runs at
0.05 seconds and can be delayed by scheduling; this is not a hard RSS or cgroup
limit. Parent-death handling covers the direct worker/compiler chain, and
normal shutdown cleans their owned process groups. No system-wide limit or
shared runtime is changed.

## Integration recommendation

Review this on a separate branch before changing main. The patch changes core
source, contracts, proof modules, and generated artifacts. Existing receipts
that pin the old core source or artifacts must reject those new bytes; their
hashes must not simply be updated by hand. Regenerate the affected dependency
and lifecycle receipts, then repeat the applicable native/build bindings before
publishing a new integrated result.

This check does not remove the outstanding obligations in `align_to`,
`align_to_mut`, `aligned_run`, the unproved memory methods, dynamic type
identity, or trait-object field access. The archived no-exclusion run had
11 diagnostics before this candidate. No new no-exclusion whole-core count is
claimed here. Compiler-wide and whole-system semantic coverage percentages
remain unavailable.
