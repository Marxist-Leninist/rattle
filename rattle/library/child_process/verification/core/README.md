# Complete core theorem with fresh local dependencies

`prepare.py` checks fresh core interfaces and contracts at the current source
paths. `verify.py` then attempts core's complete theorem and its mandatory typing
step. Neither command excludes modules, slices the crate, limits proof selection,
adds axioms, or disables source provenance tracking.

The preparation receipt has the distinct scope
`fresh_core_interface_and_contracts_given_receipt_bound_checked_logic`. It is not
a lifecycle helper receipt and does not claim that core's theorem passed. The
full verifier accepts it through `--prepared-receipt`; the existing
`--reuse-receipt` route remains available for matching lifecycle-bound artifacts.

## Depth settings

The prepared route defaults to these settings. To reproduce the separate
depth-128 diagnostic profile, pass `--prepared-depth 128` to **both**
`prepare.py` and `verify.py` with fresh work directories and a prepared
receipt. This changes the minimum type depth for contracts and theorem
together. It leaves the search depth, interface and typing depth unchanged.
The verifier rejects a mismatch between the request, configuration and commands.
The default profile covers a broader range of runtime depths.


| Step | `--max-type-depth` | `--search-depth` |
| --- | ---: | ---: |
| Fresh interface and codegen interface | 128 | 128 |
| Fresh contracts | 2 | 128 |
| Complete theorem | 2 | 128 |
| Complete typing | 128 | 128 |

Depth 2 is a minimum requirement of the checked theorem, not a restriction to
programs that run at depth 2. The pinned source states and implements that
distinction:

- `compiler/proving/prover/src/theorem.rt` stores `type_depth` as the least
  `max_type_depth` of the programs the theorem describes. `check_theorem` states
  that its programs have at least this depth.
- `logic/descriptions/src/Crate.antt`, `CrateIsProved.holds`, quantifies the
  program setting. `logic/descriptions/src/Use.antt` interprets
  `type_depth depth` as `depth <= setting.declarations.limits.max_type_depth`.
- `logic/sep/src/Statements/Known.antt` supplies the associated-type lookup
  extension lemmas for the lower known depth and the actual setting's depth.
- `bazel/proofs.bzl` applies `needs_type_depth` only to contracts and theorem.
  Core's `BUILD.bazel` sets `needs_type_depth = 2`. This runner adopts that depth
  convention and checks the entire crate, including the module omitted by
  the default profile.
- Typing remains at 128. The compiler records the typing configuration and
  requires compatible configuration when composing a program. A fixed
  low-depth runtime configuration alone would provide a weaker statement;
  that is not the route used here.

This branch checks all modules in the full profile. The default profile
excludes only `slice-disjoint-unproved`. The full runner includes the raw
slice wrappers and imports `core/strict/RawAlignment.antt` in a staged copy
of the proof root. It checks the split bounds and leaves the two generic
middle-view ownership obligations to the prover. Both the strict overlay
and the generated header participate in input checks. Existing receipts
from the earlier four-directory convention must be regenerated. The saved
`attempts.summary.json` describes the historical base revision it names.
The preparation route uses the depth settings above. When reusing a
lifecycle receipt directly, the runner inherits its contract limits.

## Invocation

Use absolute paths at which the files will remain throughout verification.
Existing core contracts track their original source paths internally; bytewise
relocation alone does not update those paths. This preparation route regenerates
the artifacts through the compiler without editing serialized contracts.

```sh
python -B prepare.py \
  --compiler /path/to/compiler \
  --source /path/to/source \
  --checked-logic /path/to/checked_logic \
  --reuse-receipt /path/to/successful-lifecycle-receipt.json \
  --input-helper /path/to/unchanged/rattle_lifecycle/verify.py \
  --work-dir /path/to/new-preparation \
  --resource-backend rlimit-as

python -B verify.py \
  --compiler /path/to/compiler \
  --source /path/to/source \
  --checked-logic /path/to/checked_logic \
  --core-artifacts /path/to/new-preparation/core \
  --prepared-receipt /path/to/new-preparation/receipt.json \
  --input-helper /path/to/unchanged/rattle_lifecycle/verify.py \
  --work-dir /path/to/new-complete-core-attempt \
  --resource-backend rlimit-as-supervised
```

Only the checked logic is reused during preparation. Its compiler, logic
manifest, and complete cache fingerprint must match a successful provenance
receipt. The restored core source trees must also match that receipt. Preparation
requires at least 2 GiB of free disk before starting. Both commands require new
output directories and retain commands, compiler logs, resource measurements,
hashes, failures, and success conditions in their own receipts.

## Resource protection and provenance

The default `systemd` backend requires a real cgroup with `MemoryMax=5G` and
`MemorySwapMax=0`. The explicit portable `rlimit-as` backend sets and reads back
an 8 GiB soft and hard virtual-address limit inherited by the compiler. The
`rlimit-as-supervised` backend instead uses a real 16 GiB virtual-address limit
and sampled software supervision. It samples the direct compiler's RSS, host
`MemAvailable`, and available work disk every 0.05 seconds. It stops its compiler
group when sampled RSS reaches 7.5 GiB, available host memory falls below 1 GiB,
or available work disk falls below 1 GiB. Sampling errors also stop the compiler.
Scheduling can delay a sample; this is not a hard RSS or cgroup cap. The final
peak-RSS measurement also prevents a passing step if the threshold was crossed
between samples.

The supervised worker owns a separate compiler process group. Orderly stops and
normal completion retain the leader's PID with `waitid(WNOWAIT)`, signal the
group, kill remaining members, and then reap the leader. This covers descendants
that remain in the owned group even when they ignore `SIGTERM`. Linux
`PR_SET_PDEATHSIG(SIGKILL)`, read back before exec, also kills the direct compiler
if its worker dies unexpectedly. The parent-PID check closes the
death-before-registration race. The driver establishes the same death signal
on the worker using the expected driver PID captured before spawning it.
This is a direct parent/child chain: PDEATHSIG is not inherited across fork and
does not guarantee descendant cleanup if the worker is killed before orderly
group cleanup. It is not kernel containment of arbitrary descendants or
processes that create a new session.

Portable backends do not claim a cgroup, aggregate process-tree limit, or hard
RSS limit. Atomic live checkpoints support inspection while running. A live
checkpoint alone never establishes success, even if it is labelled completed.
Proof acceptance still requires final metrics and successful worker and compiler
exits, together with the other verification checks.
Compiler work is serial and runs at nice 10 or a lower scheduling priority.
The receipt records actual Linux `RUSAGE_CHILDREN` peak RSS and child return
codes. A resource failure is a failed attempt, not proof evidence.

Sources, compiler, scripts, source manifests, reused caches, receipts, generated
commands, and already generated dependencies are checked before and after use.
The complete proof file mapping is reenumerated and checked. These are
before/after byte observations, not an immutable execution snapshot; a transient
change restored between observations is outside that guarantee. Receipts are
local provenance records, not cryptographic certificates issued by a trusted
third party.

There is no filesystem quota. The supervised backend observes a disk floor;
the other backends require external disk monitoring. Proof caches can exceed
final artifact sizes. The SG attempt stopped after consuming available ordinary
root filesystem space, without a theorem verdict. An 8 GiB portable attempt
later stopped on virtual-address exhaustion at about 4.86 GB peak RSS, motivating
the explicitly supervised backend.

## Verdict scope and regression tests

Only a successful complete theorem followed by successful typing, with stable
inputs and matching output hashes, sets `full_core_proved` to true. Even that
result is about the core MIR and upstream contracts under the Rattle semantics
and trusted proof machinery. It is not a proof of the source parser, bootstrap
compiler, emitted native machine code, process FFI, libc, Linux scheduler,
signals, concurrency implementation, or deployed kernel.

`test_verify.py` contains twenty regression methods for command admission,
dependency receipts, and resource handling, including a real child process that
observes its inherited `RLIMIT_AS`, threshold termination without affecting an
unrelated group, nested timeout cleanup, a TERM-resistant descendant, real
worker and driver `SIGKILL`, and the parent-race check. Synthetic receipt tests
are runner regression evidence, not additional core proof obligations.
