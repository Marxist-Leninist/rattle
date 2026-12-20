# Child-process verification update, 20 December 2026

The checked default monitor retains `--unproved`. No complete core, compiler,
kernel or hosted program verdict has been issued. The accepted results below
have different targets and premises. The new checks run separately from
the default build admission script.

## Selected core theorem

The [six-file change](https://github.com/Marxist-Leninist/rattle/commit/f44b3a0dd5916b7a33105d8ec313953c81f86462)
adds a zero-safe Euclidean loop to the real core function
`slice::disjoint::unproved::greatest_divisor`. Its theorem states the exact
greatest common divisor on every pair of usize inputs. Rattle accepted the
theorem and the required typing check. The [replay](core/gcd/README.md)
regenerates interfaces and contracts at their current paths. The compiler
uses `--only` with the required callees, 35 by-hand laws, five parametricity
witnesses and 29 proof entries. It uses no added axiom, trial mode, slicing
or module exclusion.

The replay took 66.133 s for the theorem and 1.947 s for typing. Peak child
RSS in the theorem step was 3,241,480,192 bytes. Peak sampled virtual memory
was 8,125,472,768 bytes under the 8,589,934,592-byte cap. The 4 GiB sampled
RSS trigger and 1 GiB host and disk floors remained active. See the
[four-stage receipt](core/gcd/summary.json). These measurements apply only
to the selected job. The [strict runner](core/README.md) still requires
all 641 proof files and prohibits selection. The full run has no successful
theorem or typing artifact. Slice alignment, other ownership-sensitive memory
operations and dynamic type identity still need proofs. The separate selected
hidden-address result below does not establish complete hidden-object handling.
The separate patch branch isolates its changed source from the original
monitor's pinned core inputs.

## Actual core hidden-address function

The [selected ownership proof](core/hidden/README.md) checks the unchanged real
`object::unproved::address_of_hidden` body, including its `NonNull::as_ptr` callee
and the mandatory core laws. Its theorem and required typing check passed
under the same 8 GiB address-space cap, 4 GiB sampled RSS threshold and 1 GiB
host/disk floors. The theorem used 3,254,972,416 bytes of peak child RSS and
67.394 seconds; typing used 753,823,744 bytes and 2.114 seconds.

The existing contract establishes safety, totality and ownership obligations.
It has no public return-address equality clause. The accepted focused proof
map has 30 files and selects the actual function with its required callees.
Removing the ownership-derived representation rewrite was rejected by the
checker as expected, without a resource stop. The [separate core candidate](https://github.com/Marxist-Leninist/rattle/commit/9b66fdb877f1eab441ff5a31724721341ee6ba2b)
adds the exact proof to the canonical core root. That complete root has not
yet been replayed, and no whole-core result is inferred from the selection.

## Actual core pointer alignment methods

Both actual `align_offset` methods, on `*const T` and `*mut T`, passed the
[selected theorem and typing check](core_alignment/README.md) with the stronger
panic condition `panics_only_if { ¬ specs.unsigned.IsPowerOfTwo align }`.
The executable body, signature and requirements are unchanged. This excludes
a panic for power-of-two alignment in the checked source model. The returned offset has no functional postcondition here. The accepted
theorem also checks inherited conditional totality under fair scheduling,
with the model's panic-report/resource/layout qualifications. The
[scope clarification](core_alignment/TOTALITY.md) changes no proof artifact.

The theorem took 69.697 seconds and 3,362,652,160 bytes of peak child RSS;
typing took 2.841 seconds. The 8 GiB address-space cap, 4 GiB sampled RSS
threshold and 1 GiB host/disk floors remained active. The selected check keeps
required callees and mandatory laws, with no new axiom or weakened precondition.
A fresh false unconditional no-panic contract was rejected normally at both
actual methods' expected abort-permission goals. The 11 preparation-reuse
regressions are a separate engineering suite, not additional core proof results.

The [one-line contract candidate](https://github.com/Marxist-Leninist/rattle/commit/98d5678c7102772f50455a6fce5116865a45cbd4)
composes the source change with the isolated GCD and hidden-address branch.
The accepted alignment execution used its recorded earlier GCD-plus-alignment
snapshot. The later complete merged core root has not been replayed. This
result does not establish the surrounding `aligned_run`, `align_to` or
`align_to_mut` callers, complete core, compiler correctness or a native verdict.
The [summary](core_alignment/summary.json) binds the exact accepted source,
theorem, typing, negative-control and runner receipts.

## Actual internal aligned-run caller

The actual `slice::disjoint::unproved::aligned_run` now passed its
[selected theorem and typing check](core/aligned_run/README.md). Its existing
contract inherits core's totality: safe ownership use, no panic, and termination
under the model's no-starvation and resource/layout qualifications. It has no
explicit functional postcondition describing its returned interval. The outer
unsafe `align_to` and `align_to_mut` conversions remain unproved.

The new private `element_size` helper proves the existing slice-storage bound
from actual ownership and the same sizing intrinsic. The caller retains sizes
in locals with the original zero-size and length guards and their order.
No new input requirement, axiom, exclusion or callee shortcut was added.
The theorem took 70.236 seconds at 3,367,591,936 bytes peak child RSS; typing
took 2.829 seconds under the existing 8 GiB AS / 4 GiB sampled RSS guards.
A fresh count-times-four mutation was rejected normally at the expected
multiplication-overflow goal. Its fresh interface/contracts passed and no
resource or input-binding stop was counted as the semantic control.

The [incremental six-file candidate](https://github.com/Marxist-Leninist/rattle/commit/13555adbfc3b2d2abc8e0dc38a574a3a067ba5a1)
preserves the separate GCD, hidden-address and alignment changes. Its body and
new leaf proof files match the selected accepted execution. The complete
canonical map with all root exports has not been replayed, so this does not
establish complete core or a native verdict. The [summary](core/aligned_run/summary.json)
records the exact source, proof objects, mutation, commands and measurements.

## Complete-core memory comparison and composition work

The [matched compiler experiment](compiler_memory_ab/README.md) rebuilt the
baseline and buffer-lifetime candidate from one source parent, using the same
seed and checked common native image. Both passed the same positive helper
theorem/typing and seven semantic negative controls. Both complete-core theorem
attempts supplied all 641 pinned proof mappings without selection or exclusions.
Both stopped at the 4 GiB sampled process-group RSS budget under an 8 GiB
per-process address-space cap. Neither reached complete-core typing.

The stopped runs lasted 102.771 and 106.696 seconds. Those are times to a
resource stop, not proof completion. Equal stopped RSS peaks do not measure
equal memory requirements for successful completion. This experiment establishes
neither a complete-core result nor a memory improvement. The [recorded results](compiler_memory_ab/RESULTS.md)
and durable compiler/evidence release retain the exact comparison.

The [same-crate composition review](core/composition/README.md) identifies the
existing logical partition combinators and the missing frontend assembly path.
It requires one exact shared crate description, every required body/ownership/law
obligation, complete coverage and dependency closure, followed by final typing
and record checks. Separate selected theorem successes cannot currently be
summed into a complete-core certificate. This was a read-only source audit,
with no new theorem or memory bound. The supported depth-2 proof and depth-128
typing configuration does not remove any of those required checks.

## Complete accounting loop

The [ordered interval loop](accounting/FOLD.md) now has an accepted full helper
crate theorem and typing check. For every finite slice of u64 endpoint pairs it
returns `Some` of the independent point-set union cardinality exactly when each
interval is valid and its starts are nondecreasing, and returns `None` otherwise.
There is no input precondition. The proof covers iteration, overflow avoidance
and termination using the existing core contracts. Full core and compiler
correctness remain assumptions. All five deliberate source mutations reject.

The [native command](accounting/fold-native.summary.json) calls this loop.
It passed 1,128 direct union queries, including 1,111 exhaustive short sequences,
and all 64 existing consumer controls. Its [SG installation](accounting/fold-installed.json)
passed the same checks before and after replacement. The installed accounting
binary is bound by hash. The native build still uses `--unproved`. The selected
monitor and kernel counts below are unchanged, and their historical receipts
retain their original source and binary bindings.

## Exact range inventory

The [Rattle accounting rules](accounting/README.md) and
[replayed counts](accounting/counts.json) use half-open byte ranges, one
coordinate system at a time. The percentages measure selected ranges.

| Selection | Distinct units | Reference | Share |
| --- | ---: | ---: | ---: |
| C bridge wait, release and stop | 424 bytes | 1,076 bytes in four C exports | 39.4052% |
| Default monitor, all selected C and adapter-related ranges | 1,223 bytes | 306,369 bytes of executable PROGBITS | 0.399192% |
| Linux v6.8 C sources | 945 lines | 23,576 lines in six files | 4.00831% |
| Ubuntu 107 header sources | 41 lines | 3,224 lines across four headers | 1.27171% |
| Versioned source inventory | 986 lines | 26,800 lines in ten distinct files | 3.67910% |

The old C validator supplied 147 wait bytes and 14 release bytes. A new
[block checker](accounting/stop.py) supplies 263 stop bytes under its own
memory and foreign-call assumptions. Spawn's compiled body remains open.
The 799 wrapper, adapter and import bytes overlap all 18 selected MOVSXD
bytes and have zero overlap with those 424 C bytes. The duplicate correction
is 18. The independent [manifest replay](accounting/monitor.crosscheck.json)
reproduced both counts. Neither a path witness nor a union of selections
establishes every semantic property at its selected positions.

The [wakeup and signal review](kernel/extended/README.md) checked preserved
source spans, receipts, logs and artifacts. The original ten bodies and
23 further bodies have disjoint spans. The bounds include comments and blanks.
The wakeup model has one runqueue, at most two group members and assumptions
about queues, barriers and locks. The separate signal-decision proof is a
Boolean/order abstraction using an upstream sliced core profile. Replay of
that historical proof requires the original revision's lifecycle verifier,
as the strict runner in this tree has a different interface. These models do
not establish arbitrary scheduling, SMP concurrency, IRQ behavior or delivery.

## Comparing a live kernel with its image

Two [samples](accounting/evidence/window.json) within a 6.979431423-second
observation window matched on all 68 captured bytes while bracketing
one check. The disk model selected 68 offsets. The runtime model selected
44, all within that disk selection after symbol-relative normalization.
Of the 44 shared offsets, 35 held equal byte values and nine differed.
The other 24 offsets occurred only in the disk selection. Each
representation keeps its own evidence against the same 23,068,672-byte
reference section. There are 68 projected positions across both. The
on-demand policy avoids permanent kernel changes. A change followed by
restoration can escape both observations.

## Execution, libraries and progress

* [Upstream AnTT execution](native_execution/README.md) adds 15 accepted
  propositions through instruction dispatch and a profiled post-fetch
  transition. The entry profile includes a working RIP already advanced
  by three, long mode, and disabled CET, trapping and breakpoints. Fetch,
  commit and complete machine execution remain open.
  The [parallel post-fetch work](native_antt/post_fetch/README.md)
  uses a different version of the WaitExecution dependency and a different
  entry premise. Give each check a fresh cache and keep their bindings
  separate. The six MOVSXD sites still contribute only 18 selected bytes.
* [Frame checks](accounting/evidence/frames.json) discharge adapter conditions
  for four calls and strengthen C wait and release with a symbolic preserved
  caller byte. They require the corresponding rule from external calls.
* [glibc checks](libc/README.md) validate the pinned errno accessor, waitpid
  tail transfer, single-threaded wait4 path and their selected composition.
  The single-thread premise was not observed at a running call site. The
  cancellation branch and kernel syscall implementation remain open.
* [Retry theorem](retry/README.md) gives an exact decreasing count even for
  uninterrupted sequences of EINTR returns. The optional
  [bounded build](bounded/README.md) permits 64 attempts per observation
  and separately per stop phase. No attempt is guaranteed to return.
  [Installation evidence](bounded/installed.json) records SG success,
  normal failure and deadline exits before and after installation. The
  default executable stayed unchanged. The default executable's machine
  evidence is specific to that binary.

## Regression index

The [new ledger replay](accounting/fold.regression.json) and the earlier
[regression receipt](accounting/regression.json) each passed 79 out of 79 methods
across the same seven suites. The new replay is bound to the new accounting binary. Each method is counted once. A failed first run exposed a race
between signal delivery and observing process exit. The test now waits at
most one second for disappearance or zombie state and separately rejects a
live control. The 20 repeat passes of the original scenario are excluded
from the index. No resource safeguard was removed. The test runner accepts
`--ledger`, `--elf`, `--solver`, `--libc-inputs` and a new `--out` directory.
See [composition requirements](COMPOSITION.md) for the outstanding end-to-end work.
