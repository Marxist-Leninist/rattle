# Signal and scheduler wakeup proof for the child-process monitor

This source check follows a process-directed SIGTERM or SIGKILL through selected
Linux queue, thread-selection and scheduler functions. It covers 23 unmodified
function bodies across 763 source lines, counting comments and blank lines.
The figure counts extracted source spans. Each theorem applies only to the
paths and contracts exercised by the harness.

## Reproduction

Use Python 3.10+, GCC and CBMC 6.11.0 on x86-64. Supply the upstream
[Linux v6.8 tree](https://github.com/torvalds/linux/tree/e8f897f4afef0031fe618a8e94127a0934896aba)
and the Ubuntu 6.8.0-107 header tree. The output directory must be fresh.
The required source files and their full SHA-256 digests appear in
[check.py](check.py). Running the check requires no special privileges.

    python3 check.py --linux /path/to/linux-v6.8 \
        --headers /usr/src/linux-headers-6.8.0-107 --out /tmp/child-wakeup-run

The checker fingerprints the complete source inputs, extracts the named
functions by unique signatures, and combines them with [model.h](model.h)
and [entry.c](entry.c) inside a temporary directory. It rechecks its inputs
and the verifier before writing the receipt. The receipt includes the input
digests, line spans, generated unit digest, log digests and the expected
failing assertion of every mutation. The run uses an unwind bound of four
with unwinding assertions. A bound overrun fails the positive run.

## Recorded result

| Entry point | Property instances | Reached cover goals |
| --- | ---: | ---: |
| interleaving | 645 | 8 |
| pending_bits | 104 | 4 |
| queue_cases | 492 | 4 |
| saved_state | 29 | 3 |
| two_threads | 506 | 5 |
| publication_order | 591 | 3 |
| Total | 2,367 | 27 |

All six positive runs passed and all 27 selected goals were reached. The
property totals include automatically generated memory, pointer, arithmetic
and unwind checks alongside the harness assertions. Shared code contributes
instances to several runs. Coverage goals demonstrate feasible examples and
do not measure the percentage of kernel code proved.

Each of nine negative runs required CBMC exit code 10, a failed verification
verdict and the intended witness. Removing either of the two publication
barriers permitted a double miss in the visibility model. The remaining
faults disabled alternate-thread selection, slept past a pending signal,
dropped a remote wake, omitted the shared pending bit, accepted an incorrect
killable-sleep condition, requeued a duplicate, or lost saved-state clearing.

## Checked statements and limits

* The pending-bit check quantifies over arbitrary 64-bit private, shared and
  blocked signal bitsets, job-control bits, thread flags, and a 32-bit
  scheduler state. It checks pending recomputation, notification behavior and
  the distinction between interruptible and killable waits.
* The one-target model admits four sender arrival points. They occur before
  wait preparation, between its test and the sleep-state store, immediately
  before the scheduling step, and immediately after it. The checks include
  queue allocation failure, a fatal group exit, wakeup from an already
  deactivated state and the valid case of a nonfatal signal leaving a
  killable task asleep. The queue harness adds duplicate, blocked, ignored
  and exiting cases. The saved-state check allows arbitrary state masks.
* The two-thread check covers an on-CPU leader and a preempted sibling in a
  shared group. It tests selection of a different eligible thread, all
  threads blocked for SIGTERM, and fatal fan-out to both members.
* The publication test assigns distinct visibility ranks to the two stores
  and the two relevant loads. A local full barrier requires its publication
  to be visible before its load. The scheduler and sender projections invoke
  the extracted code, and the check forbids both observations missing the
  other's publication. The projections share event ranks and reset the
  target for the second observation. They do not simulate arbitrary
  instruction-by-instruction interleavings or prove the Linux memory model.

Six inline bodies come from the installed Ubuntu scheduler/signal header.
Seventeen bodies come from upstream v6.8, comprising seven signal functions,
nine core scheduler functions including __schedule and try_to_wake_up,
and prepare_to_wait_event. The version pairing is explicit. It establishes
no equivalence between upstream source and a distribution image.

The model fixes a single logical runqueue, an idle fallback, a direct SMP
wakeup path, non-RT preemption settings, no migration or remote wake list,
and a maximum of two group members. The harness models lower-level queue
operations, locks and memory barriers with contracts. It assumes group
ownership, the signal disposition, acceptance by prepare_signal, and stable
task storage. It checks signal posting and wakeup decisions through the
modelled scheduling step. Handler execution, parent reaping, wall-clock
progress, fair task selection, the full scheduling policy, unconstrained weak
memory, and execution of the deployed kernel remain outside these statements.
