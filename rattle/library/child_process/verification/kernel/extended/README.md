# Existing wakeup and signal evidence: integration review

This directory contains a read-only import from commit
`f1084b80e92a5bed170aa6c44e8163d97048a482`. The 15 original source and
sanitized receipt files are under `source/`. No Git checkout was changed and
no CBMC or Rattle proof was rerun for this review.

## What was verified

The selected Linux and Ubuntu-header inputs in the preserved wakeup evidence
archive were hashed, and the public checker was used only to reconstruct its
C translation unit. All 23 extracted bodies and their line spans match the
published receipt; the reconstructed unit matches its recorded digest.
All 21 positive, cover and mutation logs match their recorded hashes. Their
diagnostics contain the recorded six positive totals, all 27 reached goals,
and all nine intended mutation-failure witnesses.

The separate signal-model raw receipt matches the public summary's receipt
hash. Its seven logs, four proof-source/runner inputs and executable match.
The original theorem and typing artifacts were also found in the prior local
workspace, independently hash-checked against the receipt, and copied into
`private/signal-model-proof-artifacts/`. This closes an omission in the
earlier compact evidence archive, which contained their hashes but not those
two files.

The signal model's actual prerequisite profile is **upstream, sliced,
max-type-depth 2**, with these four excluded modules:
`any-outline-unproved`, `mem-unproved`, `object-unproved`,
`slice-disjoint-unproved`. It is a checked closed Boolean/order model under
that profile, not a full-core or native monitor theorem. The static comparison
with the Linux inline functions covers 32 Boolean tuples and six strict
orders. It supplies no additional Linux source-span numerator.

## Coverage inventory

The wakeup selection adds 23 disjoint source-body spans, totaling 763 lines.
Seventeen bodies / 722 lines come from upstream Linux v6.8. Six bodies /
41 lines come from the SHA-pinned Ubuntu 6.8.0-107 headers. Counts include
comments and blank lines and describe selected extracted spans, not complete
path coverage of every function.

| Source file | Function | Inclusive source lines |
| --- | --- | --- |
| Ubuntu `include/linux/sched/signal.h` | `task_sigpending` | 379–382 |
| Ubuntu `include/linux/sched/signal.h` | `signal_pending` | 384–394 |
| Ubuntu `include/linux/sched/signal.h` | `__fatal_signal_pending` | 396–399 |
| Ubuntu `include/linux/sched/signal.h` | `fatal_signal_pending` | 401–404 |
| Ubuntu `include/linux/sched/signal.h` | `signal_pending_state` | 406–414 |
| Ubuntu `include/linux/sched/signal.h` | `signal_wake_up` | 441–449 |
| upstream `kernel/sched/core.c` | `__task_state_match` | 2254–2264 |
| upstream `kernel/sched/core.c` | `ttwu_state_match` | 4070–4100 |
| upstream `kernel/sched/core.c` | `ttwu_do_wakeup` | 3768–3772 |
| upstream `kernel/sched/core.c` | `ttwu_do_activate` | 3774–3825 |
| upstream `kernel/sched/core.c` | `ttwu_runnable` | 3852–3874 |
| upstream `kernel/sched/core.c` | `ttwu_queue` | 4038–4050 |
| upstream `kernel/sched/core.c` | `try_to_wake_up` | 4222–4376 |
| upstream `kernel/sched/core.c` | `wake_up_state` | 4505–4508 |
| upstream `kernel/sched/core.c` | `__schedule` | 6607–6733 |
| upstream `kernel/signal.c` | `has_pending_signals` | 128–152 |
| upstream `kernel/signal.c` | `recalc_sigpending_tsk` | 156–172 |
| upstream `kernel/signal.c` | `signal_wake_up_state` | 759–774 |
| upstream `kernel/signal.c` | `wants_signal` | 977–992 |
| upstream `kernel/signal.c` | `complete_signal` | 994–1066 |
| upstream `kernel/signal.c` | `legacy_queue` | 1068–1071 |
| upstream `kernel/signal.c` | `__send_signal_locked` | 1073–1188 |
| upstream `kernel/sched/wait.c` | `prepare_to_wait_event` | 270–303 |

There is no overlap with the previous `kernel/source` selection of 10 bodies /
223 lines. The source inventory union is therefore **33 selected bodies /
986 lines**, separated as **27 upstream bodies / 945 lines** and **six Ubuntu
header bodies / 41 lines**. The exact previous and added spans, their hashes
and version identities are in `review.json`.

This inventory cannot be added to native instruction-byte counts. A source
span and a native instruction are different representations, and neither
sum measures the percentage of the whole kernel's behavior proved.

## Limits retained for integration

The wakeup harness fixes one logical runqueue, an idle fallback, a direct SMP
wakeup path, non-RT preemption settings, no migration or remote wake list, and
at most two group members. Lower-level queues, locks and barriers have model
contracts. Signal ownership, disposition, acceptance and stable task storage
are assumptions. Publication ranks describe a constrained visibility order;
they do not prove the Linux memory model or arbitrary processor interleavings.

The checked paths include posting, pending-bit decisions, selected thread
selection, wakeup and a modeled scheduling step. They do not establish handler
execution, parent reaping, fairness, wall-clock progress, the complete
scheduler policy, or execution of the deployed kernel image. The header/
upstream version pairing is explicit and has no distribution-image
equivalence theorem.

The Rattle signal model manually abstracts consistent Boolean reads and four
ordered event ranks. Its baseline verdict is only for that closed model.
Integration must retain `linux_kernel_proved: false` and
`hosted_monitor_proved: false`.

## Reproducibility and private material

The signal run needs the original lifecycle verifier from
[the source revision](https://github.com/Marxist-Leninist/rattle/tree/f1084b80e92a5bed170aa6c44e8163d97048a482/rattle/library/child_process/verification).
That historical profile uses four exclusions and slicing. This checkout
keeps the strict verifier separate. The original `source/wakeup/README.md` and `source/signal_model/README.md`
provide the original replay commands. `review.json` records this lightweight
hash/scope review separately from those historical proof runs.

The separate private evidence package retains original raw archives, logs, full source
inputs and the recovered theorem/typing artifacts. Those receipts contain old
operational paths and should remain private. The original 15-file import and
`review.json` are suitable inputs to a separately reviewed integration.
