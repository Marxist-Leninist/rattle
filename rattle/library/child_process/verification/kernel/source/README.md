# Source-level check of Linux v6.8 pidfd routing and wait cleanup

[check.py](check.py) runs CBMC on ten unchanged function bodies from upstream
[Linux v6.8](https://github.com/torvalds/linux/tree/e8f897f4afef0031fe618a8e94127a0934896aba).
The Linux sources stay outside this repository. A SHA-256 check on each
complete input file precedes extraction. A different revision requires a
review of the harness.

Use Python 3.10 or later, GCC and CBMC 6.11.0 on PATH. From this directory
run `python3 check.py --linux /path/to/linux-6.8` for a local checkout.
Alternatively, `python3 check.py --fetch` reads four pinned source files from
kernel.googlesource.com into memory. Add `--output /path/to/evidence` to retain
generated translation units, complete CBMC logs and `summary.json`; otherwise
they live in a temporary directory. The summary records source-file hashes,
exact extracted ranges and hashes, harness hashes, per-query results and
the proof boundary.

## Checked source and paths

| Pinned source | Function | Inclusive source range | Range lines |
| --- | --- | --- | ---: |
| kernel/fork.c | pidfd_pid | 1988–1994 | 7 |
| kernel/fork.c | __pidfd_prepare | 2129–2150 | 22 |
| kernel/fork.c | pidfd_prepare | 2178–2184 | 7 |
| kernel/pid.c | pidfd_create | 598–609 | 12 |
| kernel/pid.c | pidfd_open | 627–646 | 20 |
| kernel/pid.c | pidfd_get_pid | 527–544 | 18 |
| kernel/exit.c | kernel_waitid_prepare | 1637–1695 | 59 |
| kernel/exit.c | kernel_waitid | 1697–1713 | 17 |
| kernel/signal.c | pidfd_to_pid | 3853–3862 | 10 |
| kernel/signal.c | pidfd_send_signal | 3882–3932 | 51 |

These are 223 lines within ten extraction ranges in four pinned input files
containing 11,084 lines. Range size includes declarations, comments and blank
lines. It measures source selection, not complete behavioral proof coverage
of those functions or a percentage of the Linux kernel.

The `main` entry in [entry.c](entry.c) uses a symbolic positive PID, a
symbolic nonnegative descriptor, signal 9 or 15, and dispatch results from
-4095 through zero. It uses the bridge's zero open/signal flags, null signal
info argument, and WEXITED, WNOHANG and WNOWAIT wait options. It checks that
the installed file, wait call and signal dispatch all refer to the original
process identifier object. A second numeric lookup is forbidden. The model
would return a distinct object for a lookup after installation.

The harness now calls the actual extracted `kernel_waitid` body. That body
calls `kernel_waitid_prepare`, calls the explicitly modelled `do_wait`,
adjusts the nonblocking result when required, and releases the temporary
PID reference. The harness no longer performs the release on its behalf.
For the bridge's fixed wait flags, every returned signed-long `do_wait`
result is preserved and exactly one temporary reference is released.

The separate `wait_contract` entry checks the additional combinations of
caller WNOHANG and descriptor O_NONBLOCK, with null or supplied rusage.
It checks arbitrary signed-long return values, the precise zero-to-EAGAIN
conversion, and early EINVAL returns for unsupported options, no event-kind
options, a negative descriptor and an invalid selector. Early failure makes
no `do_wait` call and releases no unacquired reference. Successful preparation
leaves exactly the installed file's owning PID reference after return.

The main routing check also includes missing PID, missing task, descriptor
exhaustion, file allocation failure, namespace rejection and dispatch.
No actual signal is sent. These are kernel route checks; they do not yet
compose the C bridge's complete control flow with the kernel implementation.

## Recorded run

CBMC 6.11.0 completed both queries with unwinding assertions, pointer/bounds
checks and signed/unsigned/pointer-overflow checks. The selected bodies and
harness contain no loops.

| Query | Properties discharged | Selected outcomes reached |
| --- | ---: | ---: |
| main | 159 / 159 | 10 / 10 |
| wait_contract | 129 / 129 | 12 / 12 |

The queries share function bodies, so their property counts overlap and
must not be reported as 288 unique kernel properties. Coverage witnesses
include descriptor zero, maximum signed-int descriptor, all four early
errors, positive/negative/zero wait returns, both rusage cases, and the
nonblocking result cases.

Eight changes to temporary generated units each failed the intended
assertion: substituted dispatch target, missing wait-reference release,
duplicate release, substituted wait target, missing EAGAIN conversion,
spurious EAGAIN conversion, suppressed preparation error and suppressed
wait result. The pinned source inputs are never modified by these controls.

## Assumptions and unproved boundaries

[model.h](model.h) supplies simplified kernel types, syscall declaration
macros and lower-level operations. The extracted function bodies remain
unchanged, but their surrounding types, macros and callees are modelled.
The proof assumes a stable descriptor-table binding, an initial lookup of
the intended process, faithful file and reference operations, and an
ordinary child pidfd. Error pointers use distinguished sentinel objects.

The `do_wait` contract returns an arbitrary signed long, terminates, and
preserves the PID/flag fields and modelled resource counters. It checks
the caller-supplied identity, type, flags, info/rusage pointers and acquired
reference before returning. Its implementation, child-state observations,
output contents and termination are not proved here.

The checks stop at this explicit `do_wait` contract and the signal-dispatch
call. They do not verify signal delivery, the scheduler, concurrency inside
the kernel, syscall ABI/copyout, an entire distribution build, kernel memory
layout or executable machine code. In particular, upstream v6.8 source
checks are not a proof of Ubuntu 6.8.0-107-generic or any running kernel.
The [protocol check](../) addresses interleavings at the syscall boundary
under separate ownership assumptions.
