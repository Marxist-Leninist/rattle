# Source-level check of Linux v6.8 pidfd routing

[check.py](check.py) runs CBMC on nine function bodies from upstream Linux
[v6.8](https://github.com/torvalds/linux/tree/e8f897f4afef0031fe618a8e94127a0934896aba).
The Linux sources stay outside this repository. A SHA-256 check on each
complete input file precedes extraction. A different revision requires
a review of the harness.

Use Python 3.10 or later, GCC and CBMC 6.11.0 on PATH. From this directory
run `python3 check.py --linux /path/to/linux-6.8` for a local checkout.
Alternatively, `python3 check.py --fetch` reads four pinned source files from
kernel.googlesource.com into memory. The generated translation unit lives
in a temporary directory.

## Checked path

* [fork.c](https://github.com/torvalds/linux/blob/v6.8/kernel/fork.c)
  supplies `pidfd_pid`, `__pidfd_prepare` and `pidfd_prepare`.
* [pid.c](https://github.com/torvalds/linux/blob/v6.8/kernel/pid.c)
  supplies pidfd_create, pidfd_open and pidfd_get_pid.
* [exit.c](https://github.com/torvalds/linux/blob/v6.8/kernel/exit.c)
  supplies kernel_waitid_prepare.
* [signal.c](https://github.com/torvalds/linux/blob/v6.8/kernel/signal.c)
  supplies pidfd_to_pid and pidfd_send_signal.

[entry.c](entry.c) uses a symbolic positive PID, a symbolic nonnegative
descriptor, signal 9 or 15, and dispatch results from -4095 through zero.
The bridge passes zero flags to open and signal, a null siginfo argument
and WEXITED, WNOHANG and WNOWAIT to the P_PIDFD wait. The harness checks
that the opened file, prepared wait and signal dispatch all refer to the
original process identifier object. A second numeric lookup is forbidden.
The model would return a distinct object for a lookup after installation.

The check includes missing PID, missing task, descriptor exhaustion, file
allocation failure, namespace rejection and dispatch. It checks modelled
reference and reservation counts, error paths, propagation of the wait
flags and dispatch results. Success leaves one process identifier reference
owned by the installed file. No actual signal is sent.

## Recorded run

CBMC 6.11.0 discharged **121 of 121 properties** with unwinding assertions.
The selected bodies and the harness contain no loops. A separate coverage
run reached 10 of 10 selected outcomes, including descriptor zero and the
maximum signed int descriptor. Changing the dispatch target to a distinct
object in a temporary copy failed the identity assertion as intended.

## Assumptions

[model.h](model.h) supplies simplified kernel types, syscall declaration
macros and lower-level operations. The original function bodies remain
unchanged. The model assumes a stable descriptor table binding, an initial
lookup of the intended process, faithful file and reference operations and
an ordinary child pidfd. Error pointers use distinguished sentinel objects.
The harness drops the temporary wait reference to represent the return from
the full wait operation.

The checks stop at wait preparation and the dispatch call. They do not
verify do_wait, signal delivery, the scheduler, concurrency inside the kernel,
an entire distribution build, kernel memory layout or executable machine
code. The [protocol check](../) addresses interleavings at the syscall
boundary under separate ownership assumptions.
