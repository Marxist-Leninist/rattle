# Live wakeup and visibility tests

Run `python3 check.py /path/to/signal-model/main.rt > receipt.json` on Linux
with Python 3.11+, procfs, a pthread-capable C11 compiler, lock-free integer
atomics, and support for pidfd_open, pidfd_send_signal and waitid(P_PIDFD).
The probes create only temporary executables, worker threads and their own
short-lived child processes. No privileged scheduler operations are needed.

## What the runner measures

Two real threads execute all six orders admitted by the Rattle four-event
model. The program checks each observation, and the runner compares the
witness to the checked-in Rattle vectors. It then races the same two
sequentially consistent stores and loads without imposing a turn order.
A separate negative control deliberately performs both reads first, so both
participants must miss the publication. A barrier bounds each trial.

Another pair of threads uses pthread_kill and ppoll with an atomic signal mask
swap. Each accepted wake must return EINTR, run exactly one SIGUSR1 handler,
clear the pending signal and restore the blocked mask. The waiting thread
checks the pending bit in the early-send case. In the late-send case the
sender first samples the worker's sleeping state and unblocked signal mask
through /proc/self/task. In the race case there is no synchronisation after
the waiter declares itself ready. A sampled sleep state is an observation
at one point in time. It does not establish continuous sleep until delivery.

Finally, the runner spawns a direct child blocked in a pipe read. It checks a
masked SIGTERM becomes pending, observes no exit, sends SIGKILL on the same
pidfd and checks readiness. Two non-reaping observations must agree with
the subsequent waitpid result. A further wait must fail with ECHILD.

## Publication and observation

A separate finite model distinguishes issue of each store, visibility to
the opposite reader and each load. It enumerates all permutations respecting
the selected per-thread order. The dual-miss counts for the recorded run
are as follows. Orders are counted once each. These counts do not estimate
the probability of a hardware outcome.

| Order constraint | Both readers miss | Admitted orders |
| --- | ---: | ---: |
| Both sides publish before reading | 0 | 20 |
| Only the sleeper publishes before reading | 3 | 40 |
| Only the waker publishes before reading | 3 | 40 |
| Neither read waits for publication | 18 | 80 |

The two-sided visibility constraint implies the condition used by the Rattle
ordering lemma. The relaxed variants have explicit counterexample orders in
the receipt. This model does not establish which constraints hold in a kernel
implementation. The live tests cover local Linux scheduling outcomes, not
the internals of the scheduling algorithm, the deployed kernel on another
machine, a complete hardware memory model or a guarantee of eventual progress.

For a standalone probe on Debian 12 built with a newer glibc, include
`debian12.h` before the source to target the pre-C23 scanf ABI.

```sh
cc -std=c11 -pthread -Wall -Wextra -Werror -O2 -include debian12.h wakeup.c -o /tmp/wakeup
```
