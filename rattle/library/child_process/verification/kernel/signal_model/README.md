# Rattle signal and wake decision model

The total function `signal_pending_state` accepts the five Boolean projections
interruptible, wakekill, TIF_SIGPENDING, TIF_NOTIFY_SIGNAL and private pending
SIGKILL, in that order. Its contract requires that the output equal

```
(pending || notify) && (interruptible || (wakekill && private_kill))
```

The implementation follows the branch order in the reviewed Ubuntu
`include/linux/sched/signal.h` (SHA-256
`a75bbac9ed66dba7336af437d3ed5ca8c8257e49aa439fdc571b7ff54820ccbf`).
The Boolean specification matches the independent wakeup harness in the optional evidence archive at
`verification/kernel/wakeup/entry.c`. This is a manual abstraction.
It assumes that these five projections have already been read consistently.

The total function `observed` uses four 64-bit ranks in a common order.
It assumes each participant publishes its write before its own read.
It proves that either the sleeper saw the published pending flag or the
waker saw the published sleep state, and returns a witness. If both saw
the other write it gives priority to the sleeper. The proof does not
establish these visibility assumptions on a real processor or prove that
a thread will eventually run. It excludes preemption, pointer aliasing,
scheduler policy and actual delivery of signals.

The closed total main checks every Boolean tuple and all six strict
interleavings of two ordered event pairs. It promises exit zero. The runner
requires two targeted theorem rejections. One accepts a nonfatal event in
the wakekill-only mode and the other discards the waker's observation.
Neither deliberate error is part of the accepted program.

## Replay

Use a trusted x86-64 Linux Rattle compiler and the outputs of a fresh
`verification/rattle_lifecycle/verify.py --core-proof upstream` run, including
its cache and theorem. From this directory run the following command.

```sh
ulimit -s 65536
python3 -B check.py --compiler /path/to/compiler \
  --source-root /path/to/repository --core-run /path/to/upstream-run \
  --work-dir /path/to/new-signal-run
```

The runner records the command lines and file digests in the new output
directory. It checks the platform logic, proves and typechecks the program,
requires the intended two proof failures, links a baseline executable by
verdict, and checks its exit status. The verdict is for this closed model
under the recorded core profile. The real kernel and the hosted monitor
remain outside its scope.

## Linux header comparison

With Python 3, a C compiler, and the wakeup evidence archive from the same
run, use the following command in this directory.

```sh
python3 -B compare.py /path/to/wakeup-evidence.tar.gz main.rt
```

The comparison pins the header hashes and compiles the selected inline
Linux functions in a minimal C harness. It uses the header definitions for
the state masks and thread flags and assumes the Linux signal number 9
for SIGKILL and ordinary word membership tests. It compares the expected
outcomes of all 32 Rattle calls to C results, checks the six event orders
and requires rejection of one altered outcome. The Rattle verdict and
execution are separate runs. This check covers the static projection under
these assumptions, leaving the concurrent memory reads outside the proof.
