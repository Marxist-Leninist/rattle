# Linux child lifetime and signal identity

Run this from the library directory with Python 3.10 or later.

```sh
python3 verification/kernel/check.py
```

The checker pins [linux.c](../../linux.c), then computes the least set of
reachable states in an abstract model of one successful spawn. The intended
target is the original process, even if a later process gets its numeric PID.
The checked invariant is that a signal attempt uses the original process's
pidfd, follows an observation of a running child, and never uses a retired
handle. An intervening exit is allowed. Success does not guarantee delivery.

## Why the search covers arbitrary finite histories

The initial state is just before the first pidfd open. Every transition from
each newly reached state is examined, including back edges and self-loops.
The checker validates every reachable state at least once. When the queue
empties, the visited set contains the initial state and is closed under the
transition relation. Induction on path length then covers every finite path
through this model. There is no retry bound. The recorded run reached **40
states and 124 labelled transitions**, including repeated waits, errors,
descriptor recovery and an exit between observation and signal.

The checker also requires reachable examples of retry, reuse after reap,
lost ownership with a pidfd, and an unreaped zombie after drop. The last
case is why callers must wait for a child. The protocol proves neither
eventual exit nor eventual collection.

## What the states represent

* The PID belongs to the original running child, its zombie, no process,
  or a different child. Any later reuse is collapsed to the last class.
  A still-running child includes one that has stopped without exiting.
* A negative descriptor value is represented by an empty slot. Every valid
  descriptor, including zero, is classified by the identity it references.
  The model tracks one successful acquisition and at most one close attempt.
  It makes no guarantee that an intercepted close actually frees a resource.
* Wait and poll share an observation step. A blocking wait can stutter.
  The stop path polls first, reopens a missing pidfd if possible, then
  probes with WEXITED, WNOHANG and WNOWAIT. A signal attempt is enabled only
  after a running observation. The child may exit at any step. A terminal
  wait consumes the status and caches it. ECHILD retires the handle. Other
  errors can leave it available for retry. Error branches overapproximate
  failures, including a conservative ECHILD even when status is unknown.
* These transitions model the wrapper by behaviour. A stable signal policy,
  exclusive wait ownership and exclusive descriptor ownership are premises.
  No other thread, signal handler, tracer or process using the same descriptor
  table may consume the status, close the descriptor or replace its binding.
  All operations on a given handle are serial. The child is an ordinary
  direct child in a stable PID namespace. The model assumes truthful system
  calls and no asynchronous interruption of the wrapper between its internal
  state updates.

## Negative controls

Each case runs a separate search for the named violation. The checker fails
if the expected witness is absent.

| Change | Reachable failure |
| --- | --- |
| Permit a second reaper | The PID can be reused before the first pidfd open. A different child can then pass the waitid probe. |
| Replace the descriptor slot after the probe | The next signal attempt can target another process. |
| Consume a zombie during the probe | The wait status disappears while the handle remains active. |
| Ignore retirement | A later operation can wait again after ECHILD. |
| Retry close after slot reuse | The second close can affect an unrelated descriptor. |

## Linux contract and live checks

The model is based on the Linux v6.8 sources and the Linux man-pages project.

* [PID identity](https://github.com/torvalds/linux/blob/v6.8/include/linux/pid.h#L13-L40),
  [pidfd_open](https://github.com/torvalds/linux/blob/v6.8/kernel/pid.c#L598-L646)
  and [pidfd preparation](https://github.com/torvalds/linux/blob/v6.8/kernel/fork.c#L2129-L2184)
  explain lookup by number followed by holding a process identifier object.
  [pidfd_open(2)](https://man7.org/linux/man-pages/man2/pidfd_open.2.html)
  describes why an ordinary unreaped zombie retains its PID when the
  application preserves default SIGCHLD handling without SA_NOCLDWAIT.
* [waitid lookup](https://github.com/torvalds/linux/blob/v6.8/kernel/exit.c#L1672-L1693)
  obtains the process identifier from the descriptor.
  [Zombie observation](https://github.com/torvalds/linux/blob/v6.8/kernel/exit.c#L1075-L1102)
  branches before the consuming transition when WNOWAIT is present.
* [pidfd_send_signal](https://github.com/torvalds/linux/blob/v6.8/kernel/signal.c#L3882-L3932)
  resolves a descriptor again at the time of the call. The target is
  [selected by object identity](https://github.com/torvalds/linux/blob/v6.8/kernel/signal.c#L1481-L1503).
  [close(2)](https://man7.org/linux/man-pages/man2/close.2.html) explains the
  risk of retrying close on Linux.

An optional live check exercises the host kernel. It starts two short-lived
children in sequence and uses only signal 0 for existence checks. It verifies
the ABI constants, an open while running, an open after exit, repeated
non-consuming observations, a successful consuming wait and ECHILD and
ESRCH after collection.

```sh
python3 verification/kernel/probe.py
```

Both cases passed on Linux 6.8.0-107-generic and 6.18.64, x86-64. The probe
does not force PID reuse. The reviewed upstream source and the running
distribution builds can differ.

The model is hand-written. Its correspondence to the C and Rattle source
is a review obligation. The digest detects changed C source. It provides
no proof of translation, the Rattle ABI or kernel implementation. The
[control proof](../control/) separately checks C retry and API logic.
