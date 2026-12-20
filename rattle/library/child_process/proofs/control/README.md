# Retry and outcome contracts

Run `python3 check.py` here. Use `--emit-only` to inspect the annotated C
translation unit. The generator copies five functions from `../../linux.c`
and pins the full source digest. The model in [contracts.h](contracts.h)
supplies a Linux x86-64 interface for each call.

WP proves the following partial correctness properties.

* The reaping policy propagates a failed signal query. On success it accepts
  the default handler without SA_NOCLDWAIT and rejects other dispositions.
  Handler identity is represented by equality with zero.
* Opening a pidfd uses the requested positive PID and zero flags. On return,
  the result is a nonnegative descriptor or the negative non-EINTR error.
* Waiting validates the PID, preserves the target and polling mode, and
  encodes a terminal status, a running child or an error. The model decodes
  nonnegative 16-bit wait words with arithmetic. The independent CBMC run
  exercises the glibc macros on actual Linux encodings.
* A signal attempt requires a successful non-reaping waitid observation of
  a running child. It uses the observed descriptor and the requested signal.
  Observed exits suppress the signal. ESRCH on delivery is treated as success.
* Release attempts one close of the original descriptor if it is nonnegative.
  This includes descriptor zero. Close errors are ignored by design.

Loop contracts cover any finite number of interruptions and nonterminal
observations. An operation can block or keep retrying indefinitely. No claim
of termination is made for those loops.

The separate state used for observations and errno belongs to the harness.
A non-null output pointer must designate writable, initialized storage outside
that state. All external contracts assume consistent system-call results
and errno in 1 through 4095 on failure. The model tracks a signal attempt,
including one that fails. It cannot determine whether a signal was delivered.
The caller must provide the intended child's handle, keep the signal policy
stable and own reaping exclusively. WP reports typed-memory separation
hypotheses and a missing function-wide assigns clause on the top-level stop
entry. No other function uses a frame inferred from that entry.
