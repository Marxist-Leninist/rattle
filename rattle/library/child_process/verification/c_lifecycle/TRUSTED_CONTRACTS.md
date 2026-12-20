# Trusted boundary for the C lifecycle proof

This directory proves selected **production C function bodies** using Frama-C
WP. It does not prove Linux, libc, the Rattle FFI ABI, or a complete executable.
The generated functions contain only their original C text plus ACSL comments.
The runner verifies byte-for-byte recovery after removing its inserted comments.

## Reviewed translation unit

The runner accepts only the complete `linux.c` byte sequence identified by
`REVIEWED_SOURCE_SHA256` in `verify.py`. It checks that pin before any host probe
or function extraction, and rereads and checks the source before accepting a
run. `--source` may choose another copy of those same bytes; it cannot select a
new implementation for the existing proof. Any source edit requires reviewing
the source/model correspondence before updating the pin.

This gate is necessary because extracting raw function bodies drops their
surrounding preprocessor environment. For example, a new `#define close(fd) (0)`
outside `rt_child_release` changes the compiled program while leaving its raw
body unchanged. The pin also covers include directives and declarations. It
does not pin the contents of external system headers, compiler options, or
libraries, nor prove the C preprocessor or the source/model correspondence.
Those remain subject to the host checks and trusted machinery stated below.

## Explicit preconditions

- The target is Linux with the checked LP64 sizes: 32-bit int, pid_t, id_t and
  int32_t; 64-bit long. The Frama-C machine model is x86_64.
- When rt_child_stop has positive pid and non-null pidfd, the pointed-to integer
  is writable and its allocation does not overlap the modeled errno or
  observation variables. A null pointer is allowed and returns EINVAL.
- The observation variables begin in the fresh-call states stated in
  proof_spec.py. They are proof-only monitors, not restrictions on process
  state. No production code reads or writes them.
- child_pidfd_open is considered for positive pid. Its production callers
  supply a successfully spawned child or a pid already checked positive.
- The real API's documented caller obligations remain: preserve the SIGCHLD
  policy, be the child's sole reaper, own the stored pidfd exclusively, and
  do not concurrently close/reuse that descriptor. This proof does not establish
  that arbitrary caller-supplied pid and pidfd values identify the same process.

## Assumed OS/libc contracts

The exact machine-readable statements are in os_contracts.h. They are the
complete set of external function assumptions used for these bodies.

| Boundary | Assumed behavior |
|---|---|
| sigaction(SIGCHLD, NULL, &action) | Returns 0 or -1. On success supplies the signal policy; on failure supplies positive errno in 1..4095. Writes only the output action and modeled errno. |
| syscall(SYS_pidfd_open, pid, 0) | For positive pid, returns -1 or a representable nonnegative int descriptor. Failure supplies errno in 1..4095. Only errno and observation records change. |
| waitid(P_PIDFD, fd, &info, WEXITED \| WNOHANG \| WNOWAIT) | Returns 0 or -1. Failure supplies positive errno in 1..4095. Success supplies nonnegative si_pid, with zero denoting no observed exit. Only info, errno and observation records change. |
| syscall(SYS_pidfd_send_signal, fd, signal, NULL, 0) | Returns 0 or -1, with positive errno in 1..4095 on failure. Only errno and observation records change. |
| close(fd) | Accepts an int descriptor and returns 0 or -1; failure supplies positive errno. Records the call without claiming that the close succeeded. |
| waitpid(pid, &status, options) | For positive pid and options 0 or WNOHANG, returns -1, 0 or pid. Zero requires WNOHANG. Failure supplies positive errno. A positive result supplies an initialized int status. The proof permits every int status value. Only status, errno and observations change. |

The bound 4095 is an explicit Linux error-model assumption. This is not a claim
about every possible non-Linux libc.

The model uses projections of struct sigaction and siginfo_t containing only
the fields read by the C functions. Their actual ABI layout and libc adapters
are trusted. No result here verifies those layouts.

## Observation records and checked call-site properties

The observation records merely remember each modeled call's arguments and
result. They expose behavior to postconditions without rewriting the production
function. They do not constrain nondeterministic OS choices beyond the stated
contracts.

The pidfd_send_signal declaration additionally **requires** that the same
descriptor was successfully checked by waitid and no terminal child was
observed. This is a property the C caller must prove at every call site, not
an assumption that Linux enforces it. Removing the waitid error return must
leave this call-site obligation unproved.

The close observation counter starts at zero and becomes one on a call.
rt_child_release must prove that a negative argument leaves it zero and a
nonnegative argument sets it to one with that same argument. Removing its
guard must leave the postcondition unproved.

The syscall macro in the proof header dispatches the two production syscall
forms to fixed-arity declarations. It neither computes syscall results nor
replaces any production control flow.

## Wait macros and memory model

The runner compiles and executes a small ABI/constant probe against the host's
Linux headers. It also extracts the real WIFEXITED, WEXITSTATUS, WIFSIGNALED and
WTERMSIG macro definitions, including their transitive macro dependencies.
Those exact macros are used in C expressions and proof statements. Their
definitions and a digest are saved in the receipt.

WP's Typed memory model may generate additional separation obligations.
The runner enables -wp-check-memory-model so call-site obligations are
generated and must pass. The top-level pointer separation condition is stated
explicitly in rt_child_stop's proof contract. This is a proof of source-level
C behavior under that memory model, not a verified lowering to machine code.

## Proof extent

The loop specifications establish partial correctness for arbitrary finite
retry sequences. They impose no numerical EINTR budget and no loop-unrolling
bound. They do not prove termination: infinitely repeated EINTR, a process
that never exits, or an OS operation that never returns may prevent completion.

Each returned result is constrained by the corresponding functional
postconditions in proof_spec.py. In particular, failed child confirmation or
an observed terminal child prevents sending a signal; signal selection,
errno propagation, EINTR handling and descriptor release are checked.

No claims are made here about rt_child_spawn, allocation of argv, the Rattle
Child implementation, complete zombie prevention, signal delivery completing,
or a global process/descriptor ownership theorem.

## Trusted proof machinery

The result relies on the Frama-C C parser, preprocessing, WP transformations,
ACSL interpretation, Typed machine/memory model, the selected Why3 driver and
SMT prover, Python extraction/report checks, the C compiler used for the ABI
probe, and their runtime dependencies. SMT acceptance is not an independently
rechecked AnTT proof term. The receipt records tool commands, tool version,
source and proof-file hashes, totals, failed negative-control goals and report
hashes so the run can be reviewed and repeated.

A successful run requires all positive obligations, including generated
runtime-error checks, to be valid and requires each semantic negative control
to fail its designated property. A timeout, parse error, missing report,
missing function, missing obligations, failed source correspondence or
unexpectedly successful mutant is a failed run.
