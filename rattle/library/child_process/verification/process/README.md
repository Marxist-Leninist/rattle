# Bounded verification of Linux process control

Run `bash verification/process/verify.sh` from the child process library. An optional
first argument selects a different `linux.c`. The script needs Bash, Python 3,
GCC with Linux and glibc headers, standard GNU utilities and CBMC on PATH.
It works in a temporary directory and leaves the source unchanged.

The harness includes the production file directly. It uses the host's Linux
types, constants and glibc wait macros. Preprocessor substitutions route the
calls to a symbolic model. No child is created and no signal is sent.

## What the checks establish

* **Wait** rejects nonpositive PIDs and preserves the requested PID and polling
  mode. The harness constructs Linux status words independently of the macros.
  It checks running, negative errno, every exit code from 0 to 255 and every
  signal from 1 to 64 with either value of the core dump flag.
* **Stop** covers all signed 32-bit initial descriptors, PIDs and force values,
  and either a null pointer or valid writable descriptor storage. Reopening a
  missing pidfd requires the SIGCHLD policy check. A successful reopen updates
  the caller's descriptor. Each signal attempt must target that descriptor or
  the one originally supplied. It follows a successful, non-reaping
  `waitid(P_PIDFD)` observation of a running child. The model checks SIGTERM,
  SIGKILL, the ESRCH race, error propagation and suppression of unnecessary calls.
* **Release** calls close exactly once for every nonnegative descriptor,
  including zero, and skips negative values. The API ignores close errors.
* **Spawn** checks all byte buffers of lengths 0 through 8, including validation,
  SIGCHLD policy, allocation failure and later error paths. The policy model
  includes a failed lookup, SIG_IGN, a custom handler and SA_NOCLDWAIT.
* **After argv construction**, a second entry checks the verbatim suffix
  extracted from the same source starting at the environment declaration.
  It assumes a successful policy check, a fresh vector of 1 through 4,096
  arguments plus a null sentinel, and a descriptor output initialized to -1.
  The path is represented by a single absolute string. Interior argument
  contents are opaque. The model checks the path and vector by pointer identity.
  It assumes the prefix provided valid strings.

For both spawn entries the model chooses the first failing operation or full
success. Checks enforce closing inherited descriptors from 3, an empty
environment and signal mask, SIGPIPE/SIGINT/SIGTERM defaults, the required
flags, and correct return values. Failure to open the pidfd preserves the PID.
The harness tracks actions, attributes and the vector by identity. Each
acquired resource must be released exactly once in reverse order on every
return path. The pidfd passes to the caller.

## Assumptions and limits

Each retry loop may observe zero, one or two retries independently before its
final outcome. For waitpid these include EINTR and nonterminal observations.
For pidfd opening, waitid and signal sending they are EINTR. The safety pass
uses unwinding assertions, including on both argv loops. There is no claim
about progress, blocking, unbounded retry histories or longer input buffers
in the whole-function check.

Linux error codes range from 1 to 4,095. Successful spawn returns a positive
PID, pidfd creation a nonnegative int, and successful waitid writes si_pid.
The model assumes valid signal set operations and successful glibc destruction
of initialized objects. Allocation failure is modeled explicitly before the
successful CBMC allocator. The model assumes exclusive child ownership, a
stable signal policy and that any supplied pidfd belongs to the intended
child. It cannot establish kernel behavior, descriptor identity across races,
actual signal delivery, reaping by the caller, or the Rattle FFI contract.

## Reproduction record

CBMC 6.11.0, Ubuntu 24.04 x86-64, GCC 13.3.0 and glibc 2.39 checked
`linux.c` with SHA-256
`69a39446eda3df4e14fc53059b2001bb05588e173c7996dc43a1a0a4c2e4cd37`.

| Entry | Properties passed | Reachability goals reached |
| --- | ---: | ---: |
| Wait | 37 | 5 |
| Stop | 111 | 11 |
| Release | 5 | 2 |
| Spawn | 227 | 16 |
| After argv | 129 | 10 |
| Total | 509 | 44 |

Counts include the harness, compiler-generated safety checks and overlapping
spawn paths. A separate coverage pass confirms the selected outcomes are
reachable. Only the safety pass uses unwinding assertions. Four negative
controls in temporary copies each failed the intended assertion. They changed
the exit offset, reversed the signal choice, skipped descriptor zero and
omitted attribute destruction.
