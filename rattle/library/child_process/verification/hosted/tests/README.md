# Checking this linked monitor

From the controller directory, point the first argument at the monitor
emitted by the verdict build and set the library to the matching
`rattle/library/child_process` directory.

```sh
python3 tests/linked.py "$out/monitor" --library "$library" --emit "$out/controller-queries"
python3 tests/integration.py "$out/monitor" --library "$library" --ubsan
```

The first command needs Python 3, the library's `verification/abi/image.py`
and Z3. It uses a Z3 executable if available or the system libz3.so.4.
The second command needs Linux, glibc, a C compiler and working pidfd
support. Omit `--ubsan` if the optional sanitizer is unavailable.

## Translation validation

The controller checker consumes the linked ELF as data. A small decoder
translates the instructions of main, supervise and escalate to bit-vector
formulas. It checks their call traces, scalar arguments, result conversion,
retry edges, exit ranges, saved frame and stack-limit checks. The independent
policy cases include malformed wait results, read errors, expiry and signal
escalation. A violation of any claim or an uncovered path must be
unsatisfiable. The premises and every policy case must be satisfiable.

A loop is cut on the second visit to the same poll call. The decoder discards
volatile state and RBX at every poll. The saved caller frame, stack pointer
and stack limit must persist. Each iteration thus admits arbitrary new
observations without bounded unrolling. There is no claim of termination.
The prelude actions occur only on entry. The caller assumes the independently
checked return ranges of supervise and escalate. The result of every host
call is arbitrary. The monitor ignores the release byte.

All nine adapter bodies are matched to complete x86-64 templates. Their
frame arithmetic, stack alignment and spill addresses have symbolic checks.
Scalar conversions and spills use the exact admitted instruction sequences.
Each call and overflow branch target is checked. Each veneer must reach the
expected C symbol through the ELF import record and relative relocation.
The 1,634 selected bytes are 730 controller bytes, 688 adapter bytes and
216 veneer bytes. The recorded run has 429 guarded checks, 38 witnesses,
seven semantic fault counterexamples and four structural rejections.

Assumptions include an aligned, writable private stack with adequate
headroom for each call, a stable stack limit, System V callee preservation,
correct loading and bindings, normal host returns when they occur, and the
correctness of the Python decoder and solver. The C implementation, startup
runtime, general compiler and kernel fall outside this machine-code check.

## Live execution

The integration runner checks the final executable using real local children,
including a helper that handles SIGTERM and exits and another that reports
SIGTERM and remains alive. Both must be gone after the monitor returns.
The timing bounds are smoke-test ranges. The runner also checks argument
limits, literal forwarding, descriptor and environment isolation, inherited
signal policy, malformed limits, OS errors, status propagation and progress
messages. Nine independent fault tests link host.c with stand-ins to exercise
exceptional cases such as ECHILD, invalid statuses, descriptor zero and
thread-local state. The stand-ins are never linked into the monitor. The
optional sanitizer applies to that isolated fault runner only.
