# Audit of the integrated spawn proof

This runner reuses `verification/spawn/check.py`, its POSIX contracts, and the existing
argv/control proof files. It introduces no second spawn model and does not edit
production C. All five dependencies are pinned by SHA-256; a changed dependency
requires review before its pin is updated.

The audit checks that the generated function contains exactly the production
C body tokens after removing comments. It records the intentional modeling
changes: two additional parameters supply the signal-policy and allocation
results, macros replace those two call expressions, and `char` is modeled as an
eight-bit unsigned byte. An ACSL ghost marker records acquisition after the
allocation null check. The function's ordinary C statements, including both
scans, all setup calls, cleanup labels, `free`, and return expression, are retained.

## Claims and assumptions

The proof is conditional partial correctness of the integrated spawn control
flow. It checks the setup order, release of acquired parent resources, errors,
and retention of the successful child PID even if pidfd acquisition fails.

The supplied policy result is in the independently checked helper's result
range. For a successful supplied allocation, the existing argv harness requires
initialized pointer storage of the required extent, separation from the input
and output, and a null final sentinel. The independent argv proof checks the
allocation-size expressions. This integrated model does not execute or prove
`calloc`, its freshness, or the system allocator. The input length bound,
writable descriptor output, and initialized/separated input conditions are
the published argv preconditions.

POSIX/libc declarations are trusted contracts. Their phase markers abstract
successful initialization, signal-set construction, configured flags, child
creation, pidfd acquisition, and destruction. A successful spawn yields a
positive PID; failure creates no owned child in this model. Destruction of
initialized objects succeeds. The proof-only state is private and obeys the
published typed-memory separation hypotheses. The production function has no
function-wide `assigns` guarantee in this model. The generated header abstracts
library structure layouts; the audit checks the host integer/pointer sizes and
the signal/error/flag constants it uses.

This is not a proof of libc, Linux, scheduling/fairness, the Rattle FFI ABI,
allocator behavior, or the whole linked executable. It establishes the stated
control-flow properties under the explicit boundary contracts and supplied
results. The separately checked helpers and argv proof remain part of that
verification story.

## Acceptance and evidence

The audit disables the WP cache, requires successful tool execution, checks a
nonempty report with exactly the expected function, requires every goal record
to be fully valid, rejects unknown/invalid/timeout/failed/unproved/cached counts,
and reconciles the count with distinct valid goal lines. It records source,
dependency, generated-source, report, and runner hashes and rechecks the pinned
dependencies at completion.

The default positive proof limit is 60 seconds per external-prover goal. The
deliberately false mutation uses a separate five-second limit; it is required
to fail the same release postcondition that the production proof discharges.

A single negative control removes the `free(argv)` statement in an isolated
generated copy. The intended `released == acquired` postcondition must fail.
That control is evidence that the cleanup requirement affects acceptance; an
unknown solver result is not presented as a counterexample certificate.

Use a new output directory, preferably tmpfs on hosts with limited disk space:

```sh
python3 verification/c_spawn/audit.py \
  --output /run/sg-spawn-wp-audit-UNIQUE \
  --goal-timeout 60 \
  --frama-command 'python3 /path/to/frama_env.py' \
  --why3-config /path/to/why3.conf
```

The runner writes `receipt.json`, the generated C, proof reports and logs under
that output directory. It does not change `HOME` or modify the proof toolchain.

The [archived receipt](receipt.json) predates the move of the C checks from
`proofs/` to `verification/`. Its runner hash identifies the earlier runner.
The five input hashes and the generated production proof are unchanged.
The new path keeps the external scripts separate from Rattle's AnTT inputs.
