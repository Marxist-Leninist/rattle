# Spawn as a single control flow

Run `python3 check.py` here or append `--emit-only` to inspect the annotated
translation unit. The runner imports the argument scan annotations, removes
the isolated prefix's artificial return and includes the remainder of
`rt_child_spawn` verbatim from the same pinned source file.

The checked assertions at the environment declaration require a valid string
count, the original path pointer, the final null sentinel, the allocated
vector, an accepted signal policy and a descriptor output of -1. All paths
reach this point through the two real argument loops or return early.

An ACSL ghost variable records acquisition immediately after the null check.
The model in [contracts.h](contracts.h) tracks the order of actions and
attribute initialisation, close-from descriptor 3, construction of both
signal sets, flags, spawn with an empty environment, and pidfd acquisition.
A call outside its permitted phase fails a proof obligation. Each setup
operation that can fail supplies either success or an arbitrary positive
error code. Cleanup must respect the state of both objects. Free must take
the original vector at most once and only after cleanup. The final state
must have released exactly what was acquired.

On error the result is negative and the descriptor output remains -1.
A recorded setup error must be returned with its sign reversed. A positive
result matches the new PID, and the output holds the result of pidfd
acquisition even when opening that handle failed.

The argument proof's initialized-storage model supplies policy and allocation
results. The independent prefix run checks the allocation-size expressions.
The policy and descriptor functions have separate proofs in the control
suite. This harness models their result ranges, including descriptor failure.
The state markers abstract library effects. The harness assumes distinct
private model state, valid signal-set operations and successful destruction
of initialized objects. It does not verify libc or the allocator. WP reports
typed-memory separation hypotheses and no function-wide assigns specification
for the top-level entry. The independent bounded check also tracks the
identities of the objects destroyed.
