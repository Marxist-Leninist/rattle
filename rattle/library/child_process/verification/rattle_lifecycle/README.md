# Rattle checks for the child process adapter

The proof target is [the production module](../../src/lifecycle.rt).
The runner copies those exact bytes into a core-only crate, checks the copy
against the original and invokes Rattle's `theorem` and `typing` commands.
It compares the source again after the checks. The proof file selects the
standard automatic tactic. The six functions have total contracts with
no caller preconditions. These checks use no foreign-contract axioms.

## What the contracts establish

| Function | Result |
| --- | --- |
| `observation_gate` | Lost ownership takes precedence over a cached status. Only the live, uncached case returns the code for a new wait. |
| `take_fd` | Returns the prior descriptor and writes -1. A second extraction without an intervening write yields -1. |
| `lose_ownership` | Marks the handle lost, returns the prior descriptor and writes -1. |
| `spawn_errno` | Only a positive PID succeeds. Negative errno values from -4095 to -1 are converted to positive errors. Zero and values below -4095 map to EIO. |
| `stop_errno` | Preserves 0 through 4095 and maps other values to EIO. |
| `decode_wait` | Converts each possible signed 32-bit return to a wait event, as shown below. |

| Raw wait result on Linux x86-64 | Event |
| --- | --- |
| Below -4095 or above 320 | Invalid |
| -4095 through -1 | Failed with the positive error |
| 0 | Running |
| 1 through 256 | Exited with code 0 through 255 |
| 257 through 320 | Signaled with signal 1 through 64 |

These ranges avoid overflowing a signed negation at the minimum `i32`
and truncating an invalid signal to a byte. The wrapper treats a malformed
wait result as EIO and relinquishes authority because the child may already
have been reaped. The mock host exercises this policy without real signals.

The seven negative controls change only the code under test. They allow a
wait after loss, retain a descriptor, reject signal 64, lose the exit code,
accept PID zero, pass through an oversized stop error, or fail to record
ownership loss. An unrelated error, timeout or accepted mutant fails the run.
See [receipt.json](receipt.json) for the accepted proof steps and rejected
mutants.

## Reproduction

Use a matching Rattle compiler and a checkout containing all logic, core,
call-table sources and resolved source links. From the child process library,
run the following with a fresh output path and at least 2 GiB free.

```sh
python3 verification/rattle_lifecycle/verify.py \
  --compiler /path/to/rattle \
  --source-root /path/to/full/repository \
  --work-dir /path/to/new/proof-output
```

The default run rebuilds the checked logic and core contracts. To reproduce
the helper-only check with trusted artifacts from a successful matching run,
use another new output path and add `--checked-logic /path/to/proof-output/checked_logic`
and `--core-artifacts /path/to/proof-output/core`. The recorded run reused
these dependencies. The source manifest, compiler, proof rules and core
artifact hashes matched the earlier fresh run. All helper proofs and mutation
checks used fresh outputs. The receipt is a compact record. A new run writes
full commands and logs in the chosen work directory.

## Scope

The proof covers the helper functions' Rattle intermediate representation
under the core contracts. It trusts the prover and its checked dependency
artifacts. It does not establish core's full theorem, correct compilation
to the linked executable, or the behaviour of the surrounding wrapper,
foreign calls, glibc or Linux. Those layers require separate evidence.
The native integration tests exercise the wiring in `src/lib.rt`.
