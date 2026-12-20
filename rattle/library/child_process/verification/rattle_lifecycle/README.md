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

The default run rebuilds the checked logic and core contracts. A new run writes
full commands and logs in the chosen work directory. To reproduce the helper
checks with dependencies from a successful matching run, use a new output path
and supply all three reuse arguments:

```sh
python3 verification/rattle_lifecycle/verify.py \
  --compiler /path/to/rattle \
  --source-root /path/to/matching/repository \
  --work-dir /path/to/new/helper-recheck \
  --checked-logic /path/to/prior/proof-output/checked_logic \
  --core-artifacts /path/to/prior/proof-output/core \
  --reuse-receipt /path/to/prior/proof-output/receipt.json
```

Reuse requires a successful prior receipt in the current provenance format.
The receipt must include successful theorem and typing checks and all seven
current semantic negative controls. The runner compares the compiler, logic
manifest, checked-logic cache contents, core artifacts and core source inputs
with that receipt. Legacy receipts without these bindings or the complete
current control set are rejected; run a fresh baseline to produce a compatible
one. The helper theorem, typing and each negative control always get fresh
output paths.

Before recording success, the runner fingerprints the source and tool inputs,
logic sources, checked-logic cache, core artifacts and any reused receipt again.
It also checks all sixteen generated positive/control source files against
their intended bytes before and after each proof subprocess and at final
acceptance. A mismatch fails the run. These checks detect stale or changed
inputs under a trusted build environment; hashes do not establish their
correctness or protect against a hostile compiler, forged receipts, or a change
restored between checks.

Run the focused orchestration regressions with:

```sh
python3 -B verification/rattle_lifecycle/test_verify_provenance.py -v
```

Those tests use explicitly synthetic subprocess fixtures. They exercise all
seven controls, receipt admission and mutations of all sixteen generated
source files; they do not replace a real Rattle theorem run.

## Scope

The proof covers the helper functions' Rattle intermediate representation
under the core contracts. It trusts the prover and its checked dependency
artifacts. It does not establish core's full theorem, correct compilation
to the linked executable, or the behaviour of the surrounding wrapper,
foreign calls, glibc or Linux. Those layers require separate evidence.
The native integration tests exercise the wiring in `src/lib.rt`.

The checked-in `receipt.json` is a compact record of one successful run and its
native integration checks. It is evidence from that run, not a substitute for
rerunning the verifier after a source change.
