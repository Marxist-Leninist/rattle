# Source-linked Rattle lifecycle helper checks

This folder checks the three functions in the production file
`../../src/lifecycle.rt`. The proof runner reads that file, copies its exact
bytes into a small core-only proof crate, and checks that the production file
has not changed before or after verification. The `Child` wrapper imports this
same module at runtime.

## Checked properties

All three functions have total contracts, with no additional input preconditions.

| Function | Compiler-checked contract |
| --- | --- |
| `observation_gate(lost, cached)` | Returns 2 when ownership is lost; otherwise 1 when a status is cached; otherwise 0. The lost case takes precedence even if both booleans are true. |
| `take_fd(fd)` | Returns the old descriptor value and replaces the stored value with -1. A subsequent extraction, without an intervening write, therefore returns -1. |
| `lose_ownership(lost, fd)` | Sets the lost flag to true, returns the old descriptor value, and replaces the stored value with -1. |

The runner invokes the compiler's `theorem` and `typing` steps. It does not use
`--trial`, `--unproved`, or additional foreign-contract axioms for these checks.
The AnTT file selects the upstream automatic proof rules; the compiler generates
the obligations from the actual Rattle bodies and their inline contracts.

The runner then changes one body at a time while retaining the contracts:

1. Let the lost case select the wait branch.
2. Keep the descriptor value instead of clearing it.
3. Set the lost flag to false.

Each negative control must be rejected on its intended function's proof
obligations. A syntax error, timeout, or unrelated failure does not count as a
successful negative control.

## Scope and assumptions

The result is a theorem and typing check for these helpers **given core's
contracts**. This runner checks the logic libraries and core's contracts, but
does not build or check core's complete theorem. Standard upstream trust
assumptions for the compiler frontend, AnTT checker, primitive logic and cache
handling still apply.

The helper checks do not establish a theorem for the whole `Child` wrapper,
its C calls, libc, Linux, or the linked executable. They do not establish that a
PID still identifies a particular process, that a pidfd was acquired or closed,
that cancellation succeeds, or that a live child will eventually terminate.
The surrounding control flow and integration are covered separately by the
native regression tests. In particular, “extract once” is a statement about the
stored integer; the actual descriptor-release operation is outside these
helper contracts.

The child-process example remains an opt-in foreign-function extension.
These checks do not change the executable's existing proof status.

## Reproduce

Use a matching native Rattle compiler and a source checkout containing the full
logic, core library, call-table model, and the targets of their source symlinks.
No standalone AnTT executable is required.

From the `child_process` folder:

```sh
python3 verification/rattle_lifecycle/verify.py \
  --compiler /path/to/rattle \
  --source-root /path/to/matching/repository \
  --work-dir /path/to/new/proof-output
```

The output directory must not exist. The default run creates fresh logic,
contract and proof caches and requires at least 2 GiB of available disk space.
It writes the exact commands, hashes, return codes and elapsed times to
`receipt.json`, with complete logs beside it.

For a later helper-only recheck, previously successful, matching dependency
artifacts can be reused explicitly:

```sh
python3 verification/rattle_lifecycle/verify.py \
  --compiler /path/to/rattle \
  --source-root /path/to/matching/repository \
  --work-dir /path/to/new/helper-recheck \
  --checked-logic /path/to/prior/proof-output/checked_logic \
  --core-artifacts /path/to/prior/proof-output/core
```

Only reuse dependency artifacts whose successful check and matching
compiler/source provenance are known. Those cache files are trusted inputs to
the compiler. The receipt records reuse and hashes the core artifacts; the
helper theorem, typing and each negative control still get fresh output/cache
paths.

The checked-in `receipt.json` is a compact record of one successful run and its
native integration checks. It is evidence from that run, not a substitute for
rerunning the verifier after a source change.
