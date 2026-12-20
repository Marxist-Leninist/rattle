# Verification of the Linux child process bridge

The [checked build](../build_checked.sh) validates the exact linked monitor
before making it available. The other proofs below can be reproduced
independently. Run commands from the child process library.

| Layer | Recorded result | How to reproduce |
| --- | --- | --- |
| [Rattle helpers](rattle_lifecycle/) | Six total helper contracts, theorem and typing accepted, seven incorrect versions rejected | Follow the source and dependency instructions in that directory |
| [Compiled code](abi/) | Four adapters and six helpers, 18 helper return paths, 13 negative controls | `bash build_checked.sh "$out/release"` with a fresh output path |
| [Linux protocol](kernel/) | 40 reachable states, 124 transitions, five incorrect variants detected | `python3 verification/kernel/check.py` |
| [Linux v6.8 source](kernel/source/) | 121 properties on nine extracted functions and 10 outcome witnesses | `python3 verification/kernel/source/check.py --fetch` or pass a local source tree |
| [Live kernel](kernel/probe.py) | Child handles opened before and after exit | `python3 verification/kernel/probe.py` |

The checked build validates the helper source against its recorded receipt.
It does not rerun Rattle theorem generation, the Frama-C proofs or the Linux
source check. The scripts use no new Rattle foreign-contract axioms.

## C bridge

The C proof target is [linux.c](../linux.c) on Linux x86-64 with SHA-256
`69a39446eda3df4e14fc53059b2001bb05588e173c7996dc43a1a0a4c2e4cd37`.
The scripts extract the function bodies from that file. A source change
requires reviewing the annotations and the pinned digest.

## Reproduce

Use Frama-C 25.0-beta (Manganese) with WP, Why3 1.5.1, CVC4 1.8,
Z3 4.8.12, CBMC 6.11.0, GCC, glibc headers, Python 3.12 and Bash.
The first two commands check solver discovery.

```sh
why3 config detect
frama-c -wp-detect
bash verification/check.sh
```

Run the last command from the child process library. Each Frama-C script
accepts `--emit-only` for inspection. Failed or unknown goals fail the run.
The bounded safety passes use unwinding assertions. For actual process
launches and the Rattle wrapper, also run the library's native tests.

## Verification results

| Check | Passed | Scope |
| --- | ---: | --- |
| [WP argument construction](argv/) | 155/155 | Two inductive scans, allocation size, argument pointers and null sentinel |
| [WP initialization](argv/) | 183/183 | Initialized reads with explicit external results |
| [WP integrated spawn](spawn/) | 1,016/1,016 | Validation through launch, error paths, resource order and release |
| [WP control](control/) | 1,172/1,172 | Reaping policy, pidfd acquisition, wait, stop, release and retry safety |
| [CBMC safety](process/) | 509/509 | A second model using the Linux headers and glibc wait macros |
| [CBMC reachability](process/) | 44/44 | Selected branches have witnesses |
| [CBMC negative controls](process/) | 4/4 | Deliberate faults detected in temporary source copies |

These counts overlap. They describe obligations under specific contracts.
The WP scans have no unrolling limit. They handle valid slices up to
PTRDIFF_MAX, with at most 4,096 accepted strings. The retry proofs cover
arbitrary finite histories. The separate CBMC runs bound each loop to two
retries, check full spawn on 0 to 8 bytes and check the suffix for argument
counts 1 to 4,096.

## What remains trusted

The proof assumes valid, separate C storage and an exclusive child owner
with a stable SIGCHLD policy. System-call and allocator contracts abstract
Linux and glibc. They include the rule that a supplied pidfd refers to the
intended child. The checks do not establish these facts for an arbitrary
caller. They do not prove termination during permanent interruption, actual
signal delivery, kernel behaviour, compiler correctness, the Rattle wrapper
or the complete foreign interface. The checks of selected compiled functions
are specific to their emitted code and entry assumptions. The native build still uses
`--unproved`. External C proofs cannot grant a Rattle proof verdict.
