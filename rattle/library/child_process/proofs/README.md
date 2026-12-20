# Verification of the Linux child process bridge

The proof target is [linux.c](../linux.c) on Linux x86-64 with SHA-256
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
bash proofs/check.sh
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
or the ABI at the foreign interface. The native build still uses
`--unproved`. External C proofs cannot grant a Rattle proof verdict.
