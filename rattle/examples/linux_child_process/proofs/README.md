# Linux example bridge proof

From this directory, run the following commands with Python 3 and Frama-C WP
on Linux x86-64. The recorded toolchain used Frama-C 25.0-beta (Manganese),
Why3 1.5.1, CVC4 1.8 and Z3 4.8.12.

```sh
why3 config detect
python3 check.py
```

The recorded run discharged all 315 proof obligations. The checker pins the
SHA-256 of `../process_linux.c`. It keeps the entire
`sg_run_wait_linux` body and adds a loop annotation. Use
`python3 check.py --emit-only` to inspect the generated C and contracts.

WP checks the rejection of a null vector, a missing program or a path
without a leading slash. It checks the order of file action setup, closing
descriptors from 3, launching with the original vector and an empty environment,
and destroying initialized actions before returning or waiting. It checks
setup errors, retries after interrupted waits, and the result for each
modeled Linux wait status, including the fallback for nonterminal words.

A non-null input must be a stable, readable, initialized, NULL-terminated
argument vector. Every argument must be a readable NUL-terminated string.
WP reports separation assumptions for its typed memory model. The local
variables, argument storage and model-only globals must occupy separate
objects. The proof assumes the stated glibc contracts, successful destruction and
blocking wait semantics. Linux status macros are modeled by equivalent
arithmetic on nonnegative 16-bit words. The proof allows arbitrarily many
interruptions. An indefinite wait or endless interrupts may prevent return.
The proof covers the C bridge under these assumptions. It does not verify
Rattle storage, libc, the kernel or compiled machine code.
