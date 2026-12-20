# Pinned glibc machine-path refinement

This directory checks selected instructions from the actual glibc file resolved
for the checked monitor on GETH. It provides four conditional machine-code
refinements. It does not supply a general C compiler theorem, a complete libc
proof, or the Rattle whole-native verdict.

## What is checked

| Refinement | Exact instruction scope | Result established |
| --- | --- | --- |
| `__errno_location` | Entire 21-byte function | Returns the address of the module's four-byte `errno` TLS object, leaves memory and other general registers unchanged, and returns through the incoming stack continuation with the correct stack adjustment. |
| `waitpid` tail wrapper | Entire 11-byte function | Preserves the three incoming arguments and the stack, sets `RCX` to zero for the null `rusage` argument, and transfers to the same libc's `wait4` entry. |
| `wait4` single-thread path | Guard, argument move, syscall, success return, and errno/error return | Calls syscall number 61 with the incoming arguments in Linux syscall registers; maps any returned raw value to the actual glibc success/error convention; writes only the four-byte errno object after an error, relative to the arbitrary memory returned by the syscall. |
| Composed `waitpid` path | The real tail wrapper followed by that real `wait4` path | The same syscall/return refinement, with the fourth syscall argument proved to be zero from the wrapper instructions. |

The `wait4` proof requires the selected `__libc_single_threaded` byte to be
nonzero at entry. The cancellation branch is retained as a rejected terminal
path and proved unreachable under that premise. Its instructions and the
cancellation helpers are not proved. This is not a claim that the monitor's
threading flag was observed to be nonzero in a running process.

For each refinement, the checker first asks whether the input premises are
satisfiable, then asks whether any execution violates the postcondition.
Acceptance requires `sat` and `unsat`, respectively. Separate path queries
require both success and errno paths to be reachable where applicable. A
rejected instruction is a bad terminal outcome, never an implicitly successful
step. The symbolic executor follows both sides of every supported conditional
branch, and its final property includes every terminal path.

The syscall output is **not assumed to satisfy the libc postcondition**.
`kernel_rax` is an arbitrary 64-bit value. The checker derives the comparison
against `-4096` and the exact instructions for both outcomes. On an error
(`-4095` through `-1` as unsigned 64-bit words), it derives a four-byte errno
store of `-low32(kernel_rax)` and `RAX = 0x00000000ffffffff`. The latter is the
32-bit C return value `-1`; it is deliberately not misreported as a sign-extended
64-bit `-1`. On the other branch, the return register equals the raw value.
The usual kernel `pid_t` success domain is an additional kernel contract, not
a theorem of this checker.

## Exact inputs and observed runtime binding

The currently reviewed files are:

| Input | SHA-256 |
| --- | --- |
| Checked monitor, 509,504 bytes | `8c9105dd283c8dbe5e58f7ec78d5c9696b89cd08a24d06ada9e5333978f95131` |
| glibc, 2,125,328 bytes | `097407f53c91508039447fce0de01efeb60360abaa6508a47ec9023ff1d63514` |
| Dynamic loader, 236,616 bytes | `bc3a160bc03c5b3d03f8eefada00cc99cb9dee5b0c1057565551b667e087df64` |
| Z3 4.8.12, 16,369,088 bytes | `c05be002097e2f2106efeeac03e58032e3f5cca10104f95d7a0ddc0bd3f907cb` |

The installed libc reports glibc 2.39, package `libc6 2.39-0ubuntu8.13`, and GNU
build ID `36332baa6d9a6dea0fc8a69c4fabb902da2741ed`. `capture.py` records
clean-environment loader `--list` resolution of the exact monitor to those
libc/loader bytes. The monitor's sole `DT_NEEDED` entry is `libc.so.6`. No
matching live monitor existed during the capture, so this is a file-resolution
observation rather than a live GOT or process-memory binding.
The capture record is trusted observational provenance, not an authenticated
attestation of host execution.

No live relocated addresses are recorded. The receipts may contain static ELF
symbol values and relocation offsets, and the private solver models contain
arbitrary symbolic counterexample values. Those are not captured live
addresses. Absolute input paths are removed from the public proof receipt.

`elf.py` reads actual `PT_DYNAMIC`/`PT_LOAD` tables, binds symbol/version metadata
to loader tags, reads RELA and RELR entries, checks that the selected code has no
dynamic relocation, and verifies the monitor's versioned `JUMP_SLOT` imports.
The errno accessor and wait4 error path load the same `R_X86_64_TPOFF64` slot.
That relocation identifies the four-byte `errno@@GLIBC_PRIVATE` TLS symbol at
module offset 16, within the actual `PT_TLS` allocation. Section names alone
are not treated as authoritative loader metadata.

This metadata check is not a proof of dynamic loading or symbol lookup. It
does not remove interposition, audit, preload, loader, or environment assumptions
from a future live deployment. A different monitor/libc/loader is rejected and
requires review and a new pin, rather than silently reusing these results.

## Explicit premises and trusted code

The proof assumes normally completing x86-64 user-mode steps, valid mappings
for each accessed byte, stable code and loader data, compatible CET execution,
and no asynchronous signal or concurrent interference during the modeled
sequence. Page faults, hardware faults, self-modifying code, speculation and
the processor implementation are outside this instruction model.

The loader/TLS premise is stated as initial memory: the `TPOFF64` slot contains
the module's TLS displacement plus the independently obtained `errno` symbol
offset; `FS:0` contains the thread self pointer; and `FS` has the corresponding
base. This supplies setup facts, not a returned-register fact. Stack, TLS slot,
TCB self pointer, errno object and threading flag are pairwise disjoint in the
model, and the incoming stack has the System V call alignment.

The syscall boundary is explicit. A normally returning syscall may supply any
`RAX`, any `RCX` and `R11`, and arbitrary memory except for the preserved return
stack word and the loader TLS-offset slot. It preserves the other general
registers and FS base. Consequently the model permits arbitrary status/rusage
output and does not smuggle in successful waiting, reaping, interruption or
error behavior. The postcondition relates the libc's memory to that arbitrary
syscall-output memory and derives only the subsequent errno store. Kernel
process semantics, scheduling and signal handling need separate composition.

The rejecting Python decoder/interpreter, ELF reader, SMT encoding, Z3 binary,
Python runtime and operating environment remain trusted. This is a translation
validation check against a small declared instruction model, not a proved
general x86 interpreter or a native AnTT theorem. Arithmetic flags are modeled
only where branches use them; no general flags-preservation theorem is claimed.

Input, script, solver and generated-query fingerprints are checked before and
after solver execution and again before success. Symlink targets are bound.
These are before/after observations, not immutable execution snapshots; a
transient change restored between observations is outside their guarantee.

## Reproduction

On the host with the exact deployed files, capture to a fresh private directory:

```sh
python3 -B capture.py --out /private/libc-capture
```

The capture produces `monitor.elf`, `libc.elf`, `loader.elf`, `capture.json` and
`input-manifest.json`. Copy these verified bytes to the proof host, preserving
their hashes. There is no installation or network dependency in the checker.

Run with the exact reviewed Z3 binary and a fresh output directory:

```sh
python3 -B check.py --inputs /private/libc-capture \
  --solver /path/to/z3 --out /private/libc-proof-run
LIBC_PROOF_INPUTS=/private/libc-capture python3 -B -m unittest -v test_check
```

Z3 runs one process at a time with a real 1 GiB `RLIMIT_AS`, a 20-second CPU
limit and 20-second subprocess timeout. No heavy compiler or core build is
started. A failure or unknown result prevents `status: passed`; the output
receipt records failure. Keep raw captured ELF files and logs private rather
than committing them to the public repository.

The checker runs twelve mutation queries. Eleven give counterexamples within
the modeled instruction semantics. They cover wrong TLS arithmetic,
the wrong TCB displacement, confusing a GOT slot's address with its contents,
a forbidden memory write, incorrect stack adjustment, an incorrect argument
clear, a shifted jump target, a wrong syscall number, a wrong error threshold,
and incorrect errno negation/address. The twelfth, an inverted threading guard,
makes the unsupported cancellation path reachable and must produce a
satisfiable scope-escape rejection. It does not establish that the real
cancellation implementation violates the libc return contract. The raw receipt
retains all twelve SAT mutation queries under `semantic_negative_controls`;
the public summary distinguishes the eleven modeled counterexamples from this
one scope control. Three whole-file controls change bytes
outside all selected function bodies, including symbol and TLS relocation
metadata, and must fail the pin before extraction. A fourth control checks
unsupported-instruction rejection. The unit tests exercise those binding
gates, persistent mutations, identical-byte symlink retargeting, generated
query mutation during a synthetic solver call, and a real PATH-shadowed solver
execution. The solver always executes through its exact bound absolute path.
These tests do not replace the
real SMT refinements.

## Composition still required

These results reduce the assumed libc behavior for the selected single-thread
wait path. They do not establish that the running monitor is currently bound
to the observed files, that the threading premise holds at its call sites,
that Linux's wait syscall implements the desired lifecycle contract, or that
the complete compiled C/Rattle program refines its source. A whole-native
verdict must connect those premises to checked loader, runtime, compiler,
FFI, kernel and process-environment obligations. No percentage of libc, the C
compiler, Linux or the whole stack is inferred from these selected functions.

Primary ABI background: [System V x86-64 psABI source](https://gitlab.com/x86-psABIs/x86-64-ABI)
and the [published ELF x86-64 ABI specification](https://refspecs.linuxfoundation.org/elf/x86_64-abi-0.99.pdf).
The selected implementation facts are independently bound to the captured
installed ELF bytes and loader observation in `capture.json` and the generated
proof receipt; they are not inferred from a different glibc source release.
