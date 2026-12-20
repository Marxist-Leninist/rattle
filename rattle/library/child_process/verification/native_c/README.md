# Final C wait/release byte validation

`check.py` symbolically validates the final x86-64 machine-code bodies of
`rt_child_wait` and `rt_child_release` in a supplied ELF. It uses the production
symbol bytes, their executable mappings, and their actual PLT relocation targets.
The installed monitor is parsed as data; this check does not execute or modify it.

This closes a specific compiler-output segment: the selected final C bytes satisfy
the independently implemented, reviewed source contracts under the assumptions
below. The complete production `linux.c` digest is pinned. That binding prevents a
changed translation unit from silently inheriting this source interpretation; a
hash is not a proof of C semantics or compiler correctness. The source-to-contract
mapping, Python validator, decoder, ELF reader and SMT solver remain trusted.

## Run and retained evidence

From the repository root:

```sh
Z3=/path/to/z3 python3 -B \
  rattle/library/child_process/verification/native_c/check.py \
  /path/to/final-monitor --output /path/to/new-output --negative-controls

Z3=/path/to/z3 python3 -B \
  rattle/library/child_process/verification/native_c/test_machine.py \
  /path/to/final-monitor
```

The output directory must not exist. Each run retains SMT-LIB queries, exact
solver output and `receipt.json`. Acceptance requires satisfiable assumptions and
an unsatisfiable counterexample query for each of three proofs. Solver failure,
timeout, `unknown`, contradictory assumptions and unexpected output fail closed.
The executable, solver and proof-relevant source files are hashed before the run
and rechecked before success. The receipt records the exact source and executable
digests, solver identity, obligations, cutpoint and import resolution.

For checked builds, call `check.py "$app" --output "$out/native-c"
--negative-controls` after constructing the final executable. Include this
directory's Python sources in the build's input-change guard. A build must require
successful exit and a passed receipt for that executable digest with negative
controls executed. An old receipt is evidence for its bound bytes, not approval
for a different executable or changed validator.

## The three universal obligations

| Proof | Entry states and obligation |
| --- | --- |
| Release entry | Every signed 32-bit descriptor and arbitrary other incoming register values. A negative descriptor returns without calling `close`; every nonnegative descriptor, including zero, makes exactly one tail call to the resolved `close` import with the original descriptor. Normal return preserves the SysV saved registers and caller return address. |
| Wait entry | Every signed 32-bit PID and poll value. A nonpositive PID returns `-EINVAL` without `waitpid`. A positive PID establishes the loop invariant before the first foreign call. Poll is normalized to zero or `WNOHANG=1`. |
| Wait iteration | An arbitrary state satisfying the invariant, with arbitrary volatile registers, flags and other memory. One symbolic `waitpid` result either produces the specified return or reestablishes the invariant at the retry cutpoint. |

For wait, the reviewed contract is:

* A zero `waitpid` result returns zero; this result is permitted only with polling.
* An error with `errno=EINTR=4` retries. Any other error returns `-errno`.
* A positive result with `status & 127 == 0` returns
  `1 + ((status >> 8) & 255)`.
* A positive result with low status bits from 1 through 126 returns
  `256 + (status & 127)`.
* A positive result with low status bits 127 retries. Status is otherwise an
  arbitrary 32-bit value, so no sample fixture or restricted status list supplies
  the universal proof.

The loop invariant holds the original positive PID, normalized poll flag, private
frame addresses, saved register values and original return address. There are
two reviewed wait layouts. The protected layout keeps the original TLS canary
at entry RSP−32, with status at RSP−36. The 126-byte variant with a leading
invalid-PID test has no canary instructions. It uses RSP−28 for status and
must preserve all twelve private bytes between RSP−40 and that slot across
retries. The selector checks symbol length, the exact fixed prologue, the
cutpoint and absence of TLS and stack-store instructions before choosing that
variant. It never infers the expected slot from the address or load being
proved. Both layouts retain the same PID, poll, frame, status decoding,
saved register, return-address and retry contracts. Each receipt identifies
the selected slot and canary presence.
The initial proof establishes it. The iteration proof begins with every state
described by that invariant, checks each branch and proves preservation on every
recognized backedge. This is induction over arbitrary finite retry histories,
not a fixed unroll count. It gives partial correctness: whenever a finite history
returns, the return contract holds. It makes no termination, fairness or maximum
retry claim. Unrecognized cycles and control transfers are rejected.

## Executable and instruction interpretation

`machine.py` decodes every byte in each selected ELF symbol, including padding,
using a deliberately small rejecting instruction subset. It symbolically models
64/32/8-bit register writes, arithmetic flags, signed and unsigned branches,
little-endian byte-array memory, stack operations and the stack-canary checks.
Unsupported instructions, operand forms, branch destinations or control-flow
shapes are rejected. There is no disassembly-text pattern acceptance fallback.

The imported function is determined from the actual PLT instruction bytes and
`R_X86_64_JUMP_SLOT` record. The relocation, dynamic symbol and string tables must
have file mappings consistent with `PT_LOAD`. Their addresses and sizes must
match the real `PT_DYNAMIC` tags, including `DT_JMPREL`, `DT_PLTRELSZ`, `DT_PLTREL`,
`DT_SYMTAB` and `DT_STRTAB`. The lazy-binding index and jump to the resolver entry
are checked. An unchecked section named `.rela.plt` cannot stand in for a different
table used by the loader.

## Explicit external assumptions

1. The process uses the modeled x86-64 SysV ABI and ordinary normal calls/returns.
   The entry stack is correctly aligned, has valid readable/writable private
   storage through the modeled frame and a valid caller return address. The
   canonical low-half address restrictions and 512-byte modeled stack window are
   explicit SMT assumptions. Page faults, hardware faults, CET state and other
   exceptional machine behavior are outside this model.
2. The loader maps the checked ELF bytes as described by its program headers,
   applies the checked relocations and binds the named imports to implementations
   satisfying these contracts. No interposition, code modification or GOT
   corruption changes them. The dynamic linker, lazy resolver and libc code are
   not themselves proved here. The PLT checks establish the requested binding
   metadata, not the correctness of the eventual implementation.
3. `waitpid` receives the original positive PID, a valid pointer to the private
   status slot and options zero or one. On normal return it produces that PID,
   `-1`, or zero when polling. A positive result writes an arbitrary 32-bit status;
   an error supplies `errno` in 1 through 4095. `__errno_location` returns the
   stable, aligned, valid per-thread errno pointer and preserves that errno value.
   The pointer is disjoint from the modeled private frame.
4. Foreign calls preserve the SysV callee-saved registers and caller's live
   private frame, except the specified status write. They may freely change
   volatile registers, flags and every memory byte outside that live frame.
   The symbolic model havocs those other bytes. It forbids relying on stack bytes
   below the call's stack pointer after a foreign call. A tail call to `close`
   returns normally with the caller's return address and preserved saved
   registers; the ignored close result may be arbitrary.
5. The TLS canary is stable for the duration of the call and is not corrupted.
   No signal handler, cancellation, unwinding, concurrent writer or reentrant
   callback modifies the private frame or errno between the modeled operations.
   Blocking and scheduler behavior may produce any finite sequence of permitted
   external outcomes. Their implementation and progress are not proved.

## Negative controls and regression tests

The seven semantic controls mutate a copy of the real executable in memory. Each
must produce a satisfiable counterexample for the particular intended property,
not merely fail an unrelated byte-admission check:

| Semantic mutation | Required failed property |
| --- | --- |
| Skip `close(0)` | Correct release dispatch for every descriptor |
| Add two to the exit status | Exact wait return encoding |
| Add 257 to a signal number | Exact signal return encoding |
| Remove errno negation | Correct sign of a non-EINTR error |
| Retry error five instead of EINTR | Correct retry condition |
| Invert the poll normalization | Correct initial loop invariant |
| Pass a different PID register | Correct foreign-call arguments |

Three separate structural controls redirect the wait JUMP_SLOT import, redirect
the loader's `DT_JMPREL` table, and introduce an unsupported instruction. These
must reject for the expected structural reason. `test_machine.py` additionally
checks PUSH/POP RSP instruction semantics with universal SMT queries, rejects a
branch into an operand and an unaccounted cycle, checks a bad lazy-binding index,
and demonstrates that inconsistent assumptions cannot earn a successful verdict.
Two more regressions require semantic counterexamples for passing a status
pointer into saved RBX and loading status from the other layout's slot.
Its small instruction sequences are interpreter regressions, never evidence that
the production functions satisfy their contracts.

## Coverage and remaining boundary

The receipt reports function entry addresses, symbol lengths and digests, plus
the union of instruction address intervals with satisfiable path guards. Those
intervals exclude unreachable padding and the proved-unreachable stack-failure
call. Entry and iteration overlap is counted once in the combined union. The
reachability queries and their per-instruction answers are retained separately.

For the checked candidate ELF with SHA-256
`8c9105dd283c8dbe5e58f7ec78d5c9696b89cd08a24d06ada9e5333978f95131`,
the selected symbols are 185 of the 1,076 bytes in the four exported C bridge
symbols (17.1933%) and two of those four functions (50%). These are explicitly
bounded coverage counts. They are not percentages of overall system correctness.
The byte count includes decoded symbol padding; the separately reported reachable
instruction union is 161 bytes (14.9628% of the same C-export denominator).
See [the coverage snapshot](../COVERAGE.md) for its non-overlapping ranges.

This check does not prove `rt_child_spawn`, `rt_child_stop`, full Rattle wrapper
transitions, the general compiler, libc, the allocator/runtime, signal delivery,
concurrent kernel execution, scheduling or Linux machine-code behavior. It does
not turn the separately checked source propositions into a single fully composed
whole-native theorem. `whole_native_verdict`, `general_compiler_theorem`,
`libc_proved` and `kernel_proved` remain false, and no overall proof percentage is
invented.
