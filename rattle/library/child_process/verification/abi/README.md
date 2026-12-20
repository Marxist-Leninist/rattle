# Checking the linked x86-64 code

These scripts read the final Linux PIE without executing it. They reconstruct
the four foreign calls and six lifecycle helpers in the baseline monitor.
Each supported instruction becomes a symbolic operation or a checked
structural condition. The decoder rejects other instruction sequences. A
compiler upgrade may require review even when the new code is correct.

Run these commands from the child process library. Set `Z3` to the solver
executable if it is outside PATH. The recorded run used Z3 4.8.12.

```sh
python3 verification/abi/check.py "$out/monitor" --emit "$out/queries"
python3 verification/abi/helpers.py "$out/monitor" --emit "$out/queries"
python3 verification/abi/negative.py "$out/monitor"
python3 verification/abi/helpers_negative.py "$out/monitor"
```

Each SMT-LIB query first checks that the input assumptions have a witness.
The second query asks for an input violating any postcondition. The required
answers are `sat` then `unsat`. A timeout, unknown result or missed negative
control fails the script. To check the same formulas again with CVC4 1.8,
run `cvc4 --lang smt2 --incremental FILE.smt2` on each emitted file.

## Foreign calls

[image.py](image.py) reads the unstripped ELF, identifies each wrapper,
adapter and veneer, and follows the import-table jump through an explicit
x86-64 relative relocation to the expected C symbol. This distinguishes
the veneer and the C function even though both have the same symbol name.

[check.py](check.py) models the register moves, spill slots, calls, returns,
stack alignment, guard branches and integer conversions. Input registers and
the upper half of the C result register are unconstrained. The C callee may
clobber caller-saved registers. The assembly must meet each of these contracts.

| Call | C arguments in register order | Return |
| --- | --- | --- |
| spawn | 64-bit byte address, 64-bit length, descriptor output address | signed i32 |
| wait | signed PID, signed polling mode | signed i32 |
| stop | signed PID, descriptor address, signed force flag | signed i32 |
| release | signed descriptor | void |

The checks include the alignment at foreign entry, defined reads of spill
slots, no reliance on a callee's dead stack storage, preserved return PCs,
restored stack and callee-saved registers. The C return is symbolic. The
[header](../../abi.h) checks the C prototypes and the [hosted
test](../../test_abi.sh) exercises real argument bytes and mutable outputs.

## Lifecycle helpers

[helpers.py](helpers.py) explores all 18 return paths in the six compiled
helpers. Z3 checks their result relations and mutable argument effects,
including the nested call from lose_ownership to take_fd. It checks all
signed 32-bit inputs for the three result decoders. Modelling the wait enum
uses its observed baseline representation. The tag occupies byte 0,
a u8 payload occupies byte 1 and an i32 payload begins at byte 4. Unspecified
padding is unconstrained.

The negative tests change only in-memory copies of the ELF. Eleven semantic
changes must produce solver counterexamples. A redirected relocation and
an unsupported instruction must each fail at the intended structural check.
The checks are independent of the Rattle theorem and typing steps.

## Trust and limitations

The proof assumes valid function entry, a word-aligned stack with at least
512 writable bytes below the entry stack pointer for these small frames,
a stack limit below that area, valid disjoint pointers, valid boolean inputs
and ordinary user-mode execution. The C callee needs its own stack budget
and must respect the ABI, including normal return without unwinding.
The algorithm trusts the selected symbol entries, instruction semantics,
the layout and argument conventions above, the loader applying the recorded
relocations, private stack memory and immutable code. The Python validator
and solvers are in the trusted base. It does not establish caller provenance,
all C machine code, runtime initialisation, system-call behaviour or a general
compiler theorem.

The Rattle source describes the [calling conventions](../../../../compiler/backend/abi/ffi/README.md),
[adapter code](../../../../compiler/backend/abi/ffi/adapters/src/code.rt),
[hosted table](../../../../compiler/backend/abi/ffi/hosted/src/table.rt) and
[limits of the backend theorem](../../../../compiler/backend/refinement/README.md).
