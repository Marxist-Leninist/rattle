# Checking the compiled integer arithmetic

For the exact [native FFI image](../native-ffi/receipt.json), Z3 found
**no counterexample in any of the 14 arithmetic bodies**. The check covers
all unsigned 64-bit scalar inputs, including those requiring the error
sentinel, under a restricted register-level model. The [receipt](receipt.json)
records the image SHA-256, entry addresses, 638 body bytes, 162 instructions
and 43 syntactic return paths. [GNU objdump output](assembly.txt) gives a
second view of these instructions. Its byte strings and instruction counts
were checked against the recorded bodies.

## Reproduce

Python 3 and the system Z3 shared library are enough to rerun the arithmetic
and its 14 one-byte mutation controls. The recorded solver was libz3 4.8.12.
No Python package or compiler bundle is required for this mode.

```sh
sha256sum -c SHA256SUMS
python3 -B check.py --leaves-only
```

To also verify extraction, provide GNU nm and the exact shared image from
the [native build](../native-ffi/README.md). This command reads the image
without loading or executing it. A different linker or build can change its
hash. Review any new image before qualifying it separately.

```sh
python3 -B check.py /path/to/moments.so > /tmp/moments-translation.json
diff -u receipt.json /tmp/moments-translation.json
```

## What is checked

1. [image.py](image.py) resolves dynamic symbols through executable ELF load
   segments, follows each relative-offset stub and jump, then checks every
   byte of the corresponding adapter against an arity-specific template.
   This checks the argument save/reload slots, runtime and overflow targets,
   direct call target, result handling and return sequence.
2. [model.py](model.py) decodes actual leaf bytes and builds a formula for RAX
   from System V argument registers. It follows both successors of each
   conditional jump. It refuses unsupported instructions, unavailable flags
   or registers, cycles, escaping branches and overlapping or uncovered
   bytes. The model includes unsigned carry/zero comparisons, wraparound,
   sign-extended immediates, zero-extension on the 32-bit scatter subtraction
   and partial-register writes to AL.
3. [contracts.py](contracts.py) states the desired arithmetic separately.
   A 65-bit merge test preserves carry. In the accepted domains, each
   scatter or covariance product is at most 2^30, each Gram product at
   most 2^60, and subtraction selects the nonnegative difference. Therefore
   these bounded results coincide with natural arithmetic.
4. [check.py](check.py) asks whether a return differs from the specification
   for **any** inputs. It requires UNSAT for every original body. One byte
   is then changed in each extracted code buffer. Each altered query must
   be SAT at its recorded concrete witness. Two extra in-memory ELF mutations
   corrupt a stub offset and an adapter instruction, and both were rejected
   by the structural checks. No damaged image runs.

These are per-image translation checks. They trust the model, hand-written
specifications, ELF interpretation, nm and Z3. The adapter check is structural.
The solver starts at the arithmetic body with the declared register inputs
and ends at RET. The runtime entry, stack, loader, relocations, foreign caller,
CPU implementation and general compiler correctness remain outside the proof.
The independent native [vector replay](../native-ffi/README.md) exercises
the live call path.
