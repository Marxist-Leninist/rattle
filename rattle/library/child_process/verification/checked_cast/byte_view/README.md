# Checking a writable byte view

This is an independent mathematical check of three requirements for a nonempty aligned view of initialized `u8` storage as little-endian `u16` words. The requirements cover byte ownership, value validity and write-back. The model includes zero-length slices and an odd-address fallback. It places no small test bound on the slice length.

## Result

Z3 4.13.3 found no counterexample to any of 12 laws. Three example configurations were satisfiable, including an odd starting address and eight bytes that yield one prefix byte, three words and one suffix byte. Five faulty alternatives were satisfiable. Five edits to the actual definitions also triggered counterexamples to their designated laws. The two sets exercise the same five defects.

| Obligation | What is checked |
| --- | --- |
| Split geometry | The middle begins at an aligned address whenever a run exists, has the exact byte extent and fits the original address and size bounds. No alternative aligned start fits more words. |
| Byte ownership | Each output byte maps into the input, each byte has a unique owner among the three views, and every input byte is covered. The model gives each source byte a unique key within one fixed allocation. |
| Shared access | Pairing then splitting any two valid bytes preserves both values. Each word lies at an aligned address inside the allocation. |
| Mutable access | Every future word is representable by two bytes. A store changes only its two byte positions. No other word changes. |
| Closing the loan | Prefix, middle and suffix are arbitrary independent final arrays. Reconstruction retains both final outer views and every valid final word. It does not rely on the initial contents still being present. |

## Replay

Python 3 and the shared library `libz3.so.4` suffice. The runner needs no Python packages. From this directory run

```sh
python3 -B verify.py --check-receipt receipt.json
```

To check the exact reviewed source files too, pass the compiler source directory that contains `library/` and `logic/`.

```sh
python3 -B verify.py --check-receipt receipt.json --rattle /path/to/repo/rattle
```

The solver's 20 unmutated queries are also standalone SMT-LIB. Running `z3 byte-view.smt2` should print three `sat` answers, twelve `unsat` answers and five `sat` answers. Each law asks for a violating assignment to arbitrary free constants. The Python runner separately changes definitions, reruns the model and requires a `sat` answer on a particular law for each edit. Solver timeouts and unknown answers on required checks cannot pass.

## Correspondence to the reviewed source

- `Target.antt` selects little-endian x86-64. `Value.antt` and `Layout/Scalars.antt` give the unsigned widths and alignments. `Bytes.antt` uses base-256 digits and reads least significant bytes first. The model assumes initialized integer bytes with no pointer payload.
- `Sequences/Slice.antt` defines `AreParts`. For a byte slice, the source base is positive, its end is below the address-space size and twice its length is also below that size. The model treats offsets as mathematical integers under these bounds.
- In `ptr/addresses.rt`, stride one and mask one select the first branch of `steps_to_alignment`. The low bit of the wrapping negated address equals its mathematical negation modulo two. In `slice/disjoint/alignment.rt`, the greatest common divisor of two and one is one. Thus each complete middle block consumes two bytes for one word, and the count cannot overflow. If no aligned position fits, there is no assertion about the addresses of the two independent empty results.
- The position map can support `recast_parts` and the byte interpretation of the middle view in `Alignment.antt`. The inverse map and the law for every replacement word provide the byte reconstruction function needed for mutable write-back. They do not provide a Rattle ownership entailment.

## Proof boundary

The input is one initialized byte allocation, with exclusive access assumed for mutation. The position map is a disjoint byte partition. Rattle's lifetime tokens, sharing permissions, alias rules, pointer provenance and tracker equations require additional proofs. Hashes identify the reviewed sources. Translation to SMT-LIB is manual. There is no automatic extraction or Rattle verdict for either generic wrapper here.

The shared wrapper still needs a type-specific transfer of the original shared middle. The mutable wrapper needs the corresponding forward ownership transfer and a restoration rule valid for every permitted final model. A separate simultaneous mutable loan to the same storage would violate exclusivity. In a Rattle proof the reverse rule can be retained as the extra resource of `mut_onto` until the loan ends, then combined with both enclosing split equations. The current `align_offset` contract also needs a result guarantee for a general proof. Equal size and alignment alone cannot ensure valid values for arbitrary types.
