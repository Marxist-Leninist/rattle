# Portable bfloat16 conversion prototype
Convert IEEE binary32 bit patterns to bfloat16 with round-to-nearest ties-to-even, and expand bfloat16 bit patterns to binary32 by zero-filling the low bits. Narrowing canonicalizes NaNs to quiet 0x7fc0. Signed zeros and infinities are preserved. This is a bit-conversion library, not a new MIR type or native bf16 arithmetic.

`bf16_bridge.antt` checks the rounding-increment contract. The checker accepted theorem and typing and rejected a mutant that rounded all halfway inputs upward. The final native executable was built separately with `--unproved` and compared with an independently formulated integer reference on 524,288 boundary vectors and 65,536 round trips (all bf16 bit patterns).

```sh
RATTLE=/absolute/path/to/compiler RATTLE_LIBRARY=/absolute/path/to/rattle/library bash test.sh /absolute/path/to/new-fixture
```
