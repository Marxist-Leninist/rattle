# Huber arithmetic on Turing GPUs

This CPU reference follows the three arithmetic instructions in the
[Rattle Huber gradient kernel](https://github.com/Marxist-Leninist/rattle/tree/c2a8efcc64ccfcf13ff7ef9b922edff8a0cd19d2/experiments/rattle-sm75-huber-gradient-20261226).
For finite binary32 inputs, it subtracts the target from the prediction and
clips the rounded residual to the interval from `-delta` to `+delta`.
The threshold must be positive and finite.

## Reproduce

With Python 3.10 or later and NumPy, run the following in this directory.

```sh
python3 -B check.py
```

The [instruction fixture](instructions.hex) contains the first 17 little-endian
instruction words, 16 bytes per line, of the emitted kernel. To use a fresh
build, give `check.py` the path to `huber.cubin`. The check requires the same
image digest as the original GTX 1650 run and verifies the extracted slice.
No GPU is needed for the CPU replay.

[oracle.py](oracle.py) uses integer multiples of the smallest subnormal,
$2^{-149}$, to obtain the exact sum before rounding once to nearest with ties
to even. It tracks the sign of zero, significand carries and overflow to
infinity. The following clamps can turn an overflow back into a finite result.

| Slot | Instruction | Decoded behaviour |
| --- | --- | --- |
| 12 | FADD | Negate the target operand and add it to the prediction |
| 13 | FMNMX | Select the maximum with the lower bound at constant offset 0x178 |
| 14 | FMNMX | Select the minimum with the upper bound at offset 0x17c |

The decoder fixes the surrounding instructions, registers and scheduling
bits. It interprets the operand sign, flush-to-zero flags and choice of
minimum or maximum in these three slots. This narrow model excludes NaN
inputs and cannot decode arbitrary SASS.

## Checks and limits

The [arithmetic receipt](reference.json) records 380,055 comparisons from
the earlier hardware test's input generator and 73,654 additional comparisons.
They include cancellation, signed zero, subnormals, rounding ties, saturation,
overflow and random finite bit patterns. All 453,709 results matched NumPy
bit for bit. The check also rejects ten invalid input combinations.

Flipping each of the 2,176 bits individually produced six supported changes
with a numerical counterexample for each. The remaining 2,170 changes were
outside the decoder's grammar. These counts overlap the separate image check
in the memory experiment and must not be added to it.

## Combine arithmetic and memory

First build the [Rattle lane model](../sm75-lane-memory/README.md).
Supply its trusted local shared library, with its build receipt alongside it.

```sh
python3 -B compose.py /path/to/checked-build/lanes.so
```

The [integration test](compose.py) runs 51 complete grids through the five
Rattle exports. It checks every instruction slot for all 25,281 active and
3,519 inactive lanes. It also checks addresses, the output word, neighbouring
words and padding. [All 489,600 event checks passed](integration.json).

These are executable comparisons. The AnTT proofs cover the lane model.
There is no general proof of floating-point execution, scheduling, the
foreign interface or the physical GPU here.
