# Where a generic aligned cast can fail

The x86-64 scalar layouts in Rattle give `u8` and `bool` the same size and
alignment. The AnTT terms check that byte 2 is a valid encoded `u8` and that
decoding this byte as a Boolean yields `none`. A shared view of that byte
cannot be justified by alignment alone. In the other direction, a writable
byte view of a Boolean can store 2 and leave invalid Boolean storage.

The checked alternative copies one byte. The theorem covers both initial
Boolean values and all 256 byte values. Only 0 and 1 are written back.
A rejected write preserves the previous value. The executable runs four
examples. Neither generic slice wrapper acquires a contract from this example.
A general solution must establish valid reads and the resources for the
three disjoint pieces. A mutable interpretation must also be reversible
for every permitted write, preserving provenance and the enclosing loan.

Use an empty output directory and the successful fresh upstream profile
from the sibling `rattle_lifecycle` runner. From this directory run

```sh
ulimit -s 65536
python3 -B check.py --compiler "$COMPILER" --source-root "$ROOT" \
  --core-run "$CORE_RUN" --work-dir "$WORK"
```

The runner requires theorem, typing, a linked verdict and execution.
It also requires rejection of an invalid decoder, a write on failure,
an inverted write, and a false codec proof. The output receipt includes
the previous core receipt digest and the exact compiler commands.
