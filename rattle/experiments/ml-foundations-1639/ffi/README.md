# Scalar Rattle core, called from Python and C

This opt-in Linux x86-64 example separates a Rattle theorem from its foreign
calling boundary. Four 32-bit unsigned inputs arrive as scalar C ABI values.
The Rattle export widens them to 64 bits and calls the exact source proved in
`ffi_core.rt`. The theorem states that the sum is exact and is at most
17,179,869,180. The wrapper does not accept pointers, allocate shared memory,
share mutable application data, or require Python at build time.

**The shared object is built with `--unproved`.** The checked theorem covers
the core source under its declared bounds and the Rattle model. It does not
cover the C export, specialized machine code, dynamic linker, interpreter,
machine, external caller, or a PyTorch integration. Python validates input
types and ranges before ctypes can silently truncate them; C callers must
use the declared ABI types. These integration checks do not replace a proof.

## Build and test

Use a bootstrapped Rattle compiler and matching checkout, a Linux x86-64 CPU
with the compiler's required ISA extensions, a C compiler and Python 3.11+.
Do not use this experiment in production. In a disposable directory:

```sh
export RATTLE_BIN=/absolute/path/to/rattle
export RATTLE_ROOT=/absolute/path/to/checkout/rattle
bash build.sh out
python3 -B test_scalar_ffi.py out/libffi_example.so
cc -Wall -Wextra -Werror test_scalar_ffi.c -Lout -lffi_example \
  -Wl,-rpath,'$ORIGIN' -o out/test_scalar_ffi
out/test_scalar_ffi
```

The Linux check returned 5,392 Python comparisons, 20 Python wrapper
rejections and two independent direct C calls, all passing. A deliberately
wrong core that adds the first pair twice retained the original contract and
was rejected by the prover.

## Recheck the proof

Use the matching fork's checked logic and core proof inputs. Set
`RATTLE_PROOF_SOURCE` to the full proof-source checkout root and
`RATTLE_CORE_CACHE` to the directory containing `checked_logic` and
`core/core.rti`, `core/core.rtc`, and `core/core.contracts` (with their
required companion files). The existing fork helper prepares the logic
arguments; set `RATTLE_PROOF_HELPER` explicitly if the example is outside
the repository tree. With those inputs and `RATTLE_BIN` set, run
`python3 -B prove.py`. It performs both theorem and typing checks and
prints the relevant hashes. It does not issue a verdict on the shared object.

The end goal is still a machine-checked composition from the C-call
semantics and concrete calling convention to the proved core, then a
separately stated contract for the host and its packaging.
