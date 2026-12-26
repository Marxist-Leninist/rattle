# Ordered embedding gradient scatter on x86-64 Linux

The change replaces one call to `np.add.at` in transformer backpropagation. Each
source row is accumulated into the selected destination row **in input order**.
Repeated indices and non-associative floating point additions make that order
important. All three arms use the same pair-row Rattle optimizer.

## Evidence and limits

Each of two single-thread CPU runs used a 393,472-parameter model, batch 8,
sequence length 64, width 256 and 768 updates for each of seeds 15321–15323.
Each comparison uses the order shown in `run.sh`. The timed region
starts at batch sampling and ends after the optimizer update. Initialization,
loading libraries and held-out scoring are outside that region.

The throughput index is 100 times the median of the three paired ratios of
NumPy training seconds divided by arm training seconds. Higher is faster.
Mean scatter time includes zeroing the destination and preparing indices.

The ranking uses the replay with the checked wrapper. The last column shows
the earlier direct-call result on the same three seeds.

| Arm | Checked index | Checked training seconds | Checked scatter ms/step | Original index |
| --- | ---: | ---: | ---: | ---: |
| Rattle | 106.22 | 92.1900 | 0.446 | 110.45 |
| C reference | 100.07 | 98.0953 | 0.463 | 113.35 |
| NumPy | 100.00 | 98.9294 | 4.354 | 100.00 |

Across both runs, 18 final parameter and optimizer state hashes and 54
held-out losses matched the [pair-row qualification](https://github.com/Marxist-Leninist/rattle/tree/0252360cccb5b9d4c309d0488aade649e5ca5336/rattle/experiments/factored-pairrows-training-qualified)
for their respective seeds. `expected.json` records the reference hashes and
losses. Check the portable wrapper replay and the original raw capture with
the following commands.

```bash
python3 check_results.py replication.ndjson
python3 check_results.py training.ndjson
```

Rattle finished faster than NumPy in all six paired observations. The native
arms exchanged places. Their checked scatter means differ by 0.017 ms while
their full steps differ by 2.56 ms. The machine had concurrent activity.
There was one run per seed per implementation with each interface. The
results support using native scatter in this CPU pilot. They do not establish
a general language ranking or a speedup on larger models or GPUs. The C
reference is a plain loop compiled with GCC. Its raw entry point assumes
valid buffers.

## Build and test

Use Python 3 with NumPy, GCC, binutils and the matching full Rattle core
(`core.rti`, `core.rtc`, `core.rtg`, `core.rto`). Set `RATTLE` to the absolute
compiler path and `RATTLE_CORE` to the absolute core directory. Run from this
directory with a fresh build path.

```bash
bash build.sh
python3 -B verify.py
python3 -B abi_checks.py
```

`environment.json` identifies the tested toolchain, inputs and binaries.
A separate build reproduced both original shared libraries byte for byte.
The comparison covered 160 cases per implementation and 6,948,352 float32
words across both. The tests also rejected 30 malformed wrapper calls,
17 malformed calls directly to Rattle and 7 altered training records.
The build uses `object -O3 --no-fallback` and `link --unproved`. These are runtime
checks. The native code, pointer validity, FFI and floating point equivalence
have no end-to-end proof here.

## Use in a training loop

Load once, then reuse the callable for each accumulation.

```python
import numpy as np
from ordered_scatter import load

add = load("build")
gradient = np.zeros((256, 64), dtype=np.float32)
indices = np.array([4, 1, 4], dtype=np.int64)
updates = np.ones((3, 64), dtype=np.float32)
add(gradient, indices, updates)
assert np.all(gradient[4] == 2)
```

Use disjoint, live and initialized NumPy buffers. Hold exclusive access for
the entire call. Supply contiguous aligned native float32 matrices, a writable
destination and a one-dimensional integer index vector. The wrapper checks
wide and signed indices before converting them to uint32. Each native call
validates the full index vector before writing. Rows and columns must be
1–65,535, updates 1–16,777,216 and each matrix at most 4 GiB. The wrapper
assumes valid backing allocations. Forged views and concurrent modifications
violate its contract.

## Repeat the training comparison

The portable replay uses the checked wrapper for both native arms and keeps
the optimizer libraries fixed. Set absolute paths in `RATTLE_DENSE_SO`
for the dense AdamW library and `RATTLE_PAIRROWS_DIR` for the directory
containing `librattle_factor.so`. Set `PAIRROWS_BASE` to the qualified
`base.py` linked above if it is absent from the sibling experiment directory.
Run `bash run.sh` with a fresh `replay` directory. Each arm runs in a separate
Python process with one BLAS thread. The run rejects incomplete or duplicate
records, invalid timings and mismatched reference states or losses.

The qualified base regenerates a corpus from local Python standard library
files, package licences and Python documentation. Paths affect the manifest
hash. Different files or numerical environments can change the states and
cause validation to fail. No corpus, checkpoints or compiled binaries are
distributed here.
