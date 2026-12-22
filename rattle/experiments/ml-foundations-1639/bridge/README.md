# Read a sealed FP32 window as BF16 from Python

The reader converts up to 4,194,304 little-endian binary32 words in one call.
The file can be larger than memory. The caller chooses a byte offset and a count
of elements. The result is a Python unsigned-short array of BF16 bit patterns.
Offsets can be unaligned, so the raw region can follow a file header.

The Python call enters a C loop that operates on an immutable snapshot. Rattle
checks the requested interval against the signed file-offset limit. The Linux
shim checks the interval against the actual size on the open descriptor. It
copies just that interval, applies and verifies four seals, then maps it
read-only. Conversion uses the existing Rattle rounding code with two independent
32-bit arguments. An odd tail converts with a zero partner. All input NaNs map
to the canonical BF16 quiet NaN 0x7fc0.

## Run

Use Linux x86-64, Python 3.11 or later, a C compiler, and a matching Rattle
compiler and library. From this directory, set RATTLE_BIN to the absolute path
of the bootstrapped compiler and RATTLE_ROOT to the checkout's rattle directory.

```sh
set -eu
bash build.sh out
out/exhaustive
python3 -B test.py out
python3 -B benchmark.py out
out/exhaustive --full
```

The destination must be new. The last command can take several minutes on one
CPU. The Python tests use temporary synthetic data, including a sparse file
that crosses 4 GiB. They also check the original whole-file API, odd tails,
range errors, descriptor lifetime, maximum window size, and source truncation.

## Proof and test coverage

The Rattle theorem and typing checks cover the rounding increment and range
predicate under the existing core contracts. Run `python3 -B prove.py` with the
proof environment described in [the scalar example](../ffi/README.md).
The shared link uses `--unproved`. The proof does not cover specialisation,
code generation, the full cast, the ABI, C, Python, or Linux file operations.

The exhaustive checker compares each of the 4,294,967,296 binary32 patterns
in both positions to a separate bias-and-shift implementation. Each value
is paired with its bitwise complement, so the sweep covers each input in
each position, leaving most possible pairs untested. The independent Python
tests pair boundary values with each other and also check random pairs.
The widening check covers all 65,536 BF16 patterns.

[The packed input regression](regression/packed_input.rt) contains a separate
experimental ABI. On the tested compiler (SHA-256 prefix 31a995f7e315), passing
two packed words in a single 64-bit argument caused three incorrect results at
-O3. The baseline returned the expected bits. For example, 0xffffffff00000000
should produce 0x7fc00000 and returned 0xffff0000. The working bridge passes
two 32-bit arguments. Recheck the original failure after building the bridge
with `bash regression/reproduce.sh out probe`. Exit 0 means both builds matched,
1 from the checker signals an optimised mismatch, and 2 signals a baseline
mismatch. This probe is isolated from the working library.

## Limits

Only use stable, trusted regular files. The last path component cannot be a
symlink. The 16 MiB bound applies to the input window per call. Output storage
is separate. The reader copies bytes and does not load an entire model at once.
It does not parse a model format. Do not expect a consistent model version
across different reads of a changing file. File metadata comparisons can catch
some changes during the copy and cannot establish atomic capture.

The benchmark times ten alternating warm-file trials per path on identical
synthetic input. The reference reads the file and invokes the same Rattle
function from Python for every pair. The bulk path includes opening, copying,
sealing and converting the window. The comparison measures call overhead and
loop placement. It gives no estimate of model inference speed or cold-disk
throughput. No GPU, model, trainer or live service is involved.
