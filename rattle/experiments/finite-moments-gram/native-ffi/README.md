# A checked C boundary for finite moments

The 14 [qualified functions](../native-qualification/moments.rt) now run through
a native x86-64 Linux shared library. The complete [pinned oracle](../oracle.py)
matched on **17,828 ordered signed-vector pairs with zero mismatches**. See
[the build and replay receipt](receipt.json), [the C smoke receipt](smoke.json),
and [the compiler's complete shared verdict sidecar](shared-verdict.txt).

### What the caller gets

`build.py` leaves the original source and contracts intact and appends
[14 total C exports](exports.rt.inc). A foreign caller cannot be assumed to
satisfy a Rattle precondition. Each wrapper checks its arguments before calling
the original function. The two postconditions establish the original result for
in-domain inputs and **UINT64_MAX** for everything outside that domain. A zero
predicate result means false. The scalar exports take and return unsigned
64-bit integers. All original results are smaller than the sentinel.

Use [moments.h](moments.h) from C. The [Python binding](binding.py) maps the
sentinel to `ValueError`, rejects integers that ctypes would truncate and
shifts each signed observation by 256. Raw scalar methods take shifted inputs.
Vectors have 0 to 64 integer entries in the inclusive range −256 to 256.

```python
from binding import Moments

m = Moments("path/to/moments.so")
x, y = (1, 2, 3), (5, 3, 1)
dx = m.scatter_numerator(*m.fold(x))   # 6
dy = m.scatter_numerator(*m.fold(y))   # 24
c = m.covariance_numerator(x, y)       # -12
assert m.gram_psd_gate(dx, dy, abs(c)) == 1
```

### Reproduction

Use Linux x86-64, Python 3 with assertions enabled (tested on 3.12.3),
`cc`, `nm` and a trusted checked Rattle cdylib toolchain. The release
compiler source pin is [8320c3e](https://github.com/Marxist-Leninist/rattle/commit/8320c3e803ed242f4a8eadffd26fbbf10d64704d).
The binary toolchain is an external prerequisite. Its root contains
`rattle-cdylib`, `core_fma/` (checked core and compilation artifacts),
`checked_logic/`, `verdict.hashes`, `logic_profile.json` (ordered
`logic` pairs of module name and path), `logic_sources/<module>/` and
`host_logic/`. Source paths are resolved inside the supplied root. The
build pins the compiler, checked core files, logic manifest and original
source hashes. The original executable-only compiler has a different hash.

Run these commands in this directory. The recorded build used one compiler
thread and a 12 GiB virtual address limit. The script creates a fresh
`moments-ffi-*` directory and prints its full path on the first line.

```sh
sha256sum -c SHA256SUMS
export RATTLE_TOOLCHAIN=/path/to/checked-toolchain
(ulimit -v 12582912 && python3 -B build.py)
out=/path/printed/by/build.py
python3 -B smoke.py "$out"
python3 -B replay.py "$out/moments.so"
```

The build already runs the full replay. The last command repeats it on the
same trusted image. The C11 smoke client checks 19 results, including
invalid inputs and overflow boundaries. Its runner verifies the exact
dynamic symbol set and checks the image against the build receipt.

### Evidence and limits

* The theorem and typing stages cover the original functions and the new
  wrappers. The executable verdict retained the 17 original comparisons
  and exited with 42. The compiler rejected four named false variants.
  These change the FFI count limit, square accumulation, scatter subtraction
  and Gram equality case.
* Object generation and both verdicts used `-O3 --no-fallback`. The script
  checks the complete diagnostic hashes, including the expected resource
  and specialization notes and the conditional shared verdict. Any new
  diagnostic fails the run, even on exit code zero. No optimizer table
  warning occurred here. This measures correctness, with no speed claim.
* The replay hashes the original source and reference counters. It records
  immutable inputs at the original cross-product call, forwards every call
  unchanged, checks the original output, and pins the ordered corpus digest.
  It made 1,949,361 calls into the final shared image for the original cases
  and controls. A separate 351 calls include 46 native domain rejections.
  The ledger counts identities separately from individual native calls.
* Native operations compute the moments, merges, scatter, signed covariance
  components, denominators and Gram decisions. Python coordinates iteration,
  compares direct pairwise differences and exact fractions, and checks the
  pooled identity and malformed controls. The example (2, 1, 2) passes the
  scatter check despite having no corresponding nonnegative integer vector.
* The shared verdict is conditional. It checks the intermediate program
  contracts and records the caller's ABI obligations. Its sidecar explicitly
  excludes the final executable from the theorem. The compiler, checker,
  machine model, linker, libc, loader, Python and foreign callers remain
  trusted as applicable. The replay is empirical evidence for the actual
  library. It establishes neither arbitrary-vector realizability nor a
  general theorem over real vector spaces.
