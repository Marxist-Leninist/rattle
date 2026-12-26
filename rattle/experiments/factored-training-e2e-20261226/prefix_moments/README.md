# Checked array-prefix provenance for exact moments

This component fills the input-provenance gap between an actual bounded array
and the existing finite-moment algebra. It validates an input prefix, computes
its count, sum and sum of squares, and proves those outputs equal the existing
AnTT finite-list definitions. It does not accept caller-supplied aggregate
values as a substitute for reading the array.

## API and exact contract

```c
uint8_t rattle_prefix_moments(const uint16_t input[64], uint64_t n,
                             uint64_t out[3]);
```

The function returns one exactly when `n <= 64` and every value in the prefix
`input[0:n]` is at most 512. On success it writes:

| Output | Meaning |
|---|---|
| `out[0]` | `n` |
| `out[1]` | The exact sum of the first `n` observations |
| `out[2]` | The exact sum of their squares |

It also proves `out[1]^2 <= out[0] * out[2]`. The proof uses the existing
`weighted_mean_square` theorem over the actual prefix, with unit weights.
The loop invariant records both exact prefix values, accepted input bounds,
the output frame, and bounds sufficient to exclude machine-integer overflow.
Its decreasing measure proves termination.

On any rejected length or value, the function returns zero and leaves **all
three output words unchanged**. Values beyond the requested prefix are ignored.
An empty prefix succeeds and returns three zero words. An input array can
represent signed observations from -256 to 256 by adding 256 first; performing
that translation and interpreting translated statistics remain the caller's
responsibility.

C callers must provide valid, aligned arrays for their full declared extents,
with no overlapping input/output storage and exclusive mutable output access.
The Rattle reference contracts do not turn arbitrary foreign pointers into
safe pointers. The included header describes the same ABI.

## Existing mathematics reused without changes

`inputs/antt/finite-moments/src/Lib.antt` is a byte-identical snapshot from
`Marxist-Leninist/rattle`, commit
`2de000434d62031fcda40e1eca58d06e13cef068`, path
`antt/finite-moments/src/Lib.antt`. Its SHA-256 is
`ac1bdcb39b66d6ee4f385aefa559f05cc75003f0166e12364cf37261098af2bf`.
The checked build mounts that exact source as `specs.Moments` and checks it
along with this crate. This keeps the retained toolchain's logical-library
manifest unchanged while checking the imported mathematics as source.

`specs/Prefix.antt` provides the small composition lemmas: reading an indexed
value, empty and extended prefix totals/squares, prefix length, unit-weight
mass, bounded-prefix extension, and the Gram inequality obtained from the
existing finite-list theorem. No second proof of Cauchy or variance is added.

## Qualification

The 11-stage checked build passed: interface, codegen interface, contracts,
theorem, typing, bodies, export, object, imports, shared image and verdict.
The theorem reads its **exact own exported `.contracts` file**, so the exported
interface has explicit proof provenance. Compilation uses `-O3 --no-fallback`,
one checker thread and no `--unproved` step. No new axioms are declared.

The native replay passed **58,157 calls**, with exact Python-integer sums and
squares as an independent oracle. It covers every accepted value at every
array position, all 65 prefix lengths for constant arrays, 20,800 invalid-value
boundary cases, 39 invalid `uint64_t` length cases, and 4,096 seeded mixed
arrays. All checked input bytes and output canaries remained unchanged;
rejected calls preserved all output words. The Gram inequality was checked
for the 46,786 accepted cases.

Four executable-body mutants are checked against the unchanged original
source contracts, specifications, invariants and exported contract artifact:
adding one to each sum contribution, accumulating `x` instead of `x*x`,
accepting 513, and modifying output on rejection. Exact results and failed
goal names are in `build/mutant_verification.json`.

These are correctness qualifications, not performance measurements. No
throughput ranking is inferred. The qualification index is 100 for the
candidate only after all required gates pass; a deliberately faulty mutant
receives zero when its unchanged proof gate rejects it.

## Reproduction

The retained qualified toolchain defaults to
`/opt/sg-private/rattle-verified-toolchain-20261226`. Its compiler is pinned to
SHA-256 `e3139e4e16e06c7e297405d232fd7d6b14137e4082320cf549ba79e213cd67ae`
from compiler source commit `8320c3e803ed242f4a8eadffd26fbbf10d64704d`.
The package requires that toolchain's core artifacts, checked logic, source
logic profile, host logic and hash manifest; it does not silently download or
replace dependencies. `RATTLE_VERIFIED_TOOLCHAIN` may point to an equivalent
retained installation. `RATTLE_MOMENTS_LOGIC` can select the source directory
containing the pinned moments `Lib.antt`.

From a fresh source copy, on an available CPU (CPU14 was used here):

```sh
python3 build_checked.py --cpu 14
python3 tests/verify_native.py
python3 tests/verify_mutants.py
```

The build caps virtual address space at 12 GiB, compiler CPU time at 600
seconds and numerical-library thread counts at one. O3 reserves sparse
virtual tables, so the virtual limit is larger than physical working memory.
The mutant script refuses to overwrite an existing mutant directory; use a
fresh source copy for a fresh run. A standalone explicit build recipe is
provided; no untested Bazel target is advertised.

## Scope and trust boundary

The checked claim covers this bounded, nonnegative integer accumulator and
its exact relationship to the list formulas. It does not establish arbitrary
real arithmetic, floating-point behavior, an AI training kernel, or the
correctness of every downstream moment composition. The theorem is about
the Rattle program in its formal model. The native verdict retains the
compiler's stated trust in the backend, linker, libc and other image code;
it does not provide a theorem of the final physical executable. Native
oracle checks are additional empirical evidence, not a replacement for that
scope. No cryptographic or lattice algorithms are developed here.

The private package retains sources, exact dependency snapshot, build
artifacts, native library, logs and receipts. `public_allowlist.txt` selects
source, specification and receipt files suitable for the public fork.
