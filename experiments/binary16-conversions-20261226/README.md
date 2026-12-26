# f16conv: IEEE binary16 <-> binary32 conversion on bit patterns, with machine-checked contracts

`f16conv` is a small library written in Rattle, a Rust-like language whose functions carry
contracts that a prover checks. It converts between the bit pattern of an IEEE 754
half-precision number (binary16) and the bit pattern of a single-precision number (binary32).
It works on unsigned integers only and uses no floating-point type.

| export (C ABI: `uint64_t f(uint64_t)`) | meant to return |
|---|---|
| `f16_widen(x)`     | the binary32 pattern of the binary16 pattern `x mod 65536` |
| `f16_narrow(x)`    | the binary16 pattern nearest to the binary32 pattern `x mod 4294967296`, ties to even |
| `f16_roundtrip(x)` | `f16_narrow(f16_widen(x))` |

The three exports have no precondition and are marked `#[total]`.

**What is claimed, in one sentence:** the contracts are proved about the source (the compiler's MIR) by the theorem stage; the built library is tested, not proved.

The file that the build writes next to the library says so in its own last line: "No theorem
covers the executable. It also trusts the backend, the link, libc and all other code in the
image."

The contracts state each result as integer arithmetic on bit fields. That this arithmetic is
the IEEE conversion (the words "pattern of", "nearest" and "ties to even" in the table) is not
part of what the prover checked. It rests on the tests described below.

## Why this exists

Upstream Rattle marks 16-bit floats as "Not modeled", so the library works on unsigned integers
only. 16-bit weights are common in machine learning, and code that loads or stores them needs
this conversion. This experiment implements the conversion on bit patterns, with contracts: the
contracts are written to fix every result exactly (that they do is tested, not proved), and
the result bits were compared with a processor's on every pattern.

## Who did what

Three separate runs of an AI agent (a language model) did the work. The builder and the
verifier worked with tools on one machine, called "the test host" here; the reviewer only read
their two reports.

- The **builder** wrote the generator, the source, the build script and the tests, and ran them.
- The **verifier** worked in its own folder. For its rebuild it copied only the source,
  `Lib.antt` and the generator, and it used its own build script. It wrote its own test
  programs, its own clause reader, its own hand-derived pairs and its own planted faults. It
  did not run the builder's test programs. Its verdict is "sound". `verifier/README.md` gives
  its counts and what it could not check.
- The **reviewer** was given the two reports as text and no access to the files. It read the
  two reports adversarially, did not doubt soundness, and judged the write-up not fit to
  publish until a list of corrections was made. This README is the builder's README with those
  corrections made, except one: the receipts were not regenerated (see "What the receipts
  record"). The corrections that were made are listed under "Errata".

The reports record no check by a person. "Independent" means a separate run with its own
scripts. Builder and verifier used the same host, the same CPU and the same toolchain binaries:
the verifier's rebuild shows that the build repeats there, not that a second compiler or prover
agrees.

## Result in short

| question | answer | how it is known |
|---|---|---|
| Do the three exports meet their contracts? | Yes, in the source: 61 clauses (15 + 43 + 3), no precondition, for every argument. | Proved by the theorem stage with the automatic tactic alone. Return code 0 in two builds of the delivered source by the builder (one of them from scratch) and in the verifier's from-scratch rebuild. |
| Is the built library covered by a theorem? | No. | The build's own statement, quoted above. |
| Does the library built by the pipeline return the same result bits as the processor? | Yes on every pattern: 0 differences in 65,536 + 4,294,967,296 + 65,536 comparisons, in the builder's run and again in the verifier's own run. | Tested, on one CPU. Flags and exceptions were not compared. Other rounding modes are not covered. |
| Does it agree with numpy? | Yes on everything compared. NaN inputs were left out. | Tested. For narrowing the comparison is exhaustive only for exponent fields 96..150. |
| Do wrong versions fail the prover? | Yes: 12 + 23 planted one-edit faults, all 35 rejected; 58 clauses with a falsified conclusion, all 58 reported open. | Tested. |
| Do the clauses allow only one result? | Yes for every pattern argument. | Tested (result +-1 by the builder; result +-1 and +-2 by the verifier) plus a short argument about intervals. Not a theorem of the prover. |
| Was anything weakened? | No clause that was asked for is missing or weaker. Some differ in form. | Builder's statement, checked clause by clause by the verifier. |

Source `src/f16conv.rt`: 714 lines, 40,234 bytes, SHA-256 `81c1f418b71a7da26b0aac5d8c84c1498fd4a29be44729b526ec8dcca2503e6b`.
Library `f16conv.so` (not in this bundle): 130,016 bytes, SHA-256 `bb28ca7e2ab2de15a1ba8894c70c6ca34722abc81819508a0e9e57f9e223fdf8`.

## Files in this bundle

Text only. The binaries and the prover's intermediate files and caches are not published; the
SHA-256 values of the build outputs are in `build/BINARIES.sha256`. `SHA256SUMS` lists every
other file of the bundle; check it with `sha256sum -c SHA256SUMS` in this folder.

`src/` - copied byte for byte from the builder's folder

- `f16conv.rt` - the library: 12 rounding helpers, the widening and narrowing helpers, the
  three exports and the self-test. Generated; do not edit.
- `gen_f16.py` - the generator. `python3 -B gen_f16.py` rewrites `f16conv.rt` byte for byte.
- `Lib.antt` - four lines; the last one switches on the automatic tactic. It contains no proof.

`build/`

- `build.py` - runs the nine stages, writes the receipts, runs the planted faults. Edited for
  publication (its first lines say how); the published copy has not been run.
- `toolchain.example.json` - template for the site file `toolchain.local.json` that `build.py`
  reads, with placeholders instead of the test host's locations.
- `build_receipt.json` - stages, return codes, seconds and the SHA-256 of every input,
  toolchain file and output, for the build in the builder's main folder.
- `clean_build_receipt.json` - the same for the builder's from-scratch build.
- `f16conv.so.axioms` - the text that the last stage writes next to the library.
- `BINARIES.sha256` - the SHA-256 of the nine build outputs.

`tests/` - the builder's tests

- `exhaustive.c`, `exhaustive.json`, `exhaustive.log` - the library against the processor's
  F16C instructions.
- `numpy_oracle.py`, `numpy_oracle.json`, `numpy_oracle.log` - the library against numpy.
- `contract_check.py`, `contract_check.c` (generated by it), `contract_check.json`,
  `contract_check.log` - do the clauses allow only one result?

`faults/` - the builder's planted faults

- `make_mutants.py`, `mutants.json` - the 12 one-edit faults.
- `mutants_receipt.json` - what the theorem stage answered for each.

`verifier/` - the independent verifier's own programs and results; see `verifier/README.md`.

## The specification

A binary16 pattern `h` has `s = h div 32768`, `e = (h div 1024) mod 32`, `f = h mod 1024`.
A binary32 pattern `b` has `s = b div 2147483648`, `e = (b div 8388608) mod 256`, `f = b mod 8388608`.

widen(h):

| case | result |
|---|---|
| `e = 0, f = 0` (zero) | `s*2147483648` |
| `e = 0, f > 0` (subnormal), `j` = position of the top set bit of `f`, so `2^j <= f < 2^(j+1)`, `j = 0..9` | `s*2147483648 + (103 + j)*8388608 + (f - 2^j)*2^(23-j)` |
| `1 <= e <= 30` (normal) | `s*2147483648 + (e + 112)*8388608 + f*8192` |
| `e = 31, f = 0` (infinity) | `s*2147483648 + 2139095040` |
| `e = 31, f > 0` (NaN) | `s*2147483648 + 2139095040 + 4194304 + (f mod 512)*8192` (quiet bit forced, payload kept) |

narrow(b):

| case | result |
|---|---|
| `e = 255, f = 0` (infinity) | `s*32768 + 31744` |
| `e = 255, f > 0` (NaN) | `s*32768 + 31744 + 512 + ((f div 8192) mod 512)` (quiet bit forced, top payload bits kept) |
| `143 <= e <= 254` (too big) | `s*32768 + 31744` |
| `113 <= e <= 142` (normal) | `s*32768 + (e - 112)*1024 + RNE(f, 8192)` (a carry up to 31744, infinity, is correct) |
| `102 <= e <= 112` (subnormal result) | `s*32768 + RNE(8388608 + f, 2^(126 - e))` (divisor `2^14 .. 2^24`) |
| `e <= 101` (too small) | `s*32768` |

`RNE(m, d)` for `d = 2^k`: with `q = m div d`, `r = m mod d`, `half = d/2`, the result is `q + 1`
if `r > half`, or if `r = half` and `q` is odd; otherwise `q`.

The specification was written to give the result bits of the instructions VCVTPH2PS and
VCVTPS2PH with round-to-nearest-even and exceptions masked. That it does so is not proved. The
exhaustive tests found no difference in the result bits, for every pattern, on the one
processor that was used. The instructions also set status flags; the specification says nothing
about flags.

## What is proved

The contracts are proved about the source (the compiler's MIR) by the theorem stage; the built
library is tested, not proved.

In detail: for `f16conv.rt` the theorem stage closed every goal with the automatic tactic
alone. According to the builder's README, the goals are each `ensures` clause on each path
through each body, the `requires` of each call of a helper, and that no `+`, `-`, `*` leaves
the range of a `u64`. The verifier saw open goals of three kinds: an `ensures` clause, a
callee's `requires` and an addition overflow. A goal that stays open stops the stage with
"has goals that its tactic doesn't prove". Nothing was proved by
hand: `Lib.antt` holds no answer to any goal, and the option `--unproved` was not used. The
stage returned 0 for this source in three builds: two by the builder (one of them from scratch
in an empty folder) and one from-scratch rebuild by the verifier.

`#[total]` is the toolchain's mark on a function; in the builder's words the three exports are
"total: no precondition, no panic, they always return". Like every other statement in this
section, that is a statement about the source.

Not proved, and not claimed:

- anything about the machine code in `f16conv.so`;
- that the formulas are the IEEE conversion, or what a processor returns;
- the self-test: `main` and the three test functions have no contract;
- status flags, exceptions, other rounding modes, stack use, speed.

### The 25 functions of the source

The file has 25 functions, 208 `ensures` clauses and 18 `requires` clauses; 21 functions are
marked `#[total]`.

| functions | what they are | `#[total]` | contract |
|---|---|---|---|
| `rne13`, `rne14`, `rne15`, `rne16`, `rne17`, `rne18`, `rne19`, `rne20`, `rne21`, `rne22`, `rne23`, `rne24` | rounding to the nearest multiple of one literal divisor `d = 2^13 .. 2^24`, ties to even | yes | `requires m < 16777216`; `low`: `result*d <= m + d/2`; `high`: `m <= result*d + d/2`; `tie`: if `m mod d = d/2` then `result mod 2 = 0` |
| `widen_normal`, `widen_subnormal`, `widen16` | internal helpers of the widening | yes | each has one `requires` and its own `ensures` clauses |
| `narrow_normal`, `narrow_subnormal`, `narrow32` | internal helpers of the narrowing | yes | each has one `requires` and its own `ensures` clauses |
| `f16_widen`, `f16_narrow`, `f16_roundtrip` | the three exports | yes | no `requires`; 15, 43 and 3 `ensures` clauses, listed below |
| `test_widen`, `test_narrow`, `test_roundtrip` | the self-test: each returns 0 only if every hand-made pair of one export is right | no | none |
| `main` | returns 0 only if the three test functions return 0 | no | none |

The builder's and the verifier's reports count 25 functions and name 22 of them. The three that
they do not name are `test_widen`, `test_narrow` and `test_roundtrip`.

### The contracts of the three exports

Each line of each table is one named `ensures` clause or a family of them, proved at the
theorem stage and printed again in `build/f16conv.so.axioms`. In the source the clauses are
written out with `/` and `%` of the argument `x` and with literal numbers (no variable power,
no bit operator). Clause arithmetic is over the natural numbers: nothing wraps, and `a - b` is
0 where `a < b`.

`f16_widen(x)`, 15 clauses, with `h = x mod 65536` and `s, e, f` the fields of `h`:

| clause | when | then |
|---|---|---|
| `case_zero` | `e = 0` and `f = 0` | `result = s*2147483648` |
| `case_sub0` ... `case_sub9` (ten clauses, one per `j`) | `e = 0` and `2^j <= f < 2^(j+1)` | `result = s*2147483648 + (103 + j)*8388608 + (f - 2^j)*2^(23-j)` |
| `case_normal` | `1 <= e <= 30` | `result = s*2147483648 + (e + 112)*8388608 + f*8192` |
| `case_inf` | `e = 31` and `f = 0` | `result = s*2147483648 + 2139095040` |
| `case_nan` | `e = 31` and `1 <= f` | `result = s*2147483648 + 2139095040 + 4194304 + (f mod 512)*8192` |
| `fits` | always | `result < 4294967296` |

`f16_narrow(x)`, 43 clauses, with `b = x mod 4294967296` and `s, e, f` the fields of `b`:

| clause | when | then |
|---|---|---|
| `case_inf` | `e = 255` and `f = 0` | `result = s*32768 + 31744` |
| `case_nan` | `e = 255` and `1 <= f` | `result = s*32768 + 31744 + 512 + (f div 8192) mod 512` |
| `case_big` | `143 <= e <= 254` | `result = s*32768 + 31744` |
| `case_small` | `e <= 101` | `result = s*32768` |
| `normal_base` | `113 <= e <= 142` | `base <= result`, where `base = s*32768 + (e - 112)*1024` |
| `normal_low` | `113 <= e <= 142` | `(result - base)*8192 <= f + 4096` |
| `normal_high` | `113 <= e <= 142` | `f <= (result - base)*8192 + 4096` |
| `normal_tie` | `113 <= e <= 142` and `f mod 8192 = 4096` | `result mod 2 = 0` |
| `sub_base` | `102 <= e <= 112` | `s*32768 <= result` |
| `subE_low` (eleven clauses, `E = 112 ... 102`, `d = 2^(126-E)` as a literal) | `e = E` | `(result - s*32768)*d <= (8388608 + f) + d/2` |
| `subE_high` (eleven clauses) | `e = E` | `(8388608 + f) <= (result - s*32768)*d + d/2` |
| `subE_tie` (eleven clauses) | `e = E` and `(8388608 + f) mod d = d/2` | `result mod 2 = 0` |
| `fits` | always | `result < 65536` |

`f16_roundtrip(x)`, 3 clauses, with `h = x mod 65536` and `s, f` the fields of `h`:

| clause | when | then |
|---|---|---|
| `same` | `x mod 32768 <= 31744` (the low 15 bits are not a NaN) | `result = x mod 65536` |
| `quiet` | `31744 < x mod 32768` (a NaN) | `result = s*32768 + 31744 + 512 + (f mod 512)`: same sign, same low nine payload bits, quiet bit set |
| `fits` | always | `result < 65536` |

No export has a `requires`.

In `normal_low`, `normal_high`, `subE_low` and `subE_high` the subtraction `result - base` is
exact because of the companion clause `normal_base` / `sub_base`, which is proved under the
same premise. Read alone, such a clause says less than it seems to; read with its companion it
says what is meant. See the first erratum below.

The body of `f16_roundtrip` is the single expression `f16_narrow(f16_widen(x))`, and its
clauses were proved with no hint. The builder's README says that in Rattle a caller learns
about a function only what its contract says, never its body, so that `same` and `quiet` follow
from the two contracts above and from nothing else. The evidence for this is by test. Five
planted faults weaken one clause of `f16_widen` or of `f16_narrow` and leave the code as it is;
the edited contract is still true and its own function still proves; and each time the proof of
`same` fails: `c2`, `c3` (builder) and `k04`, `k05`, `k06` (verifier, with the prover's
counterexamples `x = 0x7C00`, `0x20`, `0x10`).

A caution from the verifier about what these proofs add. For the exact cases a clause repeats
the expression of the code: the clause `exact` of `widen_normal` is word for word its body, and
the zero, infinity, NaN, too-big and too-small clauses of `widen16` and `narrow32`, hence of
`f16_widen` and `f16_narrow`, repeat the expressions of the corresponding arms. That is inherent
in a specification that is an exact formula per case. For those cases the proof adds totality,
absence of overflow, complete case coverage, field extraction from `x` and agreement of the
precomputed literals. The evidence that the formulas are the IEEE conversion is the exhaustive
comparison, not the proof. The rounding cases are stated by inequalities and parity, not by
restating code, and `same` of `f16_roundtrip` is a genuine consequence of the two contracts.

### Which stage shows what

Seconds are from the builder's from-scratch build (`build/clean_build_receipt.json`); every
return code is 0. What the typing and verdict stages establish is taken from the toolchain's
notes. Neither the builder nor the verifier tested it; in particular nobody tested that the
last stage refuses an export with a `requires`. Only the behaviour of the theorem stage was
observed: it reports open goals for `ensures` clauses, for a callee's `requires`, and for
overflow.

| stage | seconds | what it does |
|---|---|---|
| `theorem` | 23.102 | Checks every function against its contract, as described above. **All contracts are established here.** |
| `typing` | 2.533 | The toolchain's second proof step, the typing of the program's intermediate form. It says nothing about conversions. |
| `verdict -O3 --no-fallback` | 3.753 | Checks the whole program (this crate and the small `core`) against the pinned logic and writes the program `f16conv.elf`, whose `main()` is the self-test. |
| `execute` | 0.001 | Runs `f16conv.elf`: it exits 0, so the program returned the expected value for all 62 hand-made pairs. A test, not a proof. |
| `bodies`, `object`, `imports --library`, `cc -shared` | 0.106, 0.411, 0.014, 0.057 | Compile the crate and make `base.so`, the image that the last stage completes. No theorem belongs to these steps. |
| `verdict --image base.so` | 3.913 | The whole-program check again, for the shared library. Writes `f16conv.so` and `f16conv.so.axioms`. |

The build in the builder's main folder (`build/build_receipt.json`) shows the same nine stages
with return code 0 (theorem 18.064 s, typing 2.357 s, verdict 3.730 s, execute 0.001 s, bodies
0.131 s, object 0.388 s, imports 0.011 s, shared base 0.196 s, shared verdict 4.537 s). It was
the fifth build in that folder and reused checked pieces that earlier builds had cached. The
toolchain's threat model lists stale checked files as a known hole. So the builder built the
same inputs again in an empty folder, where every cache file is new: 162 files in the theorem
cache (the builder's README said 164, which was wrong). The verifier's rebuild also started
from an empty folder, with 162 files again. All nine outputs are byte for byte the same in the
three builds, `f16conv.so` included.

### What `f16conv.so.axioms` says

The file (`build/f16conv.so.axioms`, 12,674 bytes, 97 lines, SHA-256
`a204a321b462797e140ced5784e697366b5fe2fe3932b3aed7dc01e8ea23ed36`) lists no axiom; the
library imports no foreign function. It says, in this order:

1. "this verdict is conditional: the program's MIR keeps `main`'s contract if these axioms hold"
2. "proved C-ABI exports (unconditional safe Rattle bodies; foreign caller must uphold C ABI & pointer/slice validity)"
3. For each export, the line "export f16conv::NAME, as symbol `NAME`", the note "Its type is
   `fn(u64) -> u64`.", the note "A clause can assume more than it reads. See "With foreign code" in
   docs/THREAT_MODEL.md.", and then the function as in the source: `#[total]`,
   `#[unsafe(no_mangle)]`, `pub extern "C" fn NAME(x: u64) -> u64`, every `ensures` clause and the body.
   - `f16_widen`: 15 clauses; body `widen16(x % 65536)`.
   - `f16_narrow`: 43 clauses; body `narrow32(x % 4294967296)`.
   - `f16_roundtrip`: 3 clauses; body `f16_narrow(f16_widen(x))`.
4. "Each also says that what it gives is valid at its type, and that it doesn't exit unless it is unconfined."
5. "No theorem covers the executable. It also trusts the backend, the link, libc and all other code in the image."

A script of the verifier confirms that the 61 `ensures` lines of this file are character for
character the clauses of the three exports in the source. The file named in point 3 belongs to
the toolchain's documentation, not to this folder.

## What is only tested

The proof says: the code meets the contracts, as the prover's logic reads them, for the
program's intermediate form. The tests look at what the proof does not reach: the machine code
that is really in `f16conv.so`, whether the specification is what the hardware returns, and
whether the contracts say as much as they seem to. Every count below is from the builder's or
the verifier's report, except the arithmetic of the worked examples in section 4, which is from
the builder's README. Nothing is rounded.

In every recorded run the library under test is the library built by the pipeline:
`f16conv.so`, 130,016 bytes, SHA-256 `bb28ca7e...fdf8`, loaded with `dlopen` or `ctypes`, with
no second implementation in between. The builder's programs record the SHA-256 of the file they
load. The verifier loaded the file of its own rebuild, which has the same SHA-256, and did not
run the builder's programs, so the verifier could not confirm that the builder's tests loaded
that file.

### 1. Result bits against the processor

Each of the two agents wrote a C program that calls the library and the F16C instructions
(`_mm_cvtph_ps`, and `_mm_cvtps_ph` with `_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC`) and
compares all 64 bits of the returned value, NaN patterns included. gcc 13.3.0, `-O2 -mf16c`,
one thread, MXCSR `0x1f80` at the start.

| function | patterns compared | differences, builder (`tests/exhaustive.json`) | differences, verifier (`verifier/test/exh.json`) |
|---|---|---|---|
| `f16_widen` | 65,536 (all) | 0 | 0 |
| `f16_narrow` | 4,294,967,296 (all) | 0 | 0 |
| `f16_roundtrip` | 65,536 (all), against the two instructions in sequence | 0 | 0 |

Arguments with bits above the pattern were only sampled:

- builder: 3,000,000 random 64-bit arguments (1,000,000 per function; the bits above the
  pattern are random, not forced: the builder's report says "bits above the pattern set", but
  `tests/exhaustive.c` forces no bit), 0 differences;
- verifier: 15,798,787 arguments (every half with five high offsets for widen and round trip,
  every 4099th float with three offsets, 4,000,000 random 64-bit arguments per function),
  0 differences.

What this comparison is, and what it is not:

- **Result bits only.** The instructions also raise status flags: in the verifier's run MXCSR
  was `0x1f80` before and `0x1fbb` after. The library returns bit patterns and touches no
  floating-point state. Flags and exceptions were not compared.
- **One rounding mode.** Round to nearest, ties to even. The other rounding modes of VCVTPS2PH,
  and rounding taken from MXCSR, are not covered. Widening never rounds.
- **One CPU.** "Intel Xeon Processor (Skylake, IBRS, no TSX)", as the virtual machine reports
  it. Builder and verifier both ran on this machine.
- **Patterns.** Every argument below 2^16 (widen, round trip) and below 2^32 (narrow) was run
  through the machine code. For larger arguments the reduction `x mod 65536` or
  `x mod 4294967296` is proved for the source, and the machine code was tried on the samples
  above only.

Of the 4,294,967,296 float patterns, 2 are infinities, 16,777,214 NaNs, 1,879,048,192 too big
(`143 <= e <= 254`), 503,316,480 in the normal range (`113 <= e <= 142`), 184,549,376 in the
subnormal range (`102 <= e <= 112`) and 1,711,276,032 too small (`e <= 101`). Both agents
counted the same. For `f16_roundtrip`, 63,490 patterns are not NaN and every one came back
unchanged; 2,046 are NaN, and the verifier found each returned as the input with the quiet bit
set. The builder classed differences as NaN payload, sign, rounding, subnormal or other: 0 in
every class for every function.

The verifier's program also carries a reference model typed from the specification text and
compares it with both sides, for `f16_widen` and `f16_narrow`: library against model 0
differences, model against CPU 0 differences. It also counted how the rounding was exercised.
Normal range: exact 61,440, down 251,596,800, up 251,596,800, tie to even down 30,720, tie to
even up 30,720, carry to infinity 8,192. Subnormal range: exact 2,046, down 83,884,034, up
100,661,248, tie down 1,024, tie up 1,024, result equal to the smallest normal 16,384. (In each
range the first five numbers add up to all patterns of the range, so the last number counts
patterns that are also counted in one of the five.)

The compiled test programs contain the two instructions (`vcvtph2ps`, and `vcvtps2ph` with
immediate 8). `f16conv.so` contains neither: the verifier found 0 among its 13,833
disassembled instructions. It defines exactly three dynamic symbols (`f16_narrow`,
`f16_roundtrip`, `f16_widen`) and the only library it needs is `libc.so.6`. So the two sides
share no conversion code. The narrowing run took 225.6 s (builder) and 197.7 s (verifier) on
one thread.

### 2. Against numpy

numpy 2.2.6 converts the same patterns through `np.float16` / `np.float32` views and `astype`.
**NaN inputs are excluded from every numpy comparison**, because numpy promises no NaN payload.
NaN handling is therefore checked against the processor only.

| who | function | patterns compared | differences |
|---|---|---|---|
| builder | `f16_widen` | 63,490 (all 65,536 halves less 2,046 NaN) | 0 |
| builder | `f16_roundtrip` | 63,490 (the same; all came back unchanged, in numpy too) | 0 |
| builder | `f16_narrow` | 4,980,508 (5,000,000 uniformly random 32-bit patterns, seed 20261226, less 19,492 NaN) | 0 |
| builder | `f16_narrow`, extra | 5,000,000 (exponent field uniform in 100..144) | 0 |
| verifier | `f16_widen` | 63,490 (2,046 NaN excluded) | 0 |
| verifier | `f16_roundtrip` | 63,490 (0 not returned unchanged, in the library and in numpy) | 0 |
| verifier | `f16_narrow` | 922,746,880: every pattern with exponent field 96..150, both signs | 0 |
| verifier | `f16_narrow` | 55,008,002: every 61st pattern of all other non-NaN patterns (too small, too big, the two infinities) | 0 |

The builder's uniform sample has 586,515 patterns in the normal range and 214,889 in the
subnormal range; its extra sample has 3,335,423 and 1,220,916.

So against numpy the narrowing is compared exhaustively only for exponent fields 96..150 (all
rounding, all subnormal results, both boundaries with a margin), and on a stride or a random
sample elsewhere. The verifier projected that its first numpy script would run longer than its
time limit of 15 minutes, reported that it had stopped that script, and wrote this one. The log
of the first script on the test host shows that it was not stopped: it ran to its end after the
verifier's report was written. Its result is in neither report and is not used here.

**How independent is numpy from the first oracle?** This was not established from numpy's
code. The builder did not check how numpy converts. The verifier inferred it from two
observations on the test host: numpy 2.2.6 there has F16C only as a dispatch feature (its
baseline is SSE, SSE2, SSE3), and its `astype` does not quiet a signalling NaN (7F802000 ->
7C01, 7C01 -> 7F802000), which the instruction would do. From this the verifier concluded that
numpy's `astype` there is its software routine and not the F16C instruction. That is an
inference from behaviour. Nobody read numpy's source.

As a further check that uses no half conversion at all, the verifier compared the library with
a by-value model in float64 (the value from the bit fields, `rint` to the half's ulp, ties to
even): `f16_widen` 63,490 values and signs, 0 differ; `f16_narrow` 383,294,880 patterns (all
with exponent field 100..115 and 140..144, every 13th with 116..139), 0 differences; the
55,008,002 strided patterns, 0 differences.

### 3. Do the clauses allow only one result?

A proof shows that the results satisfy the clauses. It does not show that the clauses say
enough: a clause whose premise can never hold is proved just as easily. Both agents therefore
read the clauses back from `f16conv.so.axioms`, translated them into C (natural-number
arithmetic, `-` stopping at 0) and tried other values. This is a test with a short argument
on top. It is not a theorem of the prover, and both clause readers were written for the
purpose; neither is the prover's parser.

For the exact cases (zero, subnormal and normal widening, infinity, NaN, too big, too small,
and the two round-trip clauses) the clause is an equation. For a rounded result the clauses are
inequalities and a parity statement. The informal reading: with `q = result - base` they say
that `q*8192` is within 4096 of `f`, so `q` is a nearest whole number to `f/8192`; two whole
numbers are equally near only when `f mod 8192 = 4096`, and then `normal_tie` picks the even
one (`base` is even, so `result` is even exactly when `q` is). The subnormal arms work the same
way with their own divisor.

What was checked by machine:

1. **Builder, result +-1** (`tests/contract_check.json`). For every pattern argument (65,536 /
   4,294,967,296 / 65,536) no clause is false of the library's result, and neither
   `result + 1` nor `result - 1` satisfies every clause (0 accepted).
2. **Why that is not enough.** At the 63,488 tie arguments of `f16_narrow` the result is even,
   so `result + 1` and `result - 1` are odd and the parity clause alone rejects them, whatever
   the inequalities say.
3. **Verifier, result +-1 and +-2** (`verifier/test/pin2.json`). For all 65,536 arguments of
   `f16_widen`, all 4,294,967,296 of `f16_narrow` and all 65,536 of `f16_roundtrip`: clauses
   false of the library's result 0; results differing from the verifier's reference model
   typed from the specification text 0; `result - 2`, `result - 1`, `result + 1`, `result + 2`
   accepted 0 / 0 / 0 / 0.
4. **The interval argument.** Every conclusion has one of six shapes: exact (20 clauses), lower
   bound (2), upper bound (3), down-set (12), up-set (12) or "the result is even" (12). Each of
   the first five allows an interval of results. So for one argument the values that all
   clauses allow form an interval, possibly restricted to its even members. If the result is
   allowed and `result - 1`, `result + 1`, `result - 2` and `result + 2` are not, then neither an
   interval nor the even members of an interval can contain anything else. The result is then
   the only value that the clauses allow.

So the statement "the proved contracts fix every output exactly" rests on the result +-1
checks, the verifier's result +-2 check and the interval argument jointly (steps 1, 3 and 4),
not on step 1 alone.

Direct sweeps agree:

- builder: for `f16_narrow`, all 65,536 candidate values for 65,536 chosen arguments: 65,536
  with exactly one accepted value, and it is the result, 0 failing. For `f16_roundtrip`, all
  65,536 candidates for all 65,536 arguments: 65,536 with exactly one accepted value, 0
  failing. For `f16_widen`, one-bit changes of the result accepted: 0 of 2,097,152.
- verifier: for `f16_widen`, candidates `r +- 5000` for every argument (655,420,536
  candidates); for the round trip, candidates 0..65600 for every argument (4,299,227,136); for
  `f16_narrow`, candidates 0..65600 for 393,216 arguments (25,795,362,816). Exactly one
  candidate passes each time.
- verifier: 4,000,000 random 64-bit arguments per export (a bit above the pattern always set),
  0 failures.

No clause is vacuous. The verifier counted, for each premise, the pattern arguments for which
it holds: every premise holds for at least 2. The tie clauses of `f16_narrow` apply to few
inputs, 63,488 of the 2^32 in all. The prover agrees: see the 58 falsified clauses below.

The builder's translator reads a clause by precedence rules that the builder inferred. It was
first checked on the 62 hand-made pairs: each expected value passes the clauses and its two
neighbours do not. The verifier's reader uses the operator levels that the prover's library
declares. The builder's run took 321 s. The verifier's took 997.7 s, more than the 15 minutes
it was allowed for an exhaustive run; it let the run finish because the program writes its
results at the end.

### 4. Hand-derived pairs

**62 pairs in the self-test.** `f16conv.elf` checks 62 input/output pairs (18 for `f16_widen`,
33 for `f16_narrow`, 11 for `f16_roundtrip`) and exits 0 only if all are right. It exits 0.
The pairs are typed in hex in `gen_f16.py`, each with a note, and repeated as comments above
the test functions in `f16conv.rt`. They were worked out by hand from the specification, for
example:

- `f16_widen(0x03FF)`, the largest subnormal: `e = 0`, `f = 1023`, top bit `j = 9`, so
  `(103 + 9)*8388608 + (1023 - 512)*16384 = 939524096 + 8372224 = 947896320 = 0x387FC000`.
- `f16_narrow(0x3F801000)`: `e = 127`, `f = 4096`, so `q = 0`, `r = 4096`: a tie, `q` is even,
  stays 0: `15*1024 = 0x3C00`.
  `f16_narrow(0x3F803000)`: `f = 12288`, `q = 1`, `r = 4096`: a tie, `q` is odd, goes up to 2: `0x3C02`.
- `f16_narrow(0x477FF000)`, 65520: `e = 142`, `f = 8384512`, `q = 1023`, `r = 4096`: a tie, `q`
  odd, up to 1024, and `30*1024 + 1024 = 31744 = 0x7C00`: the carry gives infinity, as it should.
- `f16_narrow(0x33000000)`, half the smallest subnormal: `e = 102`, divisor `2^24`,
  `m = 8388608`, `q = 0`, `r = 8388608`: a tie, `q` even: `0x0000`. One more (`0x33000001`)
  gives `0x0001`.
- `f16_narrow(0x33C00000)`: `e = 103`, divisor `2^23`, `m = 12582912`, `q = 1`, `r = 4194304`:
  a tie, `q` odd: `0x0002`.
- `f16_narrow(0x7FA02000)`, a signalling NaN: `f = 2105344`, `(f div 8192) mod 512 = 257`, so
  `31744 + 512 + 257 = 0x7F01`.
- `f16_roundtrip(0x7C01)`: widening gives `0x7FC02000`, narrowing that gives `0x7E01`: the NaN
  comes back quiet.

The list has both zeros, the smallest and largest subnormal, 1.0, the largest finite half, ties
that go down and ties that go up (normal and subnormal), overflow to infinity (by size and by a
rounding carry), quiet and signalling NaNs, and arguments with bits above the pattern. The
verifier found these seven worked examples right by its own arithmetic. `main` has no contract,
so this is a run-time check of the built program, not a theorem.

**54 pairs of the verifier.** The verifier worked out its own pairs from the specification
text, typed them in hex (`verifier/test/pairs.py`) and ran them with `ctypes` on its rebuilt
library: 54 pairs (13 widen, 32 narrow, 9 round trip), 0 failures.

### 5. Planted faults and falsified clauses

**12 faults of the builder.** Each is a copy of `f16conv.rt` with exactly one piece of text
replaced (`faults/make_mutants.py` -> `faults/mutants.json`). `build.py --only-mutants` ran the
theorem stage on each copy, each in its own fresh cache folder. All 12 failed with return code
1 and the message "has goals that its tactic doesn't prove" (`faults/mutants_receipt.json`).

| fault | the one edit | rc | seconds | first failing goal |
|---|---|---|---|---|
| `m1_ties_round_up` | `rne13`: `if r > 4096` becomes `if r >= 4096` | 1 | 25.269 | `rne13`: `returns-clause-tie`, line 35 |
| `m2_no_rounding_increment` | `narrow_normal`: `rne13(f)` becomes `f / 8192` | 1 | 24.871 | `narrow_normal`: `returns-clause-high`, line 377 |
| `m3_exponent_bias_111` | `narrow_normal`: `(e - 112)` becomes `(e - 111)` | 1 | 24.374 | `narrow_normal`: `returns-clause-low`, line 377 |
| `m4_widen_fraction_scale_4096` | `widen_normal`: `f * 8192` becomes `f * 4096` | 1 | 23.585 | `widen_normal`: `returns-clause-exact`, line 266 |
| `m5_nan_quiet_bit_left_out` | `narrow32`: `+ 512` removed from the NaN arm | 1 | 25.009 | `narrow32`: `returns-clause-case_nan`, line 508 |
| `m6_subnormal_arm_wrong_divisor` | `narrow_subnormal`: the arm `e == 108` calls `rne17` instead of `rne18` | 1 | 24.724 | `narrow_subnormal`: `returns-clause-e108_low`, line 441 |
| `m7_widen_exponent_bias_111` | `widen_normal`: `(e + 112)` becomes `(e + 111)` | 1 | 23.995 | `widen_normal`: `returns-clause-exact`, line 266 |
| `m8_widen_nan_quiet_bit_left_out` | `widen16`: `+ 4194304` removed from the NaN arm | 1 | 22.967 | `widen16`: `returns-clause-case_nan`, line 341 |
| `m9_widen_subnormal_arm_wrong_scale` | `widen_subnormal`: `(f - 16) * 524288` becomes `* 262144` | 1 | 23.724 | `widen_subnormal`: `returns-clause-top4`, line 304 |
| `c1_roundtrip_claims_a_nan` | contract of `f16_roundtrip`: `31744` becomes `31745` in `same` | 1 | 21.452 | `f16_roundtrip`: `returns-clause-same`, line 570 |
| `c2_widen_contract_silent_on_e1` | contract of `f16_widen`: `case_normal` starts at `2 <= e` instead of `1 <= e`; code unchanged | 1 | 18.399 | `f16_roundtrip`: `returns-clause-same`, line 570 |
| `c3_narrow_contract_loose_bound` | contract of `f16_narrow`: `+ 4096` becomes `+ 8192` in `normal_high`; code unchanged | 1 | 21.076 | `f16_roundtrip`: `returns-clause-same`, line 570 |

m1 to m6 are the six that were asked for (ties rounding up, no rounding increment, exponent
bias 111, widen fraction scale 4096, NaN quiet bit left out, a subnormal arm with the wrong
divisor). m7 to m9 are the same kinds of fault on the widening side. In c2 and c3 the edited
contract is still true and its own function still proves; what fails is `f16_roundtrip`. These
faults were not run again after the from-scratch build (the source has the same SHA-256).

**23 faults of the verifier**, none of them one of the builder's twelve
(`verifier/mut/mutants.json`). All 23 failed the theorem stage with return code 1 and "has goals
that its tactic doesn't prove", in the function tied to the edit, and no `.theorem` output was
written. Where the prover printed a counterexample it is the input that the fault concerns.
They are: five that were suggested to the verifier (`v01` to `v05`: overflow threshold 144,
too-small threshold 103, NaN payload divided by 4096, infinity pattern 31743, a subnormal widen
arm with the wrong exponent); twelve more code faults (`v06` to `v14`, `v17`, `v18`, `o01`),
among them a sign lost for -0, ties to odd in `rne24`, an export that reduces by the wrong
modulus, and one whose value is right but whose intermediate sum overflows (`o01`, open goal
`overflow_add-result`); and six contract edits with the code untouched (`k01`, `k02`, `z01`
false claims; `k04`, `k05`, `k06` weaker but true). `verifier/README.md` has the table.

**58 falsified clauses.** In three more theorem-stage runs the verifier replaced the
conclusion of every clause of one export that has a premise by the false statement
`result < 0`. The stage failed with return code 1 and reported every such clause as an open
goal with its own counterexample ("The hypotheses hold, and the goal fails"): 14 of 14 for
`f16_widen`, 42 of 42 for `f16_narrow`, 2 of 2 for `f16_roundtrip`. So the prover itself finds
an input for every premise.

**The builder's twelve, run again by the verifier** on its own copies, each confirmed to be one
changed line: all 12 return code 1, with the same function and goals that the builder reported.

No planted fault was accepted. These are tests of the prover's attention to this source. They
raise confidence that the contracts say what they should; they prove nothing.

## What is trusted

Nothing in this list was checked by this work. The receipts record the SHA-256 of each
toolchain file; the values below are the first eight hex digits, the full values are in
`build/build_receipt.json`.

- **The prover** and its automatic tactic. Only return codes, open-goal reports and the axioms
  file were observed. The verifier did not decode `f16conv.theorem`, and the builder's report
  does not say that the builder did. That the prover reads a clause the way this README does
  rests on the operator levels declared in its library, on its printed goals and on its
  counterexamples, which matched the verifier's reading in every planted fault.
- **The pinned logic.** The logic libraries that the prover works from, in the already-checked
  copy kept on the test host, the list of their pinned hashes ("logic hashes", `7687711a`) and
  the toolchain profile (`profile.json`, `abb3fa2d`). The meaning that the logic gives to a
  clause (natural numbers, `-` stopping at 0) belongs here. See "The toolchain file" below for
  where the checked copy was kept.
- **The experimental compiler build.** The binary `rattle-cdylib` (`e3139e4e`) is a build of an
  experimental branch that adds what the toolchain calls "proved C-ABI exports" in a shared
  library. What its typing and verdict stages establish is taken from the toolchain's notes
  and was not tested.
- **The stub core.** The small `core` crate that the program links: `core.theorem`
  (`2a673d15`), `core.contracts` (`b2a3fef6`), `core.rti` (`d8586952`), `core.rtc` (`5beeac31`),
  `core.rto` (`30c3ae03`).
- **The backend, the link, libc and all other code in the image.** The axioms file names these
  itself. The step from the checked intermediate form to machine code at `-O3`, the link step
  `cc -shared` and the C library are outside every theorem.
- **The dynamic loader and the caller.** A foreign caller must keep to the C ABI.
- **For the tests:** gcc 13.3.0, the processor, numpy 2.2.6 and the test programs themselves,
  including the two clause readers.

## Limits

- **The theorem is about the program's intermediate form, not about the machine code.** For
  these three functions the exhaustive comparison covers the gap by brute force for every
  argument below 2^16 (widen, round trip) and below 2^32 (narrow), on one machine. That is a
  test. For larger arguments the machine code was only sampled.
- **The meaning of the formulas is tested, not proved.** "Exact" for widening, "nearest, ties
  to even" for narrowing and "what VCVTPH2PS and VCVTPS2PH return" are statements about values
  and hardware. The contracts speak only of bit-field arithmetic.
- **Flags and exceptions are not modelled and were not compared.** The hardware instructions
  also raise status flags (invalid for a signalling NaN, overflow, underflow, inexact,
  denormal). The library returns bit patterns and touches no floating-point state.
- **Only round-to-nearest-even is covered.** The other rounding modes of VCVTPS2PH, and
  rounding taken from MXCSR, are neither specified nor tested.
- **NaN handling is the x86 one:** quiet bit forced, sign kept, payload kept (truncated when
  narrowing). Other processors may do otherwise; nothing here speaks about them.
- **One processor, one host, one toolchain.** The hardware comparison ran on one CPU model with
  gcc 13.3.0 `-O2 -mf16c` and default MXCSR `0x1f80` (all exceptions masked, nearest-even, no
  DAZ, no FTZ). Builder and verifier shared the host and the toolchain binaries, so the
  verifier's independence lies in its scripts only.
- **numpy.** Its independence from the processor's instructions is inferred from behaviour, not
  established from its code. NaN inputs are outside that comparison. For narrowing it is
  exhaustive only for exponent fields 96..150.
- **"The clauses allow only one result" is a tested statement** with an argument about
  intervals on top. It depends on two clause readers that are not the prover's parser.
- **Stale checked files** are a known hole of the toolchain, hence the from-scratch builds. The
  builder's 12 faults were not re-run after its from-scratch build. Of the verifier's 23 faults
  ten ran in fresh cache folders; the other thirteen, the vacuity files and the re-run of the
  builder's twelve share one cache folder. A stale cache could only have let a wrong file
  pass; none passed, and every failure names the goal and the counterexample that belong to its
  own edit.
- **The published build scripts were edited for publication and have not been run in the
  published form** (see "Changes made for publication").
- **Not attempted:** a general `2^k` rounding lemma (the prover has no variable power here, so
  there is one helper per literal divisor, `rne13` ... `rne24`); a proof about stack use; any
  statement about speed.

## Errata

### In files that are published unchanged

1. **Header comment of `src/f16conv.rt`** (lines 13 and 14; `src/gen_f16.py` prints the same
   words). It says that every subtraction in a clause "is guarded by a premise that makes it
   exact". For `result - base` in `normal_low`, `normal_high`, `subE_low` and `subE_high` that
   is imprecise: the guard is not a premise of the same clause but the companion clause
   (`normal_base`, `sub_base`), which says `base <= result` under the same premise. "Guarded by
   the companion clause" is the precise wording. The other subtractions, `e - 112` and
   `f - 2^j`, are guarded by a premise of their own clause. Only the comment is imprecise; the
   clauses are as they were asked for and as they were proved. The source is kept byte for byte
   because its SHA-256 is in the receipts; a corrected comment would need a new build.
2. **Comments that called the library "proved".** As they were run, four test programs
   described `f16conv.so` as "the proved library" in a comment or docstring in their first
   lines: `tests/exhaustive.c`, `tests/numpy_oracle.py`, `verifier/test/exh.c` and
   `verifier/test/shim2.c`. The docstrings of `tests/contract_check.py` said that the prover
   shows that "the library's results satisfy" every clause, spoke twice of "the proved build"
   and said of a property of the loaded library "it is proved". No theorem covers the built
   library. These eight lines of comment or docstring were changed for publication, so these
   five files are the exception to the heading above. The published `tests/exhaustive.c` and
   `tests/numpy_oracle.py` say "the library built by the pipeline", the two programs of the
   verifier say "the built library", and `tests/contract_check.py` says "the source satisfies",
   "build emitted", "(expected: proved for the source)" and "the build's". Nothing else in the
   five files was changed. The programs were run with the old lines; the published copies have
   not been run.
3. **`tests/numpy_oracle.py` called numpy "independent"** in the same line ("a second,
   independent oracle"). The published copy says "a second oracle"; this belongs to the change
   described in item 2. See "How independent is numpy from the first oracle?" above: inferred,
   not established.
4. `src/gen_f16.py` (docstring, lines 13 and 14) says that every arithmetic fact in the
   generated file is checked by the prover. That is not so for the 62 self-test pairs: `main`
   and the three test functions have no contract, and the pairs are checked by running
   `f16conv.elf`.
5. `tests/contract_check.py`, `contract_check.c`, `contract_check.log` and `contract_check.json`
   say that the clauses pin the result. For every argument that run tried result +-1. Beyond
   that it tried one-bit changes of the result for `f16_widen`, and all 65,536 candidate values
   for every argument of `f16_roundtrip` but for only 65,536 chosen arguments of `f16_narrow`.
   See section 3.
6. `verifier/test/np_check2.py` and `np_check2.json` record as a fact that numpy's `astype` is
   its software routine. It is the verifier's inference.

### Differences of form from what was asked

Nothing is weaker than what was asked. The verifier read all 61 export clauses against the
specification and found nothing missing and nothing weaker. The differences of form are:

1. The lower bound of a subnormal result is one clause, `sub_base`, for all eleven arms,
   instead of eleven identical ones.
2. `result - base` is made exact by the companion clause, not by a premise (erratum 1).
3. More than was asked: the eleven `subE_tie` clauses of `f16_narrow`, and the clauses `quiet`
   and `fits` of `f16_roundtrip`.

### Corrections to the builder's README

| the builder's README or report | here |
|---|---|
| describes `f16conv.so` itself as proved | the contracts are proved about the source; `f16conv.so` is "the library built by the pipeline" and is tested |
| says without qualification that the library agrees with the processor | result bits only, on one CPU; flags and exceptions not compared; other rounding modes not covered |
| concludes from `result + 1` and `result - 1` alone that the clauses pin the result | also cites the verifier's `result +- 2` check and the interval argument, which the 63,488 tie arguments need |
| "A second oracle that shares no code with the first" stated as a fact | says how the verifier inferred it, and that nobody read numpy's code |
| 164 files in the from-scratch theorem cache | 162 |
| 25 functions counted, 22 named | all 25 named |
| "No contract needed a second attempt" | no prover run failed that was meant to pass, but the round-trip function was rewritten once after the fourth staged build |
| every compiler or prover call went through the gate | the C test builds did not |
| timings of the four intermediate staged builds | left out |

## Changes made for publication

### Files

- **Not published:** the binaries (`f16conv.so`, `f16conv.elf`, `base.so`, `f16conv.o`,
  `f16conv.rtb`, `f16conv.rto` and the compiled test programs); the prover's intermediate files
  `f16conv.theorem` and `f16conv.typing`, which embed locations of the test host; all `*.cache`
  folders; the planted fault sources and their prover logs; the gate logs; the builder's
  `verify_bundle.py`, which cross-checks SHA-256 values against the unpublished binaries.
- **`build/build.py`** is edited as its first lines say. The test host's `toolchain.local.json`
  (two identical copies) is replaced by the template `build/toolchain.example.json`.
- **The verifier's three scripts that call the toolchain** (`verifier/build/build.py`,
  `verifier/mut/mutants.py`, `verifier/mut/rerun_impl.py`): site paths and two folder names are
  replaced by placeholders, as their first lines say.
- **The verifier's result files** `exh.json`, `pin2.json`, `pairs.json` and `np_check2.json`
  name the library they loaded as `<work>/verify/build/f16conv.so`. `<work>` stands for the
  work folder on the test host, which held the builder's folder and the verifier's folder
  `verify/`.
- **`verifier/mut/mutants_receipt.json`:** three rows named `vac_*` were dropped. They belong to
  a first attempt at the vacuity files, which concluded `1 = 0`. The prover could not elaborate
  that (a numeral of undetermined type), so those three failed for the wrong reason. They were
  redone with `result < 0` as `vacf_*`, which are in the file.
- **Five test programs** (`tests/exhaustive.c`, `tests/numpy_oracle.py`,
  `tests/contract_check.py`, `verifier/test/exh.c`, `verifier/test/shim2.c`): eight lines of
  comment or docstring were reworded where they called the built library "proved" or said that
  the prover shows something of the library's results, as Errata item 2 says. Nothing else in
  those five files was changed. They were run with the old lines; the published copies have not
  been run.
- **Everything else** under `tests/`, `faults/` and `verifier/`, and the two receipts and the
  axioms file under `build/`, is copied unchanged.

### What the receipts record

The receipts are records of the runs on the test host. They were not regenerated, because that
needs a new build. They record SHA-256 values of the files as they were on the test host:

| receipt entry | first eight hex digits | published as |
|---|---|---|
| `f16conv.rt` | `81c1f418` | `src/f16conv.rt`, same bytes |
| `Lib.antt` | `3119bcec` | `src/Lib.antt`, same bytes |
| `gen_f16.py` | `40249bf4` | `src/gen_f16.py`, same bytes |
| `mutants.json` (in `faults/mutants_receipt.json`) | `c985fe0b` | `faults/mutants.json`, same bytes |
| `build.py` | `46efddfd` | not published in that form; `build/build.py` is the edited copy and has another SHA-256 |
| `toolchain.local.json` | `ebf650e3` | not published; replaced by the template |
| `build.py` in `verifier/build/build_receipt.json` | `4707d152` | not published in that form; `verifier/build/build.py` is the edited copy |
| the nine outputs | see `build/BINARIES.sha256` | only `f16conv.so.axioms` is published, same bytes |

`SHA256SUMS` at the top of the bundle covers the published files.

## Rebuild and rerun

You need a Rattle toolchain with the experimental feature that the axioms file calls "proved
C-ABI exports" in a shared library. The one used here is an experimental compiler build with
its stub `core` crate and its pinned logic (see "What is trusted"). It is not in this bundle,
and the build was not tried with any other. The bundle names that toolchain build only by the
SHA-256 values in the receipts; no public source of it is given, so only a reader who already
has it can rebuild.
The hardware test needs an x86-64 processor with F16C.

1. Make a new empty work folder, written `<work>` here, and copy into it `src/f16conv.rt`,
   `src/gen_f16.py`, `src/Lib.antt`, `build/build.py`, `faults/make_mutants.py`,
   `tests/exhaustive.c`, `tests/numpy_oracle.py` and `tests/contract_check.py`. The scripts
   expect these files side by side in one folder.
2. Copy `build/toolchain.example.json` to `<work>/toolchain.local.json` and fill it in (next
   section).
3. Run the commands below in `<work>`. `GATE` stands for whatever your site uses to let one
   compiler or prover run at a time; it may be empty.

```
python3 -B gen_f16.py                         # rewrites f16conv.rt (same bytes as src/f16conv.rt)
GATE python3 -B build.py                      # nine stages -> f16conv.so, f16conv.so.axioms, build_receipt.json
python3 -B make_mutants.py                    # rewrites mutants.json
GATE python3 -B build.py --only-mutants       # 12 theorem runs that must fail -> mutants_receipt.json
TMPDIR=$PWD gcc -O2 -mf16c -o exhaustive exhaustive.c -ldl && ./exhaustive ./f16conv.so exhaustive.json      # 225.8 s on the test host
python3 -B numpy_oracle.py ./f16conv.so numpy_oracle.json                                        # 23.4 s on the test host
python3 -B contract_check.py && TMPDIR=$PWD gcc -O2 -o contract_check contract_check.c -ldl && ./contract_check ./f16conv.so contract_check.json   # 321.0 s on the test host (the run alone)
```

`TMPDIR=$PWD` keeps the C compiler's scratch files in the work folder instead of the system's
temporary folder. `build.py` runs on Linux only: before every stage it reads /proc/meminfo and
calls pgrep, and it exits 3 with "memory gate not met" unless at least 12,582,912 kB (12 GiB)
of memory are available, or with "another compiler is running". It needs `cc` on the PATH and
stops a stage after 90 s (`--timeout`). Exit 3 can come between stages; stages that ran before
it have left their outputs and caches, so start again in a new empty folder. Build in a new
empty folder each time, because of the stale-cache hole named under "Limits".

To compare your outputs with those of the test host, copy `build/BINARIES.sha256` into `<work>`
and run `sha256sum -c BINARIES.sha256`. On the test host the nine outputs were the same bytes
in three builds. Another toolchain build or another machine may give other bytes.

`build/build.py` is an edited copy (its first lines say what was changed) and has not been run
in this form. The verifier's programs are described in `verifier/README.md`.

### The toolchain file

`build.py` reads `toolchain.local.json` from its own folder. `build/toolchain.example.json` is
the template:

| key | placeholder | what to put there |
|---|---|---|
| `home` | `<toolchain>` | the toolchain folder. It holds the compiler and prover binary `rattle-cdylib`, the folder of the stub `core` crate, and the checkout `repo/rattle/logic/linux/host/src` |
| `profile` | `<profile>/profile.json` | the toolchain's profile file. Its `logic` list names the logic libraries and their folders |
| `logic_root` | `<logic>` | the folder that holds the already-checked logic files and `verdict.hashes`, the list of pinned logic hashes |
| `core_folder` | `<core>` | the name of the folder inside `home` that holds `core.rti`, `core.contracts`, `core.theorem`, `core.rtc` and `core.rto` |
| `checked_logic_folder` | `<checked-logic>` | the name of the folder inside `logic_root` that holds the already-checked logic files |

The test host's file had the first three keys, on its lines 3 to 5. The last two were literal
folder names in `build.py`.

The review asked for an explanation of line 5, `logic_root`. On the test host it pointed into
the output folder of an earlier build of a different project (GPU code, to judge by the name
of the folder). `build.py` takes two things from that folder and nothing else: the
folder of already-checked logic files, which it hands to the prover as `--checked-logic`, and
`verdict.hashes`, which it hands over as `--logic-hashes`. The SHA-256 of `verdict.hashes` is
the entry "logic hashes" in the receipts. So the checked copy of the logic that this build
used lay in the output folder of that earlier build. The reports do not say why it was kept
there, how it was made, or whether the prover validates the checked files against the hash
list. It is part of what is trusted. No GPU code and no GPU job is part of f16conv.

## Prover runs, and which of them went through the build gate

The test host has a wrapper, written `GATE` here, through which runs of the Rattle compiler and
prover were to go, so that one build runs at a time. It adds nothing to the evidence. Its logs
are not in this bundle.

Went through the gate:

- **builder:** seven runs of `build.py`: four staged builds while the source grew, the build of
  the delivered source (all nine stages, the link step `cc -shared` included), the 12 planted
  faults, and the from-scratch build. The gate opened at the first try each time. No run failed
  that was meant to pass, and every planted fault failed.
- **verifier:** one run of its own `build.py` (nine stages), and eight batches of theorem-stage
  runs for its 23 planted faults, its vacuity files and its re-run of the builder's twelve.
  `verifier/README.md` says which batch held what.

Did not go through the gate:

- **every build of a C test program with gcc:** the builder's `exhaustive.c` and
  `contract_check.c`, and the verifier's test programs. There is no gate log for any gcc run.
  The builder's report says that every compiler or prover call went through the gate; for
  these gcc runs that is not so. The builder also ran gcc for its two programs without `TMPDIR`
  set, so the compiler's scratch files went to the system's temporary folder; the commands
  above set `TMPDIR`. The verifier's report does not say where the scratch files of its gcc
  runs went.
- **the test runs themselves**, which call no compiler and no prover.

The four staged builds: stage 1 had `rne13`, `widen_normal` and `narrow_normal`; stage 2 added
`rne14` ... `rne24`, `widen_subnormal` and `narrow_subnormal`; stage 3 added `widen16`,
`narrow32` and the three total exports; stage 4 added the round-trip clause `same`. After the
stage-4 build the generator was changed once: the body of `f16_roundtrip` became the single
expression `f16_narrow(f16_widen(x))` (before: two `let` lines and the result), and the clause
`quiet` was added. The delivered source is that later form. It was then built in full, and
again from scratch. So no prover run failed that was meant to pass, but the round-trip function
that was proved first is not the one that is delivered.

`gen_f16.py --stage 1` and `--stage 2` still print the sources of the first two staged builds
exactly, and `--stage 4` prints the delivered source. `--stage 3` now prints the round-trip
function in the new form, a few bytes different from what the third staged build proved, and
the source of the fourth staged build cannot be regenerated. The timings of the intermediate
staged builds are therefore left out. The stage timings given in this README are those of the
from-scratch build and of the build in the builder's main folder, both of the delivered source.

---

This experiment is an addition made in this fork under the repository's Apache-2.0 licence. It
is not supported or endorsed by Anthropic.
