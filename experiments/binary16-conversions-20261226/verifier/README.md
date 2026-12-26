# Independent verification of f16conv

This folder holds the programs and result files of the independent verifier. This text says
what the verifier did, what it counted, what it concluded and what it could not check. It is
taken from the verifier's report. Three things come from elsewhere and are marked where they
appear: remarks of the reviewer, a reading of the verifier's gate logs that was made when this
bundle was assembled, and a reading of the verifier's working folder that was made when this
bundle was checked.

The verifier was a separate run of an AI agent on the test host. It was told not to trust the
builder's receipts or test programs, and to rebuild, re-derive and re-test by itself. It worked
in its own folder and only read the builder's folder. It used the same host, the same CPU and
the same toolchain binaries as the builder, so its independence lies in its scripts.

**Verdict: "sound".** In the verifier's words: "Specification, library, processor and numpy
agree on every input compared." "No planted fault was accepted." "The proved contracts
determine the same function as the specification: not weaker."

What that verdict covers is stated in the README at the top of the bundle: the contracts are
proved about the source (the compiler's MIR) by the theorem stage; the built library is tested,
not proved.

## What it started from

For its rebuild it copied three files only: `f16conv.rt` (714 lines, 40,234 bytes, SHA-256
`81c1f418b71a7da26b0aac5d8c84c1498fd4a29be44729b526ec8dcca2503e6b`), `Lib.antt`
(`3119bcecae38f16022ca9b5c125c37e4f1f558276afe4fd0fe32f8252eddfe29`; four lines, the last
switches on the automatic tactic, no proof) and `gen_f16.py`
(`40249bf4bd64de572f82177ef1efe94bdeb4bbb839ab1170db28b2c318a2bba4`). It read the generator
first (it only writes one text file) and ran its copy with `--stage 4`: the regenerated source
is byte-identical to `f16conv.rt`.

Counted in the source: 25 functions, 208 `ensures`, 18 `requires`, 21 `#[total]`, 3 `no_mangle`
exports, no `requires` on any export, no bit operator, loop, cast or std method in code lines;
self-test 18 + 33 + 11 = 62 comparisons.

## 1. Rebuild

Own script (`build/build.py`): the stages and flags of the test host's build recipe, with only
the crate name and the file names changed and `TMPDIR` pointed into the verifier's folder. One
run through the gate, which opened at the first attempt. The folder was new and empty, so every
cache file is new (162 files in `f16conv.theorem.cache`).

| stage | rc | seconds |
|---|---|---|
| theorem | 0 | 22.811 |
| typing | 0 | 2.277 |
| verdict -O3 --no-fallback | 0 | 3.426 |
| execute (`f16conv.elf`, the `main()` self-test) | 0 | 0.002 |
| bodies | 0 | 0.133 |
| object | 0 | 0.520 |
| imports --library | 0 | 0.010 |
| shared base (`cc -shared` -> `base.so`) | 0 | 0.041 |
| shared verdict -O3 --no-fallback --image base.so | 0 | 3.345 |

All nine outputs are byte-identical to the builder's files, in its main folder and in its
from-scratch folder, and to both of its receipts. `build/build_receipt.json` in this folder
records the same nine values as `build/BINARIES.sha256` at the top of the bundle. The eight
toolchain hashes that the verifier recorded equal those in the builder's receipt. So the
builder's stage, hash and size claims are reproduced, on the same host with the same toolchain.

## 2. The axioms file of the rebuild

97 lines, 61 `ensures` lines, the same bytes as the builder's (published as
`build/f16conv.so.axioms` at the top of the bundle). It lists exactly three exports and no
axiom.

- line 1: "this verdict is conditional: the program's MIR keeps `main`'s contract if these axioms hold"
- line 3: "proved C-ABI exports (unconditional safe Rattle bodies; foreign caller must uphold C ABI & pointer/slice validity)"
- line 96: "Each also says that what it gives is valid at its type, and that it doesn't exit unless it is unconfined."
- line 97: "No theorem covers the executable. It also trusts the backend, the link, libc and all other code in the image."

A script confirms that the 61 clauses are character for character the clauses of the three
exports in the source. `nm -D` on the rebuilt `f16conv.so` shows exactly `f16_narrow`,
`f16_roundtrip` and `f16_widen`; the only NEEDED library is `libc.so.6`; there are 0
`vcvtph2ps` / `vcvtps2ph` among its 13,833 disassembled instructions.

## 3. The contracts against the specification

Method. (1) The verifier read all 61 export clauses against the specification. (2) Its own
reader (`test/pin_gen.py`) takes the clauses from the axioms file of the rebuild and parses
them with the operator levels that the prover's library declares (`lib/src/Nat.antt`: infixl
65 for `+ -`, infixl 70 for `* / %`, infix 50 for the two comparisons, infix 4 for the
equality sign, infixr 2 for the sign that joins two conditions, the implication loosest;
`a - b` is 0 where `a < b`). It writes C (`test/clauses.inc`) and a description
(`test/clauses.json`). (3) `test/pin2.c` evaluates the clauses on every pattern argument (plus
12,000,000 random 64-bit ones).

Clause by clause:

- `f16_widen` (`h = x mod 65536`, `s = h div 32768`, `e = (h div 1024) mod 32`,
  `f = h mod 1024`): `case_zero`; `case_sub0` .. `case_sub9`, checked arm by arm (premise
  `2^j <= f < 2^(j+1)`, exponent 103..112, scale 8388608, 4194304, 2097152, 1048576, 524288,
  262144, 131072, 65536, 32768, 16384); `case_normal`; `case_inf`; `case_nan`; `fits`. These are
  the specification's five cases as exact equalities plus `result < 4294967296`; the premises
  partition all 65,536 patterns. Missing, weaker or different: nothing.
- `f16_narrow` (`b = x mod 4294967296`, `s = b div 2147483648`, `e = (b div 8388608) mod 256`,
  `f = b mod 8388608`): `case_inf`, `case_nan` (`+ 512 + (f div 8192) mod 512`), `case_big`
  (143..254) and `case_small` (`<= 101`) are the exact equalities asked. Normal results
  (113..142): `normal_base`, `normal_low`, `normal_high`, `normal_tie` are the four facts asked,
  with `base = s*32768 + (e - 112)*1024`. Subnormal results: `sub_base` (one clause for
  102..112: `s*32768 <= result`) and, per arm `E = 112..102`, `subE_low`, `subE_high`,
  `subE_tie` with the literal divisor 16384, 32768, 65536, 131072, 262144, 524288, 1048576,
  2097152, 4194304, 8388608, 16777216, half of it, and `8388608 + f` in place of `f`; all
  eleven divisors equal `2^(126 - E)`. `fits`: `result < 65536`. Missing: nothing. Weaker:
  nothing. Different in form only: the lower bound of the subnormal arms is one clause, not
  eleven; `result - base` is made exact by the companion clause `normal_base` / `sub_base`, not
  by a premise (the header comment of `f16conv.rt`, "guarded by a premise", is imprecise). More
  than asked: the eleven `subE_tie` clauses.
- `f16_roundtrip`: `same` (if `x mod 32768 <= 31744` then `result = x mod 65536`) is exactly the
  clause asked; `quiet` (a NaN returns as sign + 31744 + 512 + low nine payload bits) and
  `fits` are extra. The body is the single expression `f16_narrow(f16_widen(x))`.

## 4. Do the clauses say as much as the specification?

Yes, measured on the rebuilt library (`test/pin2.json`). For all 65,536 arguments of
`f16_widen`, all 4,294,967,296 of `f16_narrow` and all 65,536 of `f16_roundtrip`:

- clauses false of the library's result: 0;
- results differing from the verifier's reference model, typed from the specification text: 0;
- `r-2`, `r-1`, `r+1`, `r+2` accepted: 0 / 0 / 0 / 0.

Every conclusion has one of the shapes exact (20), lower bound (2), upper bound (3), down-set
(12), up-set (12) or even (12). So the accepted set is an interval, possibly restricted to even
numbers, and those four rejections show that the result is the only value the clauses allow.
The `r-2` and `r+2` checks are needed at the 63,488 tie arguments of `f16_narrow`, where the
parity clause alone rejects `r-1` and `r+1`.

Direct sweeps agree: widen, candidates `r +- 5000` for every argument (655,420,536
candidates); round trip, candidates 0..65600 for every argument (4,299,227,136); narrow,
candidates 0..65600 for 393,216 arguments (25,795,362,816): exactly one candidate passes each
time. 4,000,000 random 64-bit arguments per export (a bit above the pattern always set): 0
failures.

The round trip rests on the two export contracts only. Three contract-only faults (`k04`,
`k05`, `k06`: one clause of `f16_narrow` or `f16_widen` made weaker but still true, code
untouched) make `returns-clause-same` of `f16_roundtrip` fail, with the prover's
counterexamples `x = 0x7C00`, `0x20`, `0x10`.

This is a test and an argument, not a theorem of the prover. The run took 997.7 s (see
section 11).

## 5. No clause is vacuous

One input per premise, as a hex pattern; `n` is the number of pattern arguments for which the
premise holds, counted exhaustively in `test/pin2.json`.

- `f16_widen`: `case_zero` 0000 (n=2); `case_sub0` .. `case_sub9`: 0001 (2), 0002 (4), 0004
  (8), 0008 (16), 0010 (32), 0020 (64), 0040 (128), 0080 (256), 0100 (512), 0200 (1,024);
  `case_normal` 0400 (61,440); `case_inf` 7C00 (2); `case_nan` 7C01 (2,046).
- `f16_narrow`: `case_inf` 7F800000 (2); `case_nan` 7F800001 (16,777,214); `case_big` 47800000
  (1,879,048,192); `case_small` 00000000 (1,711,276,032); `normal_base` / `normal_low` /
  `normal_high` 38800000 (503,316,480); `normal_tie` 38801000 (61,440); `sub_base` 33000000
  (184,549,376); `subE_low` and `subE_high` (16,777,216 each): E=112 38000000, 111 37800000,
  110 37000000, 109 36800000, 108 36000000, 107 35800000, 106 35000000, 105 34800000,
  104 34000000, 103 33800000, 102 33000000; `subE_tie`: 112 38002000 (1,024), 111 37804000
  (512), 110 37008000 (256), 109 36810000 (128), 108 36020000 (64), 107 35840000 (32),
  106 35080000 (16), 105 34900000 (8), 104 34200000 (4), 103 33C00000 (2), 102 33000000 (2).
- `f16_roundtrip`: `same` 0000 (63,490); `quiet` 7C01 (2,046). The three `fits` clauses have no
  premise.

The prover agrees. In three more runs the verifier replaced the conclusion of every clause of
one export that has a premise by the false statement `result < 0` (the files `vacf_*`). The
theorem stage failed with return code 1 and reported every such clause as an open goal with
its own counterexample ("The hypotheses hold, and the goal fails"): 14 of 14 for `f16_widen`,
42 of 42 for `f16_narrow`, 2 of 2 for `f16_roundtrip`. Its witnesses are the inputs listed
above; for `case_nan` and `quiet` it chose 7E00 (`mut/vacuity_prover_witnesses.json`). The
three runs: `vacf_f16_widen` rc 1, 10.710 s; `vacf_f16_narrow` rc 1, 12.769 s;
`vacf_f16_roundtrip` rc 1, 10.321 s.

Flags raised by the verifier:

- Clauses that can never apply: none. The tie clauses apply to few inputs (63,488 of 2^32 for
  `f16_narrow`), each to at least 2.
- Contracts that only restate the body: the clause `exact` of `widen_normal` is word for word
  its body, and the zero / infinity / NaN / too-big / too-small clauses of `widen16` and
  `narrow32`, hence of `f16_widen` and `f16_narrow`, repeat the expressions of the corresponding
  arms. This is inherent in a specification that is an exact formula per case. For those cases
  the proof adds totality, absence of overflow, complete case coverage, field extraction from
  `x` and agreement of the precomputed literals; the evidence that the formulas are the IEEE
  conversion is the exhaustive comparison, not the proof. The rounding cases are stated by
  inequalities and parity, not by restating code, and `same` of `f16_roundtrip` is a genuine
  consequence of the two contracts.

## 6. Result bits against the processor

`test/exh.c` -> `test/exh.json`. The program was written by the verifier, not copied. It loads
the rebuilt `f16conv.so` (SHA-256
`bb28ca7e2ab2de15a1ba8894c70c6ca34722abc81819508a0e9e57f9e223fdf8`) with `dlopen`; one thread,
nice 19. gcc 13.3.0 `-O2 -mf16c`; `_mm_cvtph_ps` and `_mm_cvtps_ph` with
`_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC`; the test binary contains `vcvtph2ps` and
`vcvtps2ph $0x8`; MXCSR set to `0x1f80`, `0x1fbb` afterwards; all 64 result bits compared. A
reference model typed from the specification text is compared with both sides.

- `f16_widen`: 65,536 compared. Library vs CPU 0 mismatches; library vs specification model 0;
  specification model vs CPU 0. Inputs: zero 2, subnormal 2,046 (2, 4, ..., 1,024 per top bit),
  normal 61,440, infinity 2, NaN 2,046.
- `f16_narrow`: 4,294,967,296 compared (197.7 s). Library vs CPU 0 mismatches; library vs
  specification model 0; specification model vs CPU 0; results with a bit above bit 15: 0.
  Inputs: infinity 2, NaN 16,777,214, too big 1,879,048,192, normal range 503,316,480,
  subnormal range 184,549,376 (16,777,216 per arm), too small 1,711,276,032. Rounding exercised
  in the normal range: exact 61,440, down 251,596,800, up 251,596,800, tie to even down 30,720,
  tie to even up 30,720, carry to infinity 8,192. In the subnormal range: exact 2,046, down
  83,884,034, up 100,661,248, tie down 1,024, tie up 1,024, result equal to the smallest normal
  16,384.
- `f16_roundtrip`: 65,536 compared with VCVTPH2PS followed by VCVTPS2PH: 0 mismatches; equal to
  the library's own `f16_narrow(f16_widen(x))` for all. 63,490 non-NaN inputs, 0 not returned
  unchanged; 2,046 NaN inputs, all returned as the input with the quiet bit set.
- Arguments with bits above the pattern: 15,798,787 compared (every half with five high
  offsets for widen and round trip, every 4099th float with three offsets, 4,000,000 random
  64-bit arguments per function): 0 mismatches.

The builder's input counts per case are the same as the verifier's.

This compares result bits, on one CPU. Status flags and exceptions were not compared: the
change of MXCSR from `0x1f80` to `0x1fbb` shows that the instructions raised flags during the
run, and the library touches no floating-point state. Only round to nearest even was used.

## 7. numpy and a by-value model

`test/np_check2.py`, with the small C shim `test/shim2.c`, -> `test/np_check2.json`; 180.2 s;
numpy 2.2.6. NaN inputs are excluded everywhere.

- `f16_widen`: 63,490 compared (2,046 NaN excluded), 0 mismatches.
- `f16_roundtrip`: 63,490 compared, 0 mismatches; 0 not returned unchanged, in the library and
  in numpy.
- `f16_narrow`, every pattern with exponent field 96..150, both signs (all rounding, all
  subnormal results, both boundaries with margin): 922,746,880 compared, 0 mismatches.
- `f16_narrow`, every 61st pattern of all other non-NaN patterns (too small, too big, the two
  infinities): 55,008,002 compared, 0 mismatches.

Is numpy independent of the first oracle? The verifier did not read numpy's code. It inferred
independence from two observations: numpy 2.2.6 on the test host has F16C only as a dispatch
feature (baseline SSE, SSE2, SSE3), and its `astype` does not quiet a signalling NaN (7F802000
-> 7C01, 7C01 -> 7F802000), which the instruction would do. Its conclusion: numpy's `astype` on
the test host is its software routine, not the F16C instruction, so this oracle is independent of
the first. The reviewer's remark on this: inferred from signalling-NaN behaviour, not from
numpy's code.

Extra, a by-value model in float64 with no half conversion (value from the bit fields, `rint`
to the half's ulp, ties to even): `f16_widen` 63,490 values and signs, 0 differ; `f16_narrow`
383,294,880 patterns (all with exponent field 100..115 and 140..144, every 13th with
116..139), 0 mismatches; the 55,008,002 strided patterns, 0 mismatches.

## 8. Hand-derived pairs

Worked out from the specification text, typed in hex in `test/pairs.py`, run with `ctypes` on
the rebuilt library (`test/pairs.json`): 54 pairs, 0 failures.

Widen (13): 0000->00000000; 8000->80000000; 0005->34A00000 (j=2: 105*2^23 + 2^21);
83FF->B87FC000; 0200->38000000; 00AB->372B0000 (j=7); 0400->38800000; 3E00->3FC00000;
FBFF->C77FE000; FC00->FF800000; 7DFF->7FFFE000 (signalling NaN quieted, payload kept);
FF55->FFEAA000; 10000008001->B3800000 (high bit reduced).

Narrow (32): 80000000->8000; 7F800000->7C00; FF800001->FE00; 7FFFFFFF->7FFF; 7F812000->7E09;
47800000->7C00; C7800000->FC00; 7F7FFFFF->7C00; 477FEFFF->7BFF (r=4095, down); C77FF000->FC00
(tie, odd, carry to -infinity); 40490FDB->4248 (pi, down); 402DF854->4170 (e, up);
3DCCCCCD->2E66; 40005000->4002 (tie, even stays); 40007000->4004 (tie, odd up);
3FFFF000->4000 (tie carries into the exponent); 38000000->0200; 36060000->0022 (e=108 tie,
odd up); 360A0000->0022 (tie, even stays); 34C00000->0006; 34D00001->0007; 34D00000->0006;
34B00000->0006; 387FF000->0400 (up to the smallest normal); B87FDFFF->83FF; 33000000->0000
(half the smallest subnormal, tie to zero); B3000001->8001; 337FFFFF->0001; 33800000->0001;
32FFFFFF->0000; 007FFFFF->0000; 13FC00000->3E00 (high bit reduced).

Round trip (9): 0000->0000; 8000->8000; 0155->0155; 7BFF->7BFF; FC00->FC00; 7E00->7E00;
7C01->7E01; FDFF->FFFF; ABCDEF0123453555->3555.

## 9. Planted faults

23 one-edit copies of `f16conv.rt`, none of them one of the builder's twelve (`mut/mutants.py`
-> `mut/mutants.json`; each `old` text occurs exactly once). Theorem stage with the flags of
the test host's build recipe. All 23 failed with return code 1 and "has goals that its tactic
doesn't prove", in the function tied to the edit; no `.theorem` output was written. Where the
prover printed a counterexample it is the input that the fault concerns. The results are in
`mut/mutants_receipt.json`. In the files each fault has a longer name that begins with the
short name used here. "fresh" means that the fault ran in its own new cache folder; the others
share one cache folder.

| fault | kind | the one edit | cache | rc | seconds | function: open goals | counterexample |
|---|---|---|---|---|---|---|---|
| `v01` | suggested | overflow threshold 144: in `narrow32`, `e >= 143` becomes `e >= 144` | fresh | 1 | 21.914 | `narrow32`: `narrow_normal-requires`, `returns-clause-case_big` | `b = 0x47800000` |
| `v02` | suggested | too-small threshold 103: `e >= 102` becomes `e >= 103` | fresh | 1 | 22.448 | `narrow32`: `returns-clause-sub102_high` | `b = 0x33000001` |
| `v03` | suggested | NaN payload divided by 4096: `(f / 8192) % 512` becomes `(f / 4096) % 512` | fresh | 1 | 23.505 | `narrow32`: `returns-clause-case_nan` | |
| `v04` | suggested | infinity pattern 31743 | fresh | 1 | 23.623 | `narrow32`: `returns-clause-case_inf` | |
| `v05` | suggested | subnormal widen arm j=3 with exponent 102 + j: `889192448` becomes `880803840` | fresh | 1 | 21.954 | `widen_subnormal`: `returns-clause-top3` | |
| `v06` | code | -0 widens to +0 | fresh | 1 | 22.655 | `widen16`: `returns-clause-case_zero` | `h = 0x8000` |
| `v07` | code | `rne24` ties to odd | fresh | 1 | 25.074 | `rne24`: `returns-clause-tie` | |
| `v10` | code | `f16_widen` reduces mod 32768 | fresh | 1 | 23.900 | `f16_widen`: 14 goals | `x = 0x8000` ... |
| `v08` | code | `rne17` truncates above half | shared | 1 | 21.134 | `rne17`: `returns-clause-high` | `m = 0x10001` |
| `v09` | code | NaN result without the sign | shared | 1 | 20.292 | `narrow32`: `returns-clause-case_nan` | |
| `v11` | code | `f16_narrow` reduces mod 2^31 | shared | 1 | 12.550 | `f16_narrow`: 18 goals | `x = 0xFF800000` ... |
| `v12` | code | in `widen16`, `e < 31` becomes `e < 32` | shared | 1 | 13.149 | `widen16`: `widen_normal-requires`, `case_inf`, `case_nan` | `h = 0x7C00` |
| `v13` | code | in `narrow32`, `e >= 113` becomes `e >= 112` | shared | 1 | 11.621 | `narrow32`: `narrow_normal-requires`, `sub112_high`, `sub112_tie` | `b = 0x38000000` |
| `v14` | code | `narrow_normal` without the sign | shared | 1 | 11.924 | `narrow_normal`: `base`, `high` | |
| `v17` | code | the arm e=107 rounds `f` instead of `8388608 + f` | shared | 1 | 10.975 | `narrow_subnormal`: `returns-clause-e107_high` | |
| `v18` | code | the round trip narrows `widen(x) + 1` (wrong only for the infinities) | shared | 1 | 11.289 | `f16_roundtrip`: `returns-clause-same` | `x = 0x7C00` |
| `o01` | code | the round trip adds and subtracts 2^64 - 2^31 (same value, intermediate overflow) | shared | 1 | 12.494 | `f16_roundtrip`: `overflow_add-result` | `x = 0x8000` |
| `k01` | contract | `quiet` claims that a NaN returns without the quiet bit (false) | fresh | 1 | 26.158 | `f16_roundtrip`: `returns-clause-quiet` | `x = 0x7E00` |
| `k02` | contract | `same` without its premise (false) | shared | 1 | 14.121 | `f16_roundtrip`: `returns-clause-same` | `x = 0x7C01` |
| `z01` | contract | `normal_tie` of `f16_narrow` claims an odd result (false) | shared | 1 | 15.687 | `f16_narrow`: `returns-clause-normal_tie` | `x = 0x38801000` |
| `k04` | contract | `case_inf` of `f16_narrow` gives only a lower bound (weaker, still true) | fresh | 1 | 18.336 | `f16_roundtrip`: `returns-clause-same` | `x = 0x7C00` |
| `k05` | contract | `case_sub5` of `f16_widen` starts at 33 (weaker, still true) | shared | 1 | 9.038 | `f16_roundtrip`: `returns-clause-same` | `x = 0x20` |
| `k06` | contract | `sub107_high` of `f16_narrow` with `+ 524288` (weaker, still true) | shared | 1 | 12.545 | `f16_roundtrip`: `returns-clause-same` | `x = 0x10` |

In the contract edits the code is untouched. `k04`, `k05` and `k06` show that the round trip
rests on the two export contracts, not on the arithmetic behind them.

**Re-run of the builder's twelve** on the verifier's own copies, each confirmed to be one
changed line (`mut/rerun_impl.py` -> `mut/impl_mutants_rerun.json`): all 12 return code 1, with
the same function and goals that the builder reported (`m1` `rne13` tie; `m2` `narrow_normal`
high, tie; `m3` `narrow_normal` low, fits; `m4` and `m7` `widen_normal` exact; `m5` `narrow32`
case_nan; `m6` `narrow_subnormal` e108_low, e108_tie; `m8` `widen16` case_nan; `m9`
`widen_subnormal` top4; `c1`, `c2`, `c3` `f16_roundtrip` same).

No planted fault was accepted.

## 10. What the verifier found in the builder's README

These points are corrected in the README at the top of the bundle.

- (a) "Always exact" for widening, "nearest ... ties to even" for narrowing and "what VCVTPH2PS
  and VCVTPS2PH do" are statements about values and hardware; the contracts speak only of
  bit-field arithmetic. The builder's README itself filed them under "what is only tested";
  the verifier's tests confirm them.
- (b) The builder's README said that the from-scratch theorem cache holds 164 new files. It
  holds 162, as does the verifier's.
- (c) It concluded from "neither neighbour passes" for every argument that the clauses pin the
  result. For the 63,488 tie arguments `r +- 1` are rejected by the parity clause alone, so
  that test does not show it there (the builder's full sweep covers 65,536 chosen arguments).
  The conclusion holds all the same on the evidence of the verifier's run, which also rejects
  `r +- 2` for all 2^32 arguments.
- (d) It called numpy an oracle that "shares no code with the first" while its Limits section
  said that this was not checked. Section 7 says what the verifier observed.
- (e) The descriptions of what typing and verdict establish, and that verdict refuses an export
  with `requires`, come from the toolchain's notes. The verifier confirmed only the theorem
  stage's behaviour: open goals for `ensures` clauses, for a callee's `requires`, and for
  overflow (goal `overflow_add-result` in its fault `o01`).

Nothing else in the builder's README went beyond the source and the axioms file. Its seven
worked examples are right by the verifier's own arithmetic.

## 11. What it could not check, and its own deviations

1. Trusted, not checked: the prover, its pinned logic, the compiler binary and the stub core.
   The verifier observed only return codes, open-goal reports and the axioms file. What the
   typing and verdict stages establish, and that verdict refuses an export with `requires`,
   were not tested. It did not decode `f16conv.theorem`: that the prover reads a clause as the
   verifier does rests on the operator levels declared in its library, on its printed goals
   and on its counterexamples, which matched the verifier's reading in every planted fault.
2. The theorem is about the program's MIR ("No theorem covers the executable ..."). The machine
   code was run on every argument below 2^16 (widen, round trip) and below 2^32 (narrow); above
   that only on samples (15,798,787 structured and random arguments in `exh`, 12,000,000
   random in `pin2`). One CPU model, round to nearest even only, status flags and exceptions
   not modelled. The 62 pairs of `main()` are a run-time test, not a theorem.
3. Time limit exceeded once: the clause-check run (`pin2`) took 997.7 s, more than the 15
   minutes allowed for an exhaustive run. Its 2^32 loop ended at 692.8 s; the candidate sweeps
   took longer than estimated, and the verifier let the run finish because the program writes
   its results at the end.
4. It reported stopping two of its own programs by process id and replacing them: the first
   clause checker (too slow, stopped after about 2.5 minutes) and the first numpy script
   (projected above 15 minutes). A reading of the working folder made when this bundle was
   checked shows that the clause checker was stopped (return code 143) but the first numpy
   script was not: it ran to its end after the report was written; its result is in neither
   report and is not used here. Consequence: the numpy comparison of `f16_narrow` is exhaustive
   only for exponent fields 96..150 and strided (every 61st pattern) elsewhere. The hardware
   comparison is exhaustive. The two superseded programs are not in this folder.
5. Its first three vacuity files concluded `1 = 0`, which the prover cannot elaborate (numeral
   of undetermined type), so they failed for the wrong reason. They were redone with
   `result < 0` (`vacf_*`). The rows of the first three (`vac_*`) are dropped from the
   published receipt.
6. Disk limit: ten faults ran in fresh cache folders; the other thirteen, the vacuity files and
   the re-run of the builder's twelve share one cache folder. A stale cache could only have let
   a wrong file pass; none passed, and every failure names the goal and the counterexample
   belonging to its own edit.
7. It did not run the builder's exhaustive, numpy or contract_check programs (it wrote its
   own), so it cannot confirm that the builder's tests loaded the hashed file. The builder's
   library is byte-identical to the verifier's.
8. It listed small defects of the builder's write-up, none affecting soundness: the points of
   section 10, the header comment of `f16conv.rt`, and machine-specific strings in the
   builder's folder, which are not in this bundle.

Remarks of the reviewer on the verifier's report. Its statements "Everything asked for was
done" and "nothing written elsewhere" stand beside the 997.7 s run against a limit of 15
minutes, the strided numpy comparison, and no statement of where the scratch files of its gcc
runs went. And because it used the same host and toolchain as the builder, its independence is
in its scripts only.

## 12. Which runs went through the build gate

The gate is a wrapper on the test host that lets one compiler or prover run at a time. From
the verifier's report: its rebuild was one run through the gate, its theorem-stage runs were
made in eight batches through the gate, and the gate opened at the first attempt each time.

The table below is not from the report. It is a reading of the verifier's nine gate logs on
the test host, made when this bundle was assembled. The logs are not published.

| gate log | what ran |
|---|---|
| build | the nine-stage rebuild |
| batch 1 | `v01`, `v02`, `v03`, `v04`, `v05` |
| batch 2 | `v06`, `v07`, `v10`, `k01`, `k04` |
| batch 3 | `v08`, `v09`, `v11`, `v12`, `v13`, `v14` |
| batch 4 | `v17`, `v18`, `k02`, `k05`, `k06`, `z01` |
| batch 5 | the three superseded vacuity files (`vac_*`) and `o01` |
| batch 6 | the three vacuity files `vacf_*` |
| batch 7 | re-run of the builder's `m1` to `m6` |
| batch 8 | re-run of the builder's `m7` to `m9` and `c1` to `c3` |

So the 23 faults, the vacuity runs and the re-run of the builder's twelve all went through the
gate. The reviewer was given the two reports as text and no access to the files, and could not
match the eight batches to these runs from the report alone.

Not through the gate: the gcc builds of the verifier's C programs (`exh.c`, `pin2.c` and its
superseded first form, and the shims for the numpy check), and the test runs themselves. There
is no gate log for them.

## 13. Files in this folder

On the test host the verifier's folder had three subfolders, which are kept here. Relative
paths inside the scripts refer to that layout. In the verifier's files the builder is called
"the implementer".

`build/`

- `build.py` - the verifier's build script (edited for publication, see section 14).
- `build_receipt.json` - stages, return codes, seconds and the SHA-256 of the inputs, the
  toolchain files and the outputs of the rebuild.

`test/`

- `exh.c`, `exh.json` - result bits against the processor and against the reference model.
- `pin_gen.py` - the clause reader. `clauses.inc`, `clauses.json` - what it wrote. `pin2.c`,
  `pin2.json` - the clause check on every pattern argument (plus 12,000,000 random 64-bit
  ones).
- `pairs.py`, `pairs.json` - the 54 hand-derived pairs.
- `np_check2.py`, `shim2.c`, `np_check2.json` - the numpy check and the by-value model.

`mut/`

- `mutants.py` - writes the 23 faults and the three vacuity files and runs the theorem stage
  on them.
- `mutants.json` - the fault list: the 23 faults and the three vacuity files.
  `mutants_receipt.json` - the result for each.
- `rerun_impl.py`, `impl_mutants_rerun.json` - the re-run of the builder's twelve.
- `vacuity_prover_witnesses.json` - the prover's counterexample for each falsified clause.

Not here: the rebuilt binaries and the caches, the fault sources and their prover logs, the
gate logs, the two superseded programs, and the verifier's copies of the three input files
(they are `src/` at the top of the bundle).

### How to rerun the tests

With `LIB` the path of a built `f16conv.so` (see "Rebuild and rerun" in the README at the top
of the bundle), in a copy of `test/` that also holds `f16conv.so.axioms` and `f16conv.rt`:

```
gcc -O2 -mf16c -o exh exh.c -ldl && ./exh LIB exh.json
python3 -B pin_gen.py f16conv.so.axioms f16conv.rt clauses.inc clauses.json
gcc -O2 -o pin2 pin2.c -ldl && ./pin2 LIB pin2.json
python3 -B pairs.py LIB pairs.json
python3 -B np_check2.py SHIM.so LIB np_check2.json
```

`SHIM.so` is `shim2.c` built as a shared library; the reports do not record the command line
that was used for it. On the test host `pin2` took 997.7 s and `np_check2.py` 180.2 s. The
three scripts in `build/` and `mut/` call the toolchain; they need their placeholders filled
in first. `build/build.py` needs `f16conv.rt` and `Lib.antt` beside it. `mut/mutants.py` reads
`../build/f16conv.rt` and needs `Lib.antt` and the folders `fresh/`, `shared/` and `tmp/` in
`mut/`. `mut/rerun_impl.py` reads the builder's twelve fault sources as `mut/impl/NAME.rt`;
they are not published and are written again by `build.py --only-mutants` at the top of the
bundle as `mutants/NAME.rt`.

## 14. Changes made for publication

- `build/build.py`, `mut/mutants.py`, `mut/rerun_impl.py`: site paths and the names of two
  toolchain folders are replaced by the placeholders `<toolchain>`, `<profile>`, `<logic>`,
  `<core>` and `<checked-logic>`; the name of the test host's build recipe is replaced by
  neutral words and the name of its gate by GATE. A comment block at the top of each says so.
  These copies have not been run. `build/build_receipt.json` records the SHA-256 of the build
  script as it ran (`4707d1525cb5876d4b8429988e9cdf993162d3cde8a932425022bc72b5cef83b`), which
  is not the SHA-256 of the published copy.
- `test/exh.json`, `test/pin2.json`, `test/pairs.json`, `test/np_check2.json`: the location of
  the loaded library is written `<work>/verify/build/f16conv.so`, where `<work>` stands for the
  work folder on the test host.
- `mut/mutants_receipt.json`: the three `vac_*` rows are dropped (item 5 of section 11).
- `test/exh.c`, `test/shim2.c`: one comment line in each was changed. As they were run, the two
  programs called `f16conv.so` "the proved library" in their first line. The published copies
  say "the built library", because no theorem covers the built library. Nothing else in the
  two files was changed. The published copies have not been compiled or run.
- All other files are copied unchanged.
