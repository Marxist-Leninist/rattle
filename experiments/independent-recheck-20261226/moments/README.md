# Independent recheck: exact finite moments and Gram certificates

One of three folders under `experiments/independent-recheck-20261226/`. The top-level README gives the
date, the scope and the licence note.

In this file "the verifier" is the single automated agent that did this recheck, alone, on one machine
("the test host"). "The authors" means whoever published the addition; the report does not say who they
are. All numbers are taken from the verifier's report without rounding. "Reproduced" always means
reproduced on the test host.

## What was checked

| Publication | Commit | Branch |
|---|---|---|
| Source and exact oracle (`oracle.py`, `oracle.json`, `SHA256SUMS`) | `d6bf657f9ad1ad5d2828d2c606a05755449d340e` | (not recorded in the report) |
| Native qualification of the 14-function library (theorem, typing, native verdict) | `493211f966bd158d3ebaade347a7d8746682cc2a` | `experiments/finite-moments-gram-source-oracle-20261226` |

The files are under `rattle/experiments/finite-moments-gram/` in the fork; the proved source is
`native-qualification/moments.rt` there. The verifier fetched 7 files at the first commit and 12 at the
second; they are not copied here. Wording quoted from "the root README" is from commit 038d6673.

Not rechecked: the nine later commits on the same branch (head `08849c6a…`), which add a list-provenance
folder that claims 13 theorems over finite lists of naturals. They were fetched but not rechecked.

In the contracts quoted below, `×` joins conditions that must all hold, `⊎` separates alternatives and
`≡` is equality; this is how `oracle/myoracle.py` transcribes them.

## Result in brief

The proof result holds; some published wording claims more than was shown.

1. The published `oracle.py` re-ran to a byte-identical `oracle.json` (17,828 pairs, 53,484 identities,
   53,429 merges). Its two "controls" cannot fail, and 35,655 of the merges are with an empty group.
2. With the test host's verified toolchain (a different compiler build from the authors') theorem,
   typing and verdict pass on the published source, exit 42, no axioms file; a dev verdict gave an
   executable byte-identical to the authors' receipt hash. The authors' three false variants and 19
   faults of the verifier's were rejected; each of the 14 functions has a rejected fault. But that
   executable's `main` is `mov $42; ret`: the 17 comparisons are folded at compile time and no code of
   the 14 functions is in it, so "17 native self-test comparisons" is not run-time evidence.
3. `-O3 --no-fallback` succeeds under the 12 GiB cap; it needs 9 GiB of address space and fails at 4 and
   8 GiB; at 4 GiB the dev verdict prints the published "not optimized" note. The functions cannot be
   exported from a proved library as written (they carry `requires`). With 14 guarded wrappers of the
   verifier's appended, a proved `.so` was built and compared through ctypes with the verifier's own
   Fraction oracle: 1,664,156 native comparisons, including the authors' 17,828 pairs, 0 mismatches.
   The limits on provenance, real-vector Gram, realizability and performance still stand.

## Claims

Verdict: confirmed, partly, contradicted, not reproduced, not checked.
Basis: *reproduced by the verifier* (rerun or recomputed on the test host); *re-read from the authors'
receipt* (the authors' own record was read, nothing was rerun); *inferred* (reasoned from files or
history); *not checked*. Where the adversarial review did not accept a verdict as given, the verdict
cell says so. The leading "(1)" to "(3)" are the numbers of the published claims the verifier was given.

| # | Claim | Verdict | Basis | Evidence |
|---|---|---|---|---|
| 1 | (1) An independent exact oracle validated 17,828 vector pairs, 53,484 scatter/covariance identities and 53,429 merges (commit d6bf657f9ad1ad5d2828d2c606a05755449d340e) | confirmed (review: partly, it is the authors' own script rerun and runs no Rattle code) | reproduced by the verifier | `python3 -I oracle.py` (sha256 0d3f9b9e…6f46): rc 0, 6.59 s, stdout byte-identical to published oracle.json (sha256 ea9007a4…2cbe). `sha256sum -c SHA256SUMS`: 6/6 OK. Counts re-derived by hand: 16,276 pairs of length 0..3 over 5 values + 1,536 random + 16 structured = 17,828. 10 of 10 faults planted in copies of oracle.py made it fail. Caveats: it runs no Rattle code; 35,655 of the 53,429 merges are with an empty group; merges cover n, sum and square sum of x only. |
| 2 | (1) Impossible Gram and altered-value controls were rejected (17,828 of each) | partly | reproduced by the verifier | Both counters reproduce (17,828 each). But `assert dx+1!=pairwise(a,a)` comes right after `assert dx==pairwise(a,a)`, so it cannot fail; the Gram control uses `c = dx+dy+1` and `(dx+dy+1)^2 > dx*dy` for all values. They exercise only the oracle's own one-line gate, never the Rattle code, and no data can make them fail. True as worded, no evidential weight. |
| 3 | (2) The library passed theorem, typing and native verdict; all 14 bounded public functions qualified (commit 493211f966bd158d3ebaade347a7d8746682cc2a, branch experiments/finite-moments-gram-source-oracle-20261226) | confirmed (review: the ELF hash match is weak evidence, the ELF is only `mov $42; ret`) | reproduced by the verifier | gated.sh, compiler sha256 e3139e4e…67ae (authors: 31a995f7…587a), source sha256 078795f5…d040, crate finite_moments: theorem rc 0, 10.96 s; typing rc 0, 3.02 s; verdict -O3 --no-fallback rc 0, 3.76 s, nothing printed, no .axioms. A dev verdict gave an ELF of 78,976 bytes, sha256 19ff029a…28a4, equal to the receipt's moments.elf. Each of the 14 functions had a planted fault rejected. Receipt hashes of moments.theorem and moments.typing not reproduced (toolchain-specific). |
| 4 | (2) The executable passed 17 self-tests (root README: "17 native self-test comparisons") | partly | reproduced by the verifier | Exit 42 reproduced (dev and -O3 builds); the source has 17 comparisons over 14 functions; one wrong expected value gives exit 1. But objdump of the ELF with the authors' hash: finite_moments::main is `mov $0x2a,%eax; ret`, and it is the crate's only symbol. The comparisons are folded at compile time; no machine code of the 14 functions runs. Three of the verifier's four deliberately faulty C control libraries pass all 17 comparisons. |
| 5 | (2) Three false theorem variants failed | confirmed | reproduced by the verifier | mk_mutants.py regenerated bad_square.rt, bad_scatter.rt, bad_gram.rt with sha256 equal to receipt.json (26e4ebbb…, 97b0a496…, a14f125a…). Theorem stage through the gate: rc 1, 1, 1 (7.53 s, 8.70 s, 8.46 s), no .theorem written, error names append_square_sum, scatter_numerator, gram_psd_gate; failing goal "returns" at lines 25, 64, 112, as in the receipt's diagnostics. |
| 6 | (2) No --unproved fallback | confirmed (review: the ELF hash match is weak evidence, the ELF is only `mov $42; ret`) | reproduced by the verifier | The verifier's rebuild used only the verdict step, with --no-fallback and without --unproved (compiler help: --unproved = "allow an executable with no verdict; build and link require this"): rc 0, no moments.elf.axioms. Authors' verify.sh, re-read, also calls verdict without --unproved and tests that no .axioms exists; the ELF hash they recorded is the one the verifier's proved dev verdict produced. |
| 7 | (1)+(2) Published hash manifests: SHA256SUMS at d6bf657f and receipt.json at 493211f9 | partly | reproduced by the verifier | SHA256SUMS: 6/6 OK; all 12 fetched files equal their git blob sha at 493211f9. receipt.json artifacts: 6 of 14 match (Lib.antt, moments.rt, three mutant sources, moments.elf); moments.theorem and moments.typing differ on the verifier's toolchain (533,293 vs 533,365 bytes); 6 logs are not published. Pinned compiler 31a995f7… is on the test host; pinned core.contracts 5e9ac941…, core.theorem 1cd3969c…, core.typing d6afaec8… were not found. |
| 8 | (3) Limit: "it is not native parity over those 17,828 pairs" | confirmed | reproduced by the verifier | True of the publication: oracle.json has native_rattle_executed false and the published ELF holds no code for the 14 functions. After the verifier's run it no longer holds for a derived library: published moments.rt + 14 guarded C-ABI wrappers of the verifier's, proved (theorem, typing, verdict --image, rc 0), sha256 46d17d7f…5ae4. Over the same 17,828 pairs: 465,760 native checks, 0 mismatches (`results/out/native_A.json`). No published artifact has this parity. |
| 9 | (3) Limit: not a theorem of realizability (a certificate checks necessary conditions, not that a moment tuple came from real observations) | confirmed | reproduced by the verifier | Native calls into the verifier's proved library: fm_scatter_nonnegative(2,1,2) = 1 and fm_scatter_numerator(2,1,2) = 3, yet no two integers in 0..512 have sum 1 and square sum 2; fm_gram_psd_gate(2,3,2) = 1. The gates accept aggregates that no data produces, as the README says. Still true after the verifier's run. |
| 10 | (3) Limit: "not a theorem of arbitrary finite-sum provenance, Gram inequality for arbitrary real vectors, general rational/linear algebra, compiler correctness, or kernel correctness" | confirmed (review: the basis is only inferred) | inferred | Read from the source: all 14 contracts are scalar facts about u64 aggregates; no list, vector, real or rational type and no induction. Still true at 493211f9. The branch head 08849c6a… later adds a list-provenance folder that claims 13 theorems over finite lists of naturals; fetched, not rechecked. Compiler and kernel correctness are assumed by every run here, the verifier's included. |
| 11 | (3) Limit: "the separate 4GiB VAS-limited verdict printed that O3 library tables did not fit and the library was not optimized: no performance claim" | confirmed | reproduced by the verifier | Under ulimit -v 4 GiB the dev verdict (rc 0) prints "note: the address space has no room for O3's tables, so the library isn't optimized…" (142 bytes; receipt verdict.log 184 = 142 + 42 of time output). -O3 --no-fallback: rc 1 at 4 and 8 GiB ("O3 needs 9 GiB of address space for its tables"); rc 0 at 9, 10 and 12 GiB (3.3–3.8 s, max RSS 232 MB), ELF 63,352 bytes, exit 42. So only the 4 GiB cap caused it. Nobody measured performance. |

### The 14 contracts, one by one

Every row: theorem stage rc 0 on the published source; "native" counts are calls into the verifier's
derived wrapper library, inside the published precondition.

| # | Function and published contract | Verdict | Basis | Evidence |
|---|---|---|---|---|
| 1 | `append_count(n)`: requires `n ≤ 63`; ensures `result ≡ n + 1` | confirmed | reproduced by the verifier | Theorem rc 0. Fault m10 (returns 0 only at n = 63) rejected; control k01 (differs only at n = 64, outside requires) accepted. Native fm_append_count: 25,075 cases incl. all 64 in-domain values, 0 mismatches. |
| 2 | `append_sum(s, x)`: requires `s ≤ 32256 × x ≤ 512`; ensures `result ≡ s + x` | confirmed | reproduced by the verifier | Theorem rc 0. Fault m16 (`s + x + 1`) rejected. Native: 26,787 cases, 0 mismatches. |
| 3 | `append_square_sum(q, x)`: requires `q ≤ 16515072 × x ≤ 512`; ensures `result ≡ q + x * x` | confirmed | reproduced by the verifier | Theorem rc 0. Authors' fault bad_square (`q + x`) rejected. Native: 26,787 cases, 0 mismatches. |
| 4 | `append_product_sum(p, x, y)`: requires `p ≤ 16515072 × x ≤ 512 × y ≤ 512`; ensures `result ≡ p + x * y` | confirmed | reproduced by the verifier | Theorem rc 0. Fault m06 (`p + x * x`) rejected. Native: 30,513 cases, 0 mismatches. |
| 5 | `merge_count(a, b)`: requires `a + b ≤ 64`; ensures `result ≡ a + b` | confirmed | reproduced by the verifier | Theorem rc 0. Fault m17 (`a + b + 1`) rejected. Native: 27,211 cases incl. all 2,145 in-domain pairs, 0 mismatches. |
| 6 | `merge_sum(a, b)`: requires `a + b ≤ 32768`; ensures `result ≡ a + b` | confirmed | reproduced by the verifier | Theorem rc 0. Fault m07 (returns a) rejected. Native: 26,786 cases, 0 mismatches. |
| 7 | `merge_square_sum(a, b)`: requires `a + b ≤ 16777216`; ensures `result ≡ a + b` | confirmed | reproduced by the verifier | Theorem rc 0. Fault m18 (returns b) rejected. Native: 26,786 cases, 0 mismatches. |
| 8 | `scatter_nonnegative(n, s, q)`: requires `n ≤ 64 × s ≤ 32768 × q ≤ 16777216`; ensures `(result ≡ 1 × s * s ≤ n * q) ⊎ (result ≡ 0 × n * q + 1 ≤ s * s)` | confirmed | reproduced by the verifier | Theorem rc 0. Fault m03 (`<` for `<=`) rejected. Native: 72,119 cases incl. exact ties `s*s = n*q` and their neighbours, 0 mismatches. |
| 9 | `scatter_numerator(n, s, q)`: requires `n ≤ 64 × s ≤ 32768 × q ≤ 16777216 × s * s ≤ n * q`; ensures `result ≡ n * q - s * s` | confirmed | reproduced by the verifier | Theorem rc 0. Faults bad_scatter, m09 (precondition `s*s ≤ n*q` removed: goal overflow_sub), m11 (operands swapped), m15 (claims `1 ≤ result`) rejected. Native: 54,628 cases, 0 mismatches; equals the sum of squared pairwise differences on 77,656 vectors. |
| 10 | `population_denominator(n)`: requires `1 ≤ n × n ≤ 64`; ensures `result ≡ n * n × 1 ≤ result` | confirmed | reproduced by the verifier | Theorem rc 0. Fault m08 (`n * (n - 1)`) rejected. Native: 25,074 cases incl. all 64 in-domain values, 0 mismatches. |
| 11 | `sample_denominator(n)`: requires `2 ≤ n × n ≤ 64`; ensures `result ≡ n * (n - 1) × 1 ≤ result` | confirmed | reproduced by the verifier | Theorem rc 0. Fault m04 (requires weakened to `1 ≤ n`) rejected at the goal `1 ≤ result`. Native: 25,072 cases incl. all 63 in-domain values, 0 mismatches. |
| 12 | `covariance_magnitude(n, sx, sy, prod)`: requires `n ≤ 64 × sx ≤ 32768 × sy ≤ 32768 × prod ≤ 16777216`; ensures `(sx * sy ≤ n * prod × result ≡ n * prod - sx * sy) ⊎ (n * prod + 1 ≤ sx * sy × result ≡ sx * sy - n * prod)` | confirmed | reproduced by the verifier | Theorem rc 0. Faults m02 (`l + r`) and m12 (`sx * sx` in place of the cross term) rejected. Native: 96,830 cases, 0 mismatches; equals the absolute sum of pairwise difference products on 38,828 pairs. |
| 13 | `covariance_sign(n, sx, sy, prod)`: same requires as covariance_magnitude; ensures `(result ≡ 0 × n * prod ≡ sx * sy) ⊎ ((result ≡ 1 × sx * sy + 1 ≤ n * prod) ⊎ (result ≡ 2 × n * prod + 1 ≤ sx * sy))` | confirmed | reproduced by the verifier | Theorem rc 0. Fault m01 (codes 1 and 2 swapped) rejected. Native: 96,830 cases incl. exact ties, 0 mismatches; sign agrees with pairwise difference products on 38,828 pairs. |
| 14 | `gram_psd_gate(dx, dy, c)`: requires `dx ≤ 1073741824 × dy ≤ 1073741824 × c ≤ 1073741824`; ensures `(result ≡ 1 × c * c ≤ dx * dy) ⊎ (result ≡ 0 × dx * dy + 1 ≤ c * c)` | confirmed | reproduced by the verifier | Theorem rc 0. Faults bad_gram, m05 (bound 2^32: goal overflow_mul-c), m13 (inverted), m14 (c not squared) rejected; control k02 (bound 2^32 - 1) accepted. Native: 69,217 cases incl. c at `floor(sqrt(dx*dy))` and one above, products near 2^60, 0 mismatches. |

## The verifier's own oracle

`oracle/myoracle.py` (sha256 cc0de8dc…2af7), written by the verifier with Python int and
fractions.Fraction, plus statistics.pvariance and statistics.variance on Fractions as a library
reference. It shares only the three lines that regenerate the authors' 17,828 pairs. Expected values
come from rational definitions and from the unshifted signed data (pairwise difference sums,
mean-deviation variance and covariance), and every native result is also tested against the verifier's
transcription of the published ensures clause.

Native target: `moments_ffig.so` (sha256 46d17d7f…5ae4). It is the published moments.rt byte-for-byte
plus 14 total C-ABI wrappers of the verifier's, which test the published precondition at run time, call
the published function inside it and return 2^64-1 outside it. It passed theorem (rc 0, 11.65 s),
typing, and verdict -O3 --no-fallback --image (rc 0, 4.25 s); its sidecar lists 14 "proved C-ABI
exports". Called through ctypes, inside the preconditions only.

Cases, all with 0 mismatches:

- Function level: 629,715 cases (25,000 random per function, 350,000 in all, plus exhaustive small
  domains and boundary grids).
- The 17 published comparisons, one by one: 17 of 17.
- The authors' 17,828 pairs: 465,760 checks (moments built by native appends, scatter and covariance
  against pairwise differences, variances and covariances as Fractions, Gram gate at
  `floor(sqrt(dx*dy))` and one above, merges, pooled-scatter identity).
- 21,000 pairs of the verifier's own (two seeds, lengths 0 to 64, nine shapes): 568,681 checks.

Total 1,664,156 native comparisons, 0 mismatches. A further 82,652 out-of-domain probes returned the
sentinel; that tests the verifier's wrapper only.

Sensitivity of the harness: run against a Python model with one planted fault at a time it detected
22 of 22 faults, and the unfaulted model gave 0 mismatches in 321,715 + 109,681 checks. Against C
control libraries of the verifier's: the correct one gave 0 mismatches, four faulty ones gave 35 to
92,494 function mismatches each.

Not native: a transcription of the published bodies with checked u64 arithmetic also gave 0 mismatches
in 629,715 + 547,097 checks.

This is native parity for a library derived from the published source, not for any published binary.
None is published, and the published executable contains no code for the 14 functions.

## Planted faults and outcomes

All ran through gated.sh at the theorem stage (crate finite_moments, compiler sha256 e3139e4e…67ae), one
exact text edit each on the published `native-qualification/moments.rt`. "Rejected" means rc 1, no
.theorem written, and the error names the function. Each run took 7 to 9 s.

Faults of the verifier's that must be rejected: 19 planted, 19 rejected.

| Fault | Planted change | Outcome |
|---|---|---|
| m01 | covariance_sign codes 1 and 2 swapped (wrong sign) | rejected, goal returns line 102 |
| m02 | covariance_magnitude computes `l + r` instead of `l - r` | rejected, line 88 |
| m03 | scatter_nonnegative `<=` changed to `<` | rejected, line 58 |
| m04 | sample_denominator requires weakened from `2 ≤ n` to `1 ≤ n` | rejected (`1 ≤ result` fails), line 76 |
| m05 | gram_psd_gate bound on c raised from 2^30 to 2^32 | rejected, goal overflow_mul-c (`c*c < 2^64`) |
| m06 | append_product_sum uses `x*x` for `x*y` | rejected |
| m07 | merge_sum returns a (drops b) | rejected |
| m08 | population_denominator returns `n*(n-1)` | rejected |
| m09 | scatter_numerator precondition `s*s ≤ n*q` removed | rejected, goal overflow_sub-result |
| m10 | append_count returns 0 only at n = 63 | rejected |
| m11 | scatter_numerator operands swapped | rejected, goal overflow_sub-result |
| m12 | covariance_magnitude uses `sx*sx` in place of the cross term `sx*sy` | rejected |
| m13 | gram gate inverted | rejected |
| m14 | gram gate compares c, not `c*c` | rejected |
| m15 | scatter_numerator contract also claims `1 ≤ result` | rejected |
| m16 | append_sum adds 1 | rejected |
| m17 | merge_count adds 1 | rejected |
| m18 | merge_square_sum returns b | rejected |
| x02 | main calls append_count(64) | rejected, goal append_count-requires (`n ≤ 63` where n = 64) |

Every one of the 14 functions has at least one rejected fault.

The authors' three named variants (bad_square, bad_scatter, bad_gram), regenerated byte-identically:
all rejected.

Controls that must be accepted, and were (rc 0, theorem written): k01 append_count differs only at
n = 64, outside its requires; k02 gram bound on c set to 2^32 - 1, which still fits u64. Together with
m05 and m10 this shows the prover decides at the exact boundary.

Accepted by the prover: x01, main expects `append_count(2) == 4`. Theorem, typing and verdict all return
0 because main has no contract; the executable then exits 1 instead of 42. So the 17 comparisons are not
proved facts, only an exit code.

A merge that drops a cross term cannot be planted in the Rattle source: the pooled-scatter identity
exists only in oracle.py. Planted there it is detected, as were nine other faults in copies of oracle.py
(10 of 10). No fault that should have failed was accepted.

The exact edits are in `faults/mutants_manifest.json` and `faults/edits_not_in_mutants_manifest.diff`;
the outcome of each, with the error and the failing goal, is in `faults/results_mut1.jsonl`,
`faults/results_mut2.jsonl` and `faults/results_mut3.jsonl`.

## Wording that claims more than the evidence shows

| Published wording | What the evidence shows |
|---|---|
| Root README (commit 038d6673): "17 native self-test comparisons"; native-qualification/README: "checked 17 explicit Boolean comparisons" | The executable with the authors' hash has main = `mov $0x2a,%eax; ret`. Nothing is compared at run time; exit 42 shows only that compile-time folding agrees with the 17 expected constants. |
| "All 14 bounded public functions ... passed ... native verdict" | It reads as native evidence about the functions. The verdict's executable contains none of them; the evidence for the functions is the theorem stage. |
| "Impossible Gram and altered-value controls rejected" (17,828 each) | Both checks are tautologies that cannot fail for any data and never touch Rattle code. |
| "53,429 merges" | 35,655 are merges with an empty group, only 17,774 join two non-empty groups, and none merges product sums. |
| "17,828 vector pairs" | 16,276 (91%) have length 0 to 3 drawn from five values; 1,536 are random and 16 structured. |
| "Reusable code/proof API" | As written the functions cannot be exported from a proved shared library. The unmodified source gives "the program calls no foreign function, so it takes no --image"; C-ABI wrappers that keep the requires give "a proved program with foreign code can't have ... since foreign code may call it, and nothing holds that to its requires". Rattle callers are held to the preconditions (fault x02). |
| "Bounded rational statistics contracts" | No rational is formed. Numerators and denominators come from separate natural-number functions and nothing ties them together. |
| The 17 self-tests, presented as a check of the functions | They discriminate little: three of the verifier's four faulty C control libraries (32-bit square in the Gram gate, strict scatter gate, product sum wrong at x = y = 512) pass all 17. |
| verify.sh pins a "recovered minimal checked host bundle" | That bundle is not published, so the receipt cannot be re-run from the publication alone. |

## What could not be checked

- The verifier did not rebuild with the authors' exact pins. Their compiler (sha256 31a995f7…) is on the
  test host, but the core bundle their receipt pins (core.contracts 5e9ac941…, core.theorem 1cd3969c…,
  core.typing d6afaec8…) was not found in the directories searched there (depth 5, another agent's
  folder excluded). The verifier did not guess flags to rebuild a core. All its proof runs used the
  toolchain of the test host's build recipe (compiler e3139e4e…, core from dblock_proved, same logic
  manifest 7687711a…). Hence the receipt hashes of moments.theorem and moments.typing are not
  reproduced; the executable hash is.
- Six logs named in receipt.json are published as hashes only and cannot be checked.
- Native parity ran on a derived source, not on a published artifact. The unmodified source yields no
  exports, and the verifier's first wrapper variant, which kept the published requires, was refused at
  the shared verdict (rc 1, 14 errors). The guarded wrappers are the verifier's code.
- The verifier's first self-test runner (selftest_run.py) aborted with an AssertionError when a planted
  fault pushed a value outside a precondition. It was replaced with selftest_run2.py, which counts such
  aborts as detections; myoracle.py itself was not changed.
- The nine later commits on the branch (list-provenance, head 08849c6a…) were fetched but not rechecked.
- No performance was measured.
- Gate: 59 compiler runs, all opened; none returned 75. Some waited up to about 45 s for other
  compilers.

## Limits of this recheck

These come from the adversarial review of the three rechecks (a reviewer that saw only the reports).

- **One machine, one verifier, same prover.** The recheck is single-author, ran on the test host only
  and shares the authors' prover; its best results are on a library the verifier built.
- **Compiler build used.** Theorem, typing and verdict pass, but on compiler e3139e4e, not the authors'
  31a995f7 (which is on the test host, unused). The authors' toolchain is therefore unchecked.
- **Derived library, the verifier's own wrappers.** The 1,664,156 native comparisons are on a derived
  library. No published artifact has native parity.
- **Reproduced.** oracle.py rerun byte-identical; theorem, typing and verdict pass (on the other
  compiler build); 22 faults rejected; main is `mov $42; ret`; the native comparisons above.
- **Only re-read.** verify.sh.
- **Unchecked.** The authors' toolchain, six logs, nine later commits (list-provenance), performance.
- **Verdicts the review did not accept as given.** Claim 1 is marked "confirmed", but it is the authors'
  own script rerun and runs no Rattle code: "partly". One limit (claim 10) is "confirmed" on a basis
  that is only inferred. The ELF hash match is used as proof evidence, yet the ELF is only
  `mov $42; ret`; any source folding to 42 could give it. The verifier's own oracle partly checks a
  transcription of the ensures clause, and "22 of 22" counts aborts as detections.
- **What the proof does and does not show.** The proof mostly shows that functions compute the formula
  beside them, not that the formula is sound statistics. "17 native self-tests" overstates: the
  executable compares nothing at run time. The proof cannot be rerun from the publication alone
  (closure unpublished).

Next check suggested by the review: recheck the list-provenance commits at head 08849c6a (13 theorems,
unchecked).

## Files in this folder

Paths below the three subfolders keep the names of the verifier's working folder, so that scripts,
result tables and hash lists refer to each other consistently. Host paths were replaced while copying:
`<work>` (the verifier's working folder), `<toolchain>` (the toolchain of the build recipe:
`rattle-cdylib` and its `dblock_proved` core), `<closure>` (the checked logic and its hash list),
`<logic>` and `<logic-calltable>` (logic source folders), `<logic-profile>` (the folder of the logic
profile). Scripts therefore need these filled in before they run. Hash lists refer to the working
copies before this replacement.

### `oracle/` - the verifier's programs and wrapper source

| Path | Content |
|---|---|
| `myoracle.py` | The exact oracle and parity harness. Modes: `pure` (transcription against the reference, not native), `selftest`, `native LIB.so`. |
| `native_run.py` | The runner used for the recorded native runs: part A (functions, the 17 published comparisons, out-of-domain probes, the authors' pairs) and part B (the verifier's own pairs, by seed). |
| `selftest_run2.py` | Sensitivity test of the harness (the second version; the aborted first version is not included). |
| `cref/fm_c.c` | C control libraries for the harness: one correct, four faulty, chosen with `-DFAULT`. |
| `mk_ffig.py`, `ffig/moments_ffig.rt` | Generator and resulting wrapper source: the published `native-qualification/moments.rt` byte for byte, followed by the 14 guarded wrappers `fm_NAME` of the verifier's. |
| `mk_ffi.py` | Generator of the first wrapper variant, which kept the published `requires` and was refused at the shared verdict. |
| `pipe.py`, `pipe2.py`, `pipe3.py`, `pipe4.py` | Gated drivers: the stage chain; the theorem stage for each mutant; verdict variants (address-space cap and flags); the address space the `-O3` verdict needs. |
| `gated.sh` | The gate every compiler run went through: one run at a time, waits while another compiler is running, needs free memory, caps the address space, single thread. |

### `faults/` - planted faults, their edits and results

| Path | Content |
|---|---|
| `mk_mutants.py`, `mutants_manifest.json` | Generator and manifest (old text, new text, reason, SHA-256) of the authors' three variants, of m01 to m15 and of the two controls. |
| `edits_not_in_mutants_manifest.diff` | The edits of m16, m17, m18, x01 and x02 as `diff` output. Written while this bundle was prepared. |
| `results_mut1.jsonl`, `results_mut2.jsonl`, `results_mut3.jsonl` | One line per mutant: exit code, time, whether a theorem was written, the error and the failing goal. |
| `results_x01.jsonl` | Typing, verdict and execution of x01. |
| `mk_oracle_mut.py`, `out/authors_oracle_mutation.json` | The faults planted in copies of the authors' `oracle.py`, and the result of each. |

### `results/` - result tables and short logs

| Path | Content |
|---|---|
| `results_main.jsonl` | Theorem, typing, verdict and execution of the published source. |
| `results_vas.jsonl`, `results_vas2.jsonl` | Verdict variants under address-space caps, with the SHA-256 of each executable that was built. |
| `results_plainlib.jsonl` | Library stages on the unmodified source (refused at the shared verdict). |
| `results_ffi1.jsonl`, `results_ffi2.jsonl` | The first wrapper variant (refused at the shared verdict). |
| `results_ffig1.jsonl`, `results_ffig2.jsonl` | The guarded wrapper library (every stage passes). |
| `out/native_A.json`, `out/native_B1.json`, `out/native_B2.json` | The native parity runs against the wrapper library. |
| `out/oracle_pure.json` | The transcription run (not native). |
| `out/selftest2_a.json`, `out/selftest2_b.json`, `out/selftest2_c.json` | Sensitivity of the harness, fault by fault. |
| `out/cctl_0.json` to `out/cctl_4.json` | The harness against the C control libraries. |
| `out/authors_oracle_rerun.json` | Output of the rerun of the authors' `oracle.py`. |
| `out/recheck_manifest.json` | SHA-256 of 46 working files. |
| `logs/main_theorem.log`, `logs/main_typing.log`, `logs/main_verdict.log` | Compiler logs of the three proof stages on the published source. |
| `logs/plainlib_sharedverdict.log`, `logs/ffi_sharedverdict.log`, `logs/ffig_sharedverdict.log` | The two refusals and the accepted wrapper library (which lists the proved C-ABI exports). |
| `logs/vas_v4_dev.log`, `logs/vas_v4_O3nf.log`, `logs/vas2_v8g.log`, `logs/vas2_v9g.log` | Verdict runs under address-space caps of 4, 8 and 9 GiB: the note, the two errors, and the first size that passes. |

No binary and no generated proof artifact is included. `myoracle.py pure` and `myoracle.py selftest`
need only Python; the native mode needs the wrapper library, which can only be built with a Rattle
toolchain and its checked logic closure.
