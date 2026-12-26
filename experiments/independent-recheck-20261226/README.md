# Independent recheck of three additions to this fork

Date: 26 December 2026.

This folder records an independent recheck of three additions published in this Rattle fork:

1. x86 arithmetic semantics and its 21-function proof (`x86/`);
2. exact finite moments and Gram certificates (`moments/`);
3. a direct-SASS SwiGLU GPU kernel (`swiglu/`).

It is written for readers who did not see the work. Each folder README says what was reproduced, what
was only re-read from the authors' own records, what was found, and what the recheck itself could not
establish.

## How the recheck was done

Each addition was rechecked by one automated AI agent (a Claude model) working alone on one machine,
called "the test host" here: a KVM guest reporting Intel Xeon Skylake, with no GPU. The test host also
holds the authors' compilers and, for SwiGLU, the authors' working folder and non-public package; the
verifier read them where the tables say so. The folder READMEs call that agent "the verifier". A fourth
agent, given only the three reports and no tools, then reviewed the rechecks adversarially. Its
objections are reported in each folder under "Limits of this recheck", and in the claim tables wherever
it did not accept a verdict as given.

The numbers in these READMEs are taken from the verifier's reports and from the review, without
rounding. One fact was established after the reports were written; it is marked where it appears.

## Summary

| Addition | What reproduces | What was found |
|---|---|---|
| **x86 arithmetic, register-alias and flag semantics**, with a 21-function proof. Commits `683171ed30bb5ca6a5c9e99e807b58ff10dabb9b` and `6857910795238914b63c9f60ad8bc413f5eb1d28`. | The authors' hardware test, rerun, printed output byte-identical to their log: 767,192 arithmetic cases, 256 AH writes, the same six mutant counts. Both crates (10 + 11 functions) pass theorem, typing and verdict; with the authors' compiler both executables match the published digests and the six control logs match exactly. All 21 faults the verifier planted were rejected. The verifier's own oracle ran 46,296,464 real instructions (second seed: 70,296,464) against its model, the authors' C spec and the Rattle functions (as a hand transcription and as a derived library with the verifier's wrappers): 0 mismatches. | The test compares RAX and six flags, not the full register state. 18 of 21 contracts restate the function body; flags are 8-bit only; there is no 64-bit Rattle function. A variant with a non-x86 AF rule passes the whole pipeline; only the verifier's oracle catches it (3,608,872 mismatches). The published functions cannot be C exports as written. The two verdict executables contain none of the checked functions (found after the report). The core closure is not published, so the authors' script cannot be run as written. |
| **Exact finite moments and Gram certificates.** Commits `d6bf657f9ad1ad5d2828d2c606a05755449d340e` and `493211f966bd158d3ebaade347a7d8746682cc2a`. | The published oracle.py re-ran to a byte-identical oracle.json (17,828 pairs, 53,484 identities, 53,429 merges). Theorem, typing and verdict pass on the published source, on a different compiler build from the authors'; a dev verdict gave an executable byte-identical to the authors' receipt hash. The authors' three false variants and 19 faults of the verifier's were rejected. A library derived from the published source agreed with the verifier's exact oracle on 1,664,156 native comparisons: 0 mismatches. | The executable's `main` is `mov $0x2a,%eax; ret`: the 17 comparisons are folded at compile time, so "17 native self-test comparisons" is not run-time evidence. The oracle's two "controls" cannot fail, and 35,655 of the 53,429 merges are with an empty group. The functions cannot be exported from a proved library as written. The pinned core bundle was not found, and the nine later commits on the branch were not rechecked. |
| **Direct-SASS SwiGLU GPU kernel.** Commit `a5cc919`. | No GPU was used. Re-emission from the public source gives the cubin SHA-256 71ea1ddb…4c62 and all 13 baseline hashes. All 24 instruction words decode to the published nvdisasm tokens, and cubin words 0-20 equal the AnTT program. The kernel's AnTT theorem file passes the theorem stage (in a stub crate of the verifier's) and rejects 7 semantic faults. The verifier's float32 model matches the receipt's fixed-case numbers (max abs exactly, max rel to one float32 step at x=-64). | Every GPU result, the timings and the full-crate build are re-read only. The proof covers no scheduling: the theorem still passes with all 12 body control words and the store's set to zero. The authors' three mutants exercise only the word-equality binding. The 309,458,174-byte figure is wrong (309,894,001). The cubin, the `.so` and the package SHA256SUMS are not public. In the verifier's model the error reaches 62.5 ULP on `\|x\|<=80`. |

## One finding that affects all three self-test executables

Three executables that return 42 stand behind the published self-tests: two in the x86 addition (crates
x86arith and x86flags) and one in finite moments. In all three the self-test is folded at compile time.

- **Finite moments** (from the verifier's report). objdump of the ELF with the authors' hash shows that
  finite_moments::main is `mov $0x2a,%eax; ret`, and it is the crate's only symbol. The 17 comparisons
  are folded at compile time; no machine code of the 14 functions runs. Exit 42 shows only that
  compile-time folding agrees with the 17 expected constants.
- **x86** (established after the reports were written). Disassembly of the x86 verdict executables (the
  two whose SHA-256 begin `c7d046b9` and `0c98156e`, matching the published digests, and the rebuilds on
  the newer compiler (the build.py toolchain, compiler e3139e4e)) shows that `main` is
  `mov $0x2a,%eax; ret` and is the crate's only symbol. As with finite moments, the self-test is folded
  at compile time: the executable contains none of the checked functions, so exit code 42 is not
  run-time evidence about them.

So in neither addition does the exit code say anything about how the functions behave when they run.
What remains is the proof pipeline itself and, at run time, the verifier's own oracles, which called
libraries derived from the published sources with the verifier's wrappers.

Among the SwiGLU claims the verifier was given there is no self-test executable of this kind; the build
product there is a shared library, not an executable. The nearest caution in that folder is a
different one: several fields of the GPU receipt are literals written after an assert, not measured
values.

## Three things to know

These are the adversarial reviewer's three points, restated.

1. **x86 and finite moments: the proofs are narrower than the headlines.** For the most part they show
   that each function computes the formula written beside it. They do not show that the formula is what
   an x86 processor does, or that it is sound statistics. A wrong AF rule put in both the body and the
   contract still passes and returns 42. "Native proof qualified", "exported functions" and "17 native
   self-tests" say more than that; the finite-moments executable compares nothing at run time (and, as
   found later, neither do the two x86 executables). Neither proof can be rerun from the publication
   alone, because the core closure it depends on is not published.
2. **SwiGLU: the GPU evidence is one run, and the proof does not cover scheduling.** GPU behaviour and
   the published speedups (3.315x over the Rattle composition, 1.853x over PyTorch eager) rest on a
   single run that was not repeated, on a GTX 1650 that the receipts do not identify further. The proof
   ignores scheduling: it still goes through with the control words set to zero. "Three proof-negative
   controls" and "deterministic across 128 launches" say more than was done. The cubin, the `.so` and
   the manifest are not public.
3. **Other overstated wording, and the limits of the rechecks themselves.** "Full register-state" was
   RAX and six flags; the "six lowering strategies" were six counters; the oracle "controls" cannot
   fail. The rechecks have limits of their own: each had a single author, they use the same prover as
   the authors, and their strongest results are on libraries the verifier built itself.

## Suggested next checks

- **x86:** a second person reruns the hardware oracle against the Rattle functions on a different CPU
  family.
- **Finite moments:** recheck the list-provenance commits at branch head 08849c6a, which claim 13
  theorems and were not checked here.
- **SwiGLU:** rerun the GPU suite on another sm_75 card, comparing every launch, with a cubin whose
  control words are zeroed as a negative control.

## How to read the claim tables

Each folder README has a table of every claim the verifier examined, with a verdict, a basis and one
line of evidence.

- Verdict: *confirmed*, *partly*, *contradicted*, *not reproduced*, *not checked*.
- Basis: *reproduced by the verifier* (rerun or recomputed on the test host); *re-read from the authors'
  receipt* (the authors' own record was read, nothing was rerun); *inferred* (reasoned from files or
  history); *not checked*.

A claim that is only re-read is weak evidence: it shows what the authors recorded, not that it is so.

## Layout

```
experiments/independent-recheck-20261226/
  README.md      this file
  SHA256SUMS     SHA-256 of every other file in this folder, relative paths
  x86/           README.md, oracle/, faults/, results/
  moments/       README.md, oracle/, faults/, results/
  swiglu/        README.md, oracle/, faults/, results/
```

In each of the three folders:

- `oracle/` holds the verifier's own oracle programs and models, the wrapper sources and the scripts
  that drove the compiler;
- `faults/` holds the lists of planted faults with their one-line edits and the result of each;
- `results/` holds small result tables and the short logs that carry the key numbers.

Everything here is text. The authors' files are not copied as such; they are cited by commit and path.
Authors' text does appear in these places: the wrapper sources begin with the published source, byte for
byte; the outputs of rerunning the authors' own programs repeat what those programs print; compiler logs
quote the lines they complain about; the fault generators, manifests and .diff files quote the source
lines they change; the oracles transcribe the published C spec, function bodies and contracts; and
swiglu/results/pin_history.tsv quotes commit subjects. No binary and no generated proof artifact is
included. In copied scripts and logs, paths of the test host were replaced by placeholders such as
`<work>`, `<toolchain>` and `<logic>`; each folder README lists the ones it uses. To check the bundle,
run `sha256sum -c SHA256SUMS` in this folder.

## Status

This folder is an addition made in this fork, under the repository's Apache-2.0 licence. It is not
supported or endorsed by Anthropic. It describes the named commits only; the authors may have updated
their work since.
