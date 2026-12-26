# Independent recheck: x86 arithmetic, register-alias and flag semantics

One of three folders under `experiments/independent-recheck-20261226/`. The top-level README gives the
date, the scope and the licence note.

In this file "the verifier" is the single automated agent that did this recheck, alone, on one machine
("the test host"). "The authors" means whoever published the addition; the report does not say who they
are. All numbers are taken from the verifier's report without rounding. "Reproduced" always means
reproduced on the test host.

## What was checked

| Publication | Commit | Branch |
|---|---|---|
| Hardware differential test; its Rattle contracts were not compiler-checked at this commit | `683171ed30bb5ca6a5c9e99e807b58ff10dabb9b` | `experiments/x86-integer-semantics-20261226` |
| Checked 21-function proof (theorem, typing, native verdict) | `6857910795238914b63c9f60ad8bc413f5eb1d28` | `experiments/x86-integer-semantics-checked-20261226` |

Both are under `rattle/experiments/x86-integer-semantics/` in the fork (the proof in its `qualification/`
subfolder). The verifier fetched 8 + 42 files; the git blob SHA of every one equals the GitHub tree
listing, and the 8 files of the first commit are unchanged in the second. Those files are not copied
here: `results/tree.683171e.tsv` and `results/tree.c2q.tsv` list their paths and blob SHAs. The
verifier also fetched four revisions of the fork's own README; wording quoted below from "the fork
README" comes from them.

"The build.py toolchain" below is the Rattle toolchain of the test host's build recipe `build.py`
(compiler binary `rattle-cdylib`, SHA-256 beginning e3139e4e). "The authors' compiler" is the binary
whose SHA-256 begins 31a995f7.

## Result in brief

Every result the verifier could rerun reproduces; some published wording claims more than was done.

- **Hardware test.** The authors' `differential.c`, built as their README says, printed output
  byte-identical to `actual.log` on the test host: 767,192 arithmetic cases, 256 AH writes and the same
  six mutant counts. It checks six flags and RAX only, not the full register state.
- **Proof.** Both crates (10 + 11 functions) pass theorem, typing and verdict through the gate with the
  build.py toolchain; both executables return 42. With the authors' compiler (sha 31a995f7) both ELFs
  match the published digests and the six control logs match exactly. All 21 faults the verifier planted
  were rejected.
- **The verifier's own oracle.** 46,296,464 real instructions (second seed: 70,296,464), 200 instruction
  forms, all 15 registers and the flags checked against the verifier's model, the authors' C spec and
  the Rattle functions (transcribed, and as a proved shared library): 0 mismatches.
- **Limits of what was published.** 18 of 21 contracts restate the function body, flags are 8-bit only,
  there is no 64-bit Rattle function, and the authors compared the Rattle functions with nothing beyond
  26 witness values. A variant with a non-x86 AF rule passes the whole pipeline and returns 42; only the
  verifier's oracle catches it (3,608,872 mismatches). The README's small print admits this scope; its
  headline does not. The published functions cannot be C exports as written, so the library test used
  guard wrappers.
- **Not checkable.** The unpublished core closure hashes, and the theorem/typing digests (those files
  embed paths).

## Established after the report was written: the executables contain none of the checked functions

Disassembly of the x86 verdict executables (the two whose SHA-256 begin `c7d046b9` and `0c98156e`,
matching the published digests, and the rebuilds on the newer compiler (the build.py toolchain, compiler
e3139e4e)) shows that `main` is `mov $0x2a,%eax; ret` and is the crate's only symbol.

As with finite moments (see `../moments/README.md`), the self-test is folded at compile time: the
executable contains none of the checked functions, so exit code 42 is not run-time evidence about them.

This was established after the verifier's report and the adversarial review were written. The review had
left it open ("ELFs never disassembled: 'returns 42' may be compile-time folding, as in Moments"); it is
now settled. Read every "returns 42" and "rc42" below with this in mind. What remains as evidence about
the 21 functions is the proof pipeline itself (theorem, typing, verdict) and, at run time, only the
verifier's oracle, which called a library derived from the published source (see below).

## Claims

Verdict: confirmed, partly, contradicted, not reproduced, not checked.
Basis: *reproduced by the verifier* (rerun or recomputed on the test host); *re-read from the authors'
receipt* (the authors' own record was read, nothing was rerun); *inferred* (reasoned from files or
history); *not checked*. Where the adversarial review did not accept a verdict as given, the verdict
cell says so. The leading "(1)" to "(4)" are the numbers of the published claims the verifier was given.
In claim 8 the published wording names a machine; it is given here as "the test host".

| # | Claim | Verdict | Basis | Evidence |
|---|---|---|---|---|
| 1 | (1) 767,192 actual native ADD/ADC/SUB/SBB differential cases passed, all six flags and full register-state checks, plus 256 high-byte writes (commit 683171ed30bb5ca6a5c9e99e807b58ff10dabb9b, branch experiments/x86-integer-semantics-20261226) | partly | reproduced by the verifier | `cc -std=gnu11 -O2 -Wall -Wextra -Werror differential.c; ./differential` on the test host (Skylake Xeon KVM guest): rc 0, stdout byte-identical to actual.log (sha256 d7a04791...3681): 767,192 = 524,288 (8-bit exhaustive) + 3 x 80,968; 256 AH writes. -O0 and -mno-red-zone builds give the same output. 9/9 faults the verifier planted in copies of its spec() made it exit 1. Not supported: "full register-state". The harness compares six flags and the 64-bit RAX only, on one register pair (RAX, RCX). |
| 2 | (2) Six deliberately incorrect lowering strategies were exposed | confirmed (review: partly at most) | reproduced by the verifier | Same run: mutant_0..5 = 80968, 605256, 191798, 382220, 371537, 383184, identical to actual.log. They are six counters over hardware results (32-bit write keeps upper half; 8/16-bit write zero-extends; carry-in lost; CF equals OF; AF always 0; PF always 0). Only mutant_2 runs a changed spec; no lowering was built and none touches the Rattle contracts. The verifier's own oracle's self-test detected 26/26 wrong rules, including analogues of all six. |
| 3 | (3) A checked 21-function proof (theorem, typing, native verdict) was published later, commit beginning 68579107 | confirmed | reproduced by the verifier | Full SHA 6857910795238914b63c9f60ad8bc413f5eb1d28, branch experiments/x86-integer-semantics-checked-20261226. gated.sh + rattle-cdylib e3139e4e (build.py flags): x86arith theorem rc0 6.957s, typing rc0 2.400s, verdict -O3 --no-fallback rc0 3.590s, ELF rc42; x86flags rc0 8.454s/2.564s/3.935s, ELF rc42. Authors' compiler sha 31a995f7, run_checked.sh shape, 4 GiB cap: all rc0 (6.0/2.1/2.9s; 6.2/2.6/3.1s), semantics.elf c7d046b9... and flags.elf 0c98156e... equal the published digests, both rc42. |
| 4 | (3, rest of the build.py recipe on the published source; the verifier's step, not a published claim) bodies, object, imports --library, cc -shared, verdict --image | partly | reproduced by the verifier | Same gated chain, x86arith/x86flags: bodies rc0 0.072s/0.078s; object -O3 --no-fallback rc0 0.058s/0.074s (note: "this code is specialized, so no theorem covers it"); imports --library rc0 0.014s/0.014s; cc -shared rc0 0.063s/0.043s; verdict --image rc1 0.667s/0.754s: "the program calls no foreign function, so it takes no `--image`". The published source has no C-ABI function; nm -D base.so lists no defined symbol. 105 gated compiler runs in total, gate never closed. |
| 5 | (3) Six false contract controls rejected by the intended proof goal, not syntax errors: bad_adc, bad_al, bad_eax, carry8, parity8, overflow_shifted | confirmed | reproduced by the verifier | mut.sh through the gate: lost_carry, clear_al_upper, preserve_eax_upper, bad_carry, bad_overflow, bad_parity each theorem rc1 with "has goals that its tactic doesn't prove" at the intended goal, on both compilers (4.7-5.2s and 3.9-4.9s). With the authors' compiler all six logs are byte-identical to the published .log files after replacing the verifier's directory by checked-v3/ or flags-v1/ (cmp). |
| 6 | (4) The README's own statement of what is proved and what is only tested (arithmetic contracts proved; hardware conformance and 64-bit only tested; witnesses are not an exhaustive parity test; first commit's contracts not compiler-checked) | confirmed | reproduced by the verifier | Holds where the verifier could test it: no 64-bit Rattle function exists; flags-v1 is 8-bit only; the two mains make 10 and 16 witness comparisons; checked-v3 equals the staged source modulo blanks plus main; the staged source fails with 9 syntax errors (log byte-identical to checked-v1/theorem.log). The authors never ran the Rattle functions against hardware, as the README says; the verifier's oracle did: 0 mismatches. A non-x86 AF variant passes theorem, typing, verdict and returns 42. |
| 7 | (4) Compiler source commit 8d8f60e3..., compiler SHA256 31a995f7...; checked logic manifest (42 libraries, 1759 logic files) SHA256 7687711a... | confirmed (review: only the binary hash was reproduced, the source commit was re-read) | reproduced by the verifier | sha256sum of the authors' compiler binary on the test host = 31a995f7...587a, and its recovery_receipt.json names source_revision 8d8f60e36bb5.... sha256sum of the logic manifest verdict.hashes = 7687711a...f985; awk counts 42 lines and 1759 file names in it. A core.rti with sha256 aa4265f6... exists on the test host and the verifier used it. |
| 8 | (4) Minimal closure hashes (core.contracts 5e9ac941..., core.theorem 1cd3969c..., core.typing d6afaec8...); original failed syntax log digests b0357b3a... and 2e86a48e...; one-CPU 4 GiB guard, no execution on the test host | not checked | not checked | Closure not published. None of the 15 core.contracts and 14 core.theorem files found in the directories searched on the test host has sha 5e9ac941... or 1cd3969c.... Digests b0357b3a... and 2e86a48e... belong to unpublished logs that still had paths; the checked-v2 source is not published. The run conditions (one CPU, 4 GiB guard, nothing executed on the test host) cannot be checked; the published O3 note does reappear when the verifier runs their compiler under a 4 GiB cap. |
| 9 | (4) Artifact digest sidecars are SHA256 of the generated theorem, typing and ELF bytes | partly | reproduced by the verifier | ELF digests reproduced exactly (see 3). The theorem and typing digests cannot be reproduced on another machine: those files embed absolute paths (the verifier's hold its folder twice and the core folder once). The verifier's: semantics ef41111b.../2679e6bc..., flags ccce972b.../d8e88f72...; published: 72dbabdc.../b7cf5667... and 7f8229c2.../189c0ee8.... |
| 10 | (1) Published hash manifest SOURCE.sha256 | confirmed | reproduced by the verifier | sha256sum -c SOURCE.sha256: 7/7 OK (README.md, semantics.rt, differential.c, actual.log, three mutants). The git blob SHA of all 8 + 42 fetched files equals the GitHub tree listing, and the 8 files of the first commit are unchanged in 68579107. The qualification directory has no hash manifest of its own, only digests of files that are not distributed. |
| 11 | (3) No `--unproved` or new axiom sidecar was used | confirmed (review: reproduced only for the recheck's own build; for the authors' run it was re-read) | reproduced by the verifier | run_checked.sh contains no --unproved. Rebuilding the published sources with either compiler wrote no .axioms file (ls b/v3 b/fl b/old_v3 b/old_fl). An .axioms file appears only for the verifier's wrapper libraries, where it lists the proved C-ABI exports. The authors' own run is not otherwise evidenced: receipts hold theorem.rc and native.rc but no typing.rc or verdict.rc. |

## The verifier's own oracle

`oracle/oracle.c` (457 lines, the verifier's own; `gcc -std=gnu11 -O2 -mno-red-zone`). An assembly
trampoline loads all 15 general registers (every one except RSP) and RFLAGS (carry-in in CF, the other
five status flags random), runs one real instruction, then stores all registers and RFLAGS with pushfq.

Forms: 200. ADD/ADC/SUB/SBB at 8/16/32/64 bits on 8 register pairs (destinations RAX, RBX, RSI, R9, RBP,
R15, plus same-register RAX and R12), 8 high-byte forms (AH, BH, CH, DH as destination or source), and
40 MOV forms. Inputs: 8-bit exhaustive with both carry-ins; 49/57/64 edge values at 16/32/64 bits, all
pairs (0, 1, max, sign boundaries, 0x0f/0x10 nibble boundaries); related operands; uniform random.

Run 1: 46,296,464 instructions, 0 mismatches.

- Arithmetic 43,956,352: 8-bit 18,948,608; 16-bit 8,281,664; 32-bit 8,335,936; 64-bit 8,390,144.
  Uniform random cases per width: 8,000,000 / 4,800,000 / 4,800,000 / 4,800,000.
- MOV 2,340,112. Instructions with a high-byte operand: 9,205,376.

Run 2 (other seed, 1,000,000 random pairs per primary form): 70,296,464 instructions, 0 mismatches.

What each real instruction was compared with, run 1:

- the verifier's own carry-chain model and alias rule: every case, all 15 registers and 12 flag bits
  (648,150,496 other-register comparisons);
- the published C `spec()`, transcribed: 37,450,624 cases, 8,390,144 of them 64-bit;
- the 21 published Rattle functions, as a C transcription and as exports of a proved shared library:
  packed result and carry 35,566,208; six 8-bit flags 18,948,608; alias writes 37,473,552;
- library against transcription: 3,362,769 comparisons.

Alias rules against real instructions: 8,761,928 32-bit writes, every one with a non-zero upper half
before and zero after; 8,700,872 16-bit, 13,106,720 low-byte and 6,904,032 high-byte writes left every
other bit unchanged.

The library: built from the published source with guard wrappers appended (`x_NAME` checks the published
bounds, then calls `NAME`; the 21 functions byte-identical). It passed every build.py stage including
`verdict --image`. It is a derived library, not a published artifact.

The authors' test, for comparison: 767,192 arithmetic cases (8-bit 524,288; 80,968 per other width,
80,000 of them random) and 256 MOV to AH, one register pair, RAX and six flags compared. The verifier's
run 1 has 57 times as many arithmetic cases.

## Planted faults and outcomes

Prover level: 21 faults planted in copies of the two published sources, one change each, theorem stage
through the gate with the build.py compiler. All 21 were rejected (rc 1, "has goals that its tactic
doesn't prove", at the intended goal). None was accepted.

| Group | Faults | Outcome |
|---|---|---|
| Body changed, contract untouched (16) | sbb8_swapped_operands, sbb16_borrow_in_ignored, sbb32_carry_out_dropped, adc32_carry_out_dropped, ah_clobbers_al, ah_clears_upper48, ax_zero_extends, sbb_carry_out_ignores_borrow_in, sub_overflow_uses_add_rule, add_overflow_ignores_carry_in, parity_ignores_bit7, parity_odd_instead_of_even, aux_carry_ignores_carry_in, aux_borrow_ignores_borrow_in, sign_from_bit6, zero_inverted | all rejected |
| Contract made false (5) | sbb8_carry_bound_dropped (fails the subtraction-underflow goal), false_range_adc8_511, false_range_sbb32_tight, false_bit_auxsub_lt1, caller_violates_bound (fails addcarry8-requires in main) | all rejected |
| Control | equiv_adc8_reordered (body written c + b + a) | accepted, as it should be |
| Contract and body changed together | consistent_not_x86_auxsub: the contract and the body of auxsub8 are changed together to ignore the subtrahend's low nibble | accepted: it passes theorem, typing and verdict, its executable returns 42, and it also builds as a proved C library. Against real SUB/SBB the verifier's oracle finds 3,608,872 AF mismatches. This is not a prover defect: the contract only restates the body. |
| False witness in main | 510 for 511 | still proves; the executable returns 1, so the 42 does depend on the witnesses |

Harness level: the oracle's self-test detected 26 of 26 wrong rules; the authors' harness exited 1 on
9 of 9 faults the verifier planted in copies of its `spec()`.

The exact one-line edits are in `faults/tools/gen_manifest.json` and
`faults/edits_not_in_gen_manifest.diff`; the outcome of each is in `faults/m/v3/stages.tsv` and
`faults/m/fl/stages.tsv` (name, exit code, seconds), with one compiler log per fault beside them.
The adversarial review notes that "21 of 21 faults rejected" is near-automatic, since 18 of 21 contracts
restate the body.

## Wording that claims more than the evidence shows

| Published wording | What the evidence shows |
|---|---|
| "full register-state checks" (fork README revisions 8f77fd8 to 038d667; dropped at 2de0004) | The harness compares RAX and six flags, nothing else. The experiment README says "full RAX", which is accurate. |
| "Six deliberately incorrect lowering strategies" | Six inline counters over hardware results, three of them just "CF differs from OF", "AF was set", "PF was set". No lowering was built. The counts themselves are right. |
| "21 bounded exported functions", "10 exports", "11 exports" | They are `pub fn` items in two binary crates. The shared object built from the source defines no symbol, and once marked `extern "C"` they are refused as proved exports ("nothing holds that to its `requires`"). |
| Headline "x86 arithmetic, register-alias and flag semantics - native proof qualified" | 18 of the 21 contracts restate the body formula plus a bound; only write_al, write_ax and write_ah state something independent. Flags are 8-bit only, there is no 64-bit function, and nothing proved ties a formula to x86. The qualification README says most of this; the fork README line does not. |
| "Each actual theorem/typing/verdict returned zero" | The receipts hold theorem.rc and native.rc only, no typing.rc or verdict.rc. The verifier reproduced rc 0 itself. |
| "Reproduction requires this exact checked closure and compiler" | The closure is not published, so run_checked.sh cannot be run by an outsider. A different closure with the same compiler gave the same ELF digests and control logs. |
| checked-v3/semantics.rt still opens with "NOT compiled/proved in this stage" | The README acknowledges it. |

Claimed, and supported by neither the authors' receipts nor the verifier's runs: that their test checked
the full register state; the core.contracts, core.theorem and core.typing hashes; the two original
syntax-log digests; the stated run conditions (one CPU, 4 GiB, nothing executed on the test host).

## What could not be checked

- The authors' core closure is not published and not on the test host, so run_checked.sh could not be
  run as written. The verifier used their compiler (same sha256, present on the test host) with another
  closure found on the test host, whose core.rti has the stated hash.
- Theorem and typing digests cannot match: those files embed absolute paths. The original v1/v2 log
  digests and the v2 source are unpublished.
- No shared library can be built from the published functions as they stand. `verdict --image` refuses
  the source (no foreign function) and refuses the functions once marked `extern "C"` (their
  `requires`). The base.so from `cc -shared` holds unfilled trampolines; calling it segfaulted (exit
  139). The library comparison therefore uses the verifier's guard wrappers.
- One machine only: a KVM guest reporting Intel Xeon Skylake. Not tested: other CPUs, memory or
  immediate operands, other instructions.
- A slip in the verifier's own log: `driver.log` in b/old_v3 and b/old_fl prints "execute direct_rc=0";
  the real exit code 42 is in their `stages.tsv`.
- The gate never closed; all 105 compiler runs went through it. Nothing was written outside the
  verifier's folder (103 MB).

## Limits of this recheck

These come from the adversarial review of the three rechecks (a reviewer that saw only the reports).

- **One machine.** Everything ran on one KVM guest. Other CPUs are unchecked.
- **Derived library, the verifier's own wrappers.** The oracle's own model against a real CPU is
  independent. The Rattle leg is a hand transcription plus a derived library with the verifier's own
  wrappers.
- **Compiler builds used.** The proof stages were rerun with two compilers: `rattle-cdylib` e3139e4e
  with the build.py flags, and the authors' compiler 31a995f7 in the shape of their run_checked.sh. The
  authors' closure is not published, so the second run used a different closure.
- **Reproduced.** The authors' hardware test rerun byte-identical; both crates pass theorem, typing and
  verdict on two compilers; ELF digests and six control logs match; the verifier's oracle on 46,296,464
  real instructions, 0 mismatches.
- **Only re-read.** The compiler source commit; "no --unproved" in the authors' own run.
- **Unchecked.** Closure hashes, log digests, run conditions, other CPUs.
- **Verdicts the review did not accept as given.** Claim 2 is marked "confirmed", yet its evidence says
  six counters and no lowering built: "partly" at most. The compiler pin and "no --unproved" are marked
  reproduced; only the binary hash and the recheck's own build were. "21 of 21 faults rejected" is
  near-automatic, since 18 of 21 contracts restate the body.
- **Single verifier, same prover.** The recheck is single-author and shares the authors' prover; its
  best results are on libraries the verifier built.
- **What the proof does and does not show.** The proof mostly shows that functions compute the formula
  beside them, not that the formula is x86 behaviour: a wrong AF rule in both body and contract still
  passes and returns 42. The proof cannot be rerun from the publication alone (closure unpublished).

Next check suggested by the review: a second person reruns the hardware oracle against the Rattle
functions on another CPU family.

## Files in this folder

Paths below the three subfolders keep the names of the verifier's working folder, so that logs, scripts
and hash lists refer to each other consistently. Host paths were replaced while copying:
`<work>` (the verifier's working folder), `<toolchain>` (the build.py toolchain: `rattle-cdylib` and its
`dblock_proved` core), `<authors-toolchain>` (the folder of the authors' compiler), `<closure>` (the
folder of the core closure used with the authors' compiler; its checked logic and hash list were used in
all runs), `<logic>` and `<logic-calltable>` (logic source folders), `<lane-recipe>` (the folder of
`build.py`). Scripts therefore need these filled in before they run. Hash lists refer to the working
copies before this replacement. Line 1 of `oracle/oracle.c` (a comment) was also changed while this
bundle was prepared, so the SHA-256 of that file no longer equals its entry in
`results/MY_FILES.sha256`.

### `oracle/` - the verifier's programs and wrapper sources

| Path | Content |
|---|---|
| `oracle.c` | The native differential oracle. The build line is in its header comment; options are read at the top of `main` (`--selftest`, `--seed`, `--nrand`, `--lib-arith`, `--lib-flags`, `--prefix`). |
| `tools/genw.py` | Writes the two wrapper sources from the published sources. |
| `b/v3w/semantics.rt`, `b/flw/flags.rt` | The wrapper sources as built. Each is the published file (`qualification/checked-v3/semantics.rt`, `qualification/flags-v1/flags.rt` at the second commit) up to its `main`, byte for byte, followed by the verifier's guarded `extern "C"` wrappers `x_NAME` and a `main` that makes the authors' witness calls through them. |
| `tools/build.sh` | The stage chain with the build.py flags: theorem, typing, verdict, execute, bodies, object, imports, `cc -shared`, `verdict --image`. |
| `tools/old.sh` | The authors' run_checked.sh command shape with the authors' compiler. |
| `tools/stage.sh` | Runs one stage and appends its name, exit code and seconds to `stages.tsv`. |
| `tools/logic.args` | The logic arguments passed to the proof stages (theorem, typing, verdict). |
| `gated.sh` | The gate every compiler run went through: one run at a time, waits while another compiler is running, needs free memory, caps the address space, single thread. |

### `faults/` - planted faults, their edits and results

| Path | Content |
|---|---|
| `tools/gen.py`, `tools/gen_manifest.json` | Generator and manifest (old text, new text, SHA-256) of the generated variants: planted faults, the accepted control, the non-x86 variant and the `extern "C"` variants. It also copies the authors' six controls. |
| `edits_not_in_gen_manifest.diff` | The edits of the planted faults written by hand, of the false witness and of the non-x86 wrapper source, as `diff` output. Written while this bundle was prepared. |
| `tools/mut.sh`, `tools/mutold.sh` | Theorem-stage runners for the build.py compiler and for the authors' compiler. |
| `m/v3/`, `m/fl/` | The verifier's faults in `semantics.rt` (crate x86arith) and in `flags.rt` (crate x86flags): `stages.tsv`, `driver.log` and one compiler log per fault (`log.NAME.txt`). |
| `a/v3/`, `a/fl/` | The authors' six controls rerun with the build.py compiler: `stages.tsv`, `driver.log`. |
| `ao/v3/`, `ao/fl/` | The same six rerun with the authors' compiler. |
| `theirs/mutate.py` | The faults planted in copies of the authors' `spec()` in `differential.c`. Its printed result was not saved to a file; the outcome (9 of 9 exit 1) is recorded in the report only. |

### `results/` - result tables and short logs

| Path | Content |
|---|---|
| `oracle/full_proved.out` | Oracle run 1, with the two proved wrapper libraries loaded. |
| `oracle/full_seed2.out` | Oracle run 2 (other seed). |
| `oracle/selftest.out` | The oracle's self-test. |
| `oracle/variant.out`, `oracle/variant.err` | The oracle against the wrapper library built from the non-x86 AF variant, and the first mismatches it printed. |
| `oracle/full_base.rc` | Exit code of the attempt to call the plain `base.so`. |
| `theirs/run1.out` | Output of the rerun of the authors' harness. |
| `b/DIR/stages.tsv`, `b/DIR/driver.log` | Stage name, exit code and seconds for each build directory listed below. |
| `b/v3/log.object.txt`, `b/v3/log.shared_verdict.txt` | The object-stage note and the refusal of `verdict --image` on the published source. |
| `b/v3x/log.shared_verdict.txt`, `b/flx/log.shared_verdict.txt` | The refusal of the functions once marked `extern "C"`. |
| `b/v3w/log.shared_verdict.txt`, `b/flw/log.shared_verdict.txt` | The verdict of the wrapper libraries, listing the proved C-ABI exports. |
| `b/old_v3/log.verdict4g.txt`, `b/old_fl/log.verdict4g.txt` | The authors' compiler under the 4 GiB cap (the O3 note). |
| `b/old_v1/log.semantics.txt` | The staged source of the first commit with the authors' compiler (syntax errors). |
| `MY_FILES.sha256` | SHA-256 of 21 working files, among them the wrapper libraries and the two executables built with the authors' compiler. |
| `tree.683171e.tsv`, `tree.c2q.tsv` | Git blob SHA and path of the fetched files. |

Build directories: `b/v3`, `b/fl` published sources with the build.py toolchain; `b/old_v3`, `b/old_fl`
the same sources with the authors' compiler (the executables whose digests equal the published ones);
`b/old_v1` the staged source; `b/v3x`, `b/flx` every `pub fn` marked `extern "C"`; `b/v3w`, `b/flw` the
wrapper libraries; `b/flc` the non-x86 AF variant and `b/flcw` the same as a wrapper library; `b/v3f`
the false witness.

No binary and no generated proof artifact is included. The oracle can be rebuilt from `oracle.c` on any
x86-64 Linux machine; its library leg needs the two wrapper libraries, which can only be built with a
Rattle toolchain and its checked logic closure.
