# Direct-source C lifecycle verification

This is a Frama-C/WP partial-correctness proof harness for the production
child-process bridge. It reads ../../linux.c and extracts these unchanged
function bodies:

- child_reaping_policy
- child_pidfd_open
- rt_child_wait
- rt_child_stop
- rt_child_release

It inserts ACSL comments, checks that removing those comments recovers the
original bodies exactly, and records hashes. It does not maintain a handwritten
copy of their implementation.

Read [TRUSTED_CONTRACTS.md](TRUSTED_CONTRACTS.md) before interpreting a result.
The Linux/libc declarations and observation monitors in
[os_contracts.h](os_contracts.h) are an explicit assumed boundary.

## Verified replay

The completed source-linked replay discharged **184 of 184 positive obligations**
and rejected all **four semantic negative controls**. No positive goal remains
open. The run used Frama-C 25.0-beta (Manganese) and Z3 4.8.12, with checked WP
split, bit-range, bit-shift and explicit unfolding steps.

| Production function | Valid obligations |
|---|---:|
| child_reaping_policy | 13/13 |
| child_pidfd_open | 15/15 |
| rt_child_wait | 42/42 |
| rt_child_stop | 109/109 |
| rt_child_release | 5/5 |
| **Total** | **184/184** |

| Negative control | Target obligations left unproved |
|---|---:|
| Remove the close guard | 1 of 2 |
| Remove the failed-confirmation return | 1 of 2 |
| Remove the EINTR retry | 1 of 4 |
| Shift the exit-code encoding by one | 2 of 7 |

Negative-control results mean the verifier rejected the altered bodies; they
are not counterexample certificates. The positive replay checks every selected
obligation. Each negative control targets its designated semantic properties.

The production linux.c SHA-256 was:

    69a39446eda3df4e14fc53059b2001bb05588e173c7996dc43a1a0a4c2e4cd37

The receipt also records source/function/proof-file hashes, byte-identical
host wait-macro correspondence, six constant-expression checks, individual
proof reports and stable source/proof inputs at the end of the run.

This component covers the five listed functions. rt_child_spawn is covered
by separate verification work; this result alone is not a whole-bridge or
end-to-end executable claim.

## Run

Requirements: Python 3, GCC for the host ABI/header probe, Frama-C with WP, and
a configured Why3/Z3 prover. Run on the documented Linux x86-64/LP64 target.

    python3 -B verify.py --out /absolute/path/to/a/new/report-directory

For a toolchain supplied through an external wrapper:

    python3 -B verify.py \
      --out /absolute/path/to/a/new/report-directory \
      --frama-command '["python3","/absolute/path/to/frama-wrapper.py"]' \
      --prover tip,z3,z3-nobv

Pass a private Why3 configuration through WHY3CONFIG when needed. The runner
does not change HOME or modify a tool installation. Runtime locations belong
in command-line arguments or environment variables, not in these sources.
The output directory must not already exist; previous evidence is preserved.

The default source path is ../../linux.c relative to this directory. --source
allows another copy of the identical reviewed translation unit. Any source
change requires review of the source/model correspondence and an explicit
update to REVIEWED_SOURCE_SHA256 before it can be verified.

## Acceptance

Exit status zero means all of the following:

1. The complete source matched the reviewed translation-unit digest before
   extraction, and production-body correspondence passed.
2. The Linux ABI and header probe passed.
3. Every selected function generated obligations.
4. Every positive obligation was valid, including runtime-error and memory-model
   call-site checks.
5. Each negative-control mutation left the designated semantic property
   unproved.
6. The production source still matched the reviewed digest at the end of the run.

receipt.json states accepted explicitly. Read the generated source, host macro
manifest, WP JSON reports and logs alongside it. A compiler exit code alone is
not a proof verdict. Open, failed or timed-out goals cause exit status one.

The runner deliberately changes only generated copies for negative controls:
removing the close guard, removing the failed-confirmation return, removing
the EINTR retry, and shifting the exit-code encoding by one. Each negative
control checks its designated postconditions or confirmed-child loop invariant;
the positive run checks every obligation for all five functions. The production file is never edited. A negative control that leaves an
obligation unknown is recorded as rejected by the verifier; this is not a
counterexample certificate.

## Meaning

The retry loops have no finite unrolling bound. Their contracts establish
partial correctness if an operation returns, under the stated OS/libc
assumptions. This is not a termination proof, a kernel proof, a full
child-process-library proof, or an end-to-end Rattle executable verdict.
It is complementary to separate argument-construction and bounded control-flow
verification.

## Checked range proof steps

The two files in scripts/ contain only Wp.unfold tactic applications with
unfinished child lists. Each run starts a fresh WP session, checks those steps,
and runs Qed/SMT on the resulting obligations. No saved valid verdicts are
accepted in the seed scripts. The remaining bit bounds use checked WP split,
bitrange and bitshift strategies. These are proofs of the original macros,
not replacement macros or extra OS axioms.

Frama-C 25 selectors use a footprint that stops after at least 32 characters,
at a whole-token boundary. The exact selectors match the tool's serializer;
source changes still require a successful fresh proof run. The definitions
are ordinary ACSL predicates; their asserted range facts are separately
checked before they support later obligations.

## Source-admission regression tests

Run `python3 -B test_source_pin.py -v` from this directory. The tests reject
macro, include and signature changes, including changes outside the extracted
function bodies. The integration fixtures explicitly simulate prover responses
to test the runner's gates; they do not establish a C proof.
