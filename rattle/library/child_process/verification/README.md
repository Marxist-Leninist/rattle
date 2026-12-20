# Verification of the Linux child process bridge

The [checked build](../build_checked.sh) validates the exact linked monitor
before making it available. The other proofs below can be reproduced
independently. Run commands from the child process library.

| Layer | Recorded result | How to reproduce |
| --- | --- | --- |
| [Rattle helpers](rattle_lifecycle/) | Six total helper contracts, theorem and typing accepted, seven incorrect versions rejected | Follow the source and dependency instructions in that directory |
| [Complete core](core/) | Fresh interface/contracts accepted; complete theorem attempts stopped on resources, no theorem/typing verdict | Follow core's strict runner and attempt ledger |
| [AnTT native instructions](native_antt/) | Twelve propositions in upstream X86 logic; exact decoding/body facts bound to six MOVSXD sites / 18 bytes | Follow the model, lemma and ELF-binding commands in that directory |
| [Compiled code](abi/) | Four adapters and six helpers, 18 helper return paths, 13 negative controls | `bash build_checked.sh "$out/release"` with a fresh output path |
| [C machine code](native_c/) | Universal wait/release contracts with an inductive retry cutpoint and explicit libc assumptions | Included in the checked build; see the directory for individual commands |
| [Linux protocol](kernel/) | 40 reachable states, 124 transitions, five incorrect variants detected | `python3 verification/kernel/check.py` |
| [Linux v6.8 source](kernel/source/) | Ten extracted functions; `main` 159/159 properties and 10/10 outcome witnesses; `wait_contract` 129/129 and 12/12; eight deliberate faults rejected | `python3 verification/kernel/source/check.py --fetch` or pass a local source tree |
| [Kernel machine code](kernel/native/) | Conditional `pidfd_pid` contract for 68 on-disk instruction bytes and 44 captured runtime bytes; separate universal and fault-control checks | Follow the pinned-image and capture instructions in that directory |
| [Live kernel](kernel/probe.py) | Child handles opened before and after exit | `python3 verification/kernel/probe.py` |

The checked build validates the lifecycle receipt and matches its compiler, helper,
proof rules and complete core source/specification/proof fingerprints. It records
all seven compiled library source trees and repeats these observations before
publishing the final monitor. The final C-byte proof is part of this build.
It does not rerun Rattle theorem generation, the Frama-C proofs or the Linux
source check. The Linux source query counts overlap; they are not summed into a
unique obligation count. The scripts use no new Rattle foreign-contract axioms.

[Coverage and exact denominators](COVERAGE.md) record source ranges and unique
instruction-byte intervals. These selection ratios do not measure the percentage
of the compiler or whole kernel whose complete semantics have been proved.
[The composition ledger](COMPOSITION.md) identifies the specific missing proof
interfaces for a whole-native result.

## C bridge

The C proof target is [linux.c](../linux.c) on Linux x86-64 with SHA-256
`69a39446eda3df4e14fc53059b2001bb05588e173c7996dc43a1a0a4c2e4cd37`.
The scripts extract the function bodies from that file. A source change
requires reviewing the annotations and the pinned digest.

## Reproduce

Use Frama-C 25.0-beta (Manganese) with WP, Why3 1.5.1, CVC4 1.8,
Z3 4.8.12, CBMC 6.11.0, GCC, glibc headers, Python 3.12 and Bash.
The first two commands check solver discovery.

```sh
why3 config detect
frama-c -wp-detect
bash verification/check.sh
```

Run the last command from the child process library. Each Frama-C script
accepts `--emit-only` for inspection. Failed or unknown goals fail the run.
The bounded safety passes use unwinding assertions. For actual process
launches and the Rattle wrapper, also run the library's native tests.

## Verification results

| Check | Passed | Scope |
| --- | ---: | --- |
| [WP argument construction](argv/) | 155/155 | Two inductive scans, allocation size, argument pointers and null sentinel |
| [WP initialization](argv/) | 183/183 | Initialized reads with explicit external results |
| [WP integrated spawn](spawn/) | 1,016/1,016 | Validation through launch, error paths, resource order and release |
| [WP control](control/) | 1,172/1,172 | Reaping policy, pidfd acquisition, wait, stop, release and retry safety |
| [CBMC safety](process/) | 509/509 | A second model using the Linux headers and glibc wait macros |
| [CBMC reachability](process/) | 44/44 | Selected branches have witnesses |
| [CBMC negative controls](process/) | 4/4 | Deliberate faults detected in temporary source copies |

These counts overlap. They describe obligations under specific contracts.
The WP scans have no unrolling limit. They handle valid slices up to
PTRDIFF_MAX, with at most 4,096 accepted strings. The retry proofs cover
arbitrary finite histories. The separate CBMC runs bound each loop to two
retries, check full spawn on 0 to 8 bytes and check the suffix for argument
counts 1 to 4,096.

## What remains trusted

The proof assumes valid, separate C storage and an exclusive child owner
with a stable SIGCHLD policy. System-call and allocator contracts abstract
Linux and glibc. They include the rule that a supplied pidfd refers to the
intended child. The checks do not establish these facts for an arbitrary
caller. They do not prove termination during permanent interruption, actual
signal delivery, kernel behaviour, compiler correctness, the Rattle wrapper
or the complete foreign interface. The checks of selected compiled functions
are specific to their emitted code and entry assumptions. The native build still uses
`--unproved`. External C proofs cannot grant a Rattle proof verdict.

## Additional verification targets

Start with a fresh work directory on x86-64 Linux and a compatible Rattle
compiler. From this directory set REPO to the absolute repository root,
RATTLE to the compiler and OUT to a new writable directory.

```sh
ulimit -s 65536
mkdir -p "$OUT"
python3 -B rattle_lifecycle/verify.py --compiler "$RATTLE" --source-root "$REPO" --core-proof upstream --work-dir "$OUT/core"
for case in hosted kernel/signal_model kernel/signal_model/barriers cleanup_claim checked_cast; do
  script=check.py
  if test "$case" = hosted; then script=build.py; fi
  python3 -B "$case/$script" --compiler "$RATTLE" --source-root "$REPO" --core-run "$OUT/core" --work-dir "$OUT/$case"
done
python3 -B kernel/signal_model/live/check.py kernel/signal_model/main.rt
python3 -B kernel/signal_model/lkmm/check.py "$LINUX68" --barrier-receipt "$OUT/kernel/signal_model/barriers/receipt.json"
python3 -B hosted/tests/integration.py "$OUT/hosted/monitor" --library "$REPO/rattle/library/child_process" --ubsan
python3 -B hosted/tests/linked.py "$OUT/hosted/monitor" --library "$REPO/rattle/library/child_process" --emit "$OUT/queries"
(cd cleanup_claim && python3 -B crosscheck.py && python3 -B -m unittest test_track && python3 -B race.py)
```

The default upstream profile excludes the two plain slice casts. Use
`--core-proof full` with a different work directory to examine the
unexcluded obligations. A failed theorem never counts as a verdict.

* [Hosted monitor](hosted/README.md) checks an alternative controller with nine explicit foreign contracts. The original native path is unchanged.
* [Barrier proof](kernel/signal_model/barriers/README.md), [Linux memory model](kernel/signal_model/lkmm/README.md) and [live tests](kernel/signal_model/live/README.md) have different assumptions. The Linux check needs herd7 and LINUX68 pointing to Linux v6.8 source.
* [Checked byte copy](checked_cast/README.md) proves that invalid bytes leave a Boolean unchanged. The independent [byte-view model](checked_cast/byte_view/README.md) checks representation and write-back for one concrete type pair.
* [Cleanup policy](cleanup_claim/README.md) checks the pure state transitions. Database transactions and evidence verification are separate. The CLI changes coordination records only.

No per-machine receipts are shipped for these additions. Generate the receipts with the commands above.
