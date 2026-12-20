# Counting a selected range once

[Checked totals](counts.json) refer to the original monitor with SHA-256
`8c9105dd283c8dbe5e58f7ec78d5c9696b89cd08a24d06ada9e5333978f95131`.
The [bounded profile](../bounded/) has different executable bytes.
The [reviewed core patch](../core/gcd/) has its own dependency receipts.

## Counting rules

1. Identify the exact artifact, coordinate system, unit and claim. For an ELF
   file, use offsets derived from its loadable sections. Keep each property's
   label even when summarising the union of all selections.
2. Sort half-open intervals by start in each space. Add only the part beyond
   the previous greatest end and update that end. A nested or repeated range
   adds zero. File-relative line numbers are converted from inclusive one-based
   spans into zero-based half-open spans, grouped by path and content digest.
3. Compare separately built representations by common symbol and relative
   offset only after checking image, build ID, System.map and relocation.
   Count shared positions and matching byte values separately. Two matching
   individual bytes can belong to instructions with different meanings.
4. When interpreting results, retain the proof premise, scope and dependencies.
   A further theorem for a previously visited instruction can improve the
   guarantee while adding zero new positions.

[ledger.rt](src/ledger.rt) retains the five original total functions and now
contains the complete `union_ordered` consumer loop. The [new fold result](fold.summary.json)
proves its totality, accumulation bound and complete `Option` contract: valid
intervals in nondecreasing start order return the independent finite point-set
union cardinality; an invalid or descending interval returns `None`. Empty
input returns `Some(0)`. The loop calls the unchanged one-step `extend` function.
The [proof details and native tests](FOLD.md) distinguish this source theorem
from the separately built, unproved native CLI.

The original policies for shared/admitted samples, transient changes and
resource admission remain unchanged and are checked in the same full helper
crate. Five deliberate source mutations must fail: the three historical
controls plus losing the running accumulator and ignoring descending order.
Sorting, input provenance, command-line parsing and Python orchestration remain
trusted; the new Rattle loop checks the ordering condition instead of assuming
that the Python sort succeeded. Both theorem and typing checks still use core
contracts without establishing full core or general compiler correctness.
Historical [summary.json](summary.json), [counts.json](counts.json) and existing
native receipts retain their original source and binary bindings; they have
not been relabelled as checks of this new loop or ledger executable.

The [separate general interval proof](https://github.com/Marxist-Leninist/rattle/tree/82419885d32730949cac948907b744e05abeee6e/rattle/library/child_process/verification/interval_union)
has its own frozen examples. To check this new monitor inventory with the
other implementation, supply [monitor.manifest.json](monitor.manifest.json)
to that revision's `coverage_ledger/ledger.py`. Its SHA-256 is
`40ea3ab5e6188385b4b52297ce28b92177e077c569dc60c0725f3f1046059c65`.
The [result](monitor.crosscheck.json) independently counts 424 selected C
bytes and 1,223 selected executable bytes, with 18 duplicate bytes removed.
That arithmetic check does not extend the other revision's concrete theorems.

## Native checks

[compose.py](compose.py) checks the rejecting decoder of the four wrappers and
adapters, the return addresses of their unique CALLs, and the import veneers
and jump slots in this ELF. Each wrapper's final UD2 and all padding outside
the selected instructions are omitted. Conditional overflow branches have
untaken proofs under the checked stack assumptions. The symbolic model
assumes a valid writable caller stack with 1,024 bytes available below
entry RSP, compatible alignment and a separate errno cell. A caller frame
slot live across the C call must lie above its return word. The stack checks
establish the alignment, address range and errno separation required by the
existing 512-byte C model. The wait and release proofs also preserve an
arbitrary distinct suspended caller byte across returns and retry edges,
provided external callees respect that frame rule. Removing the rule,
corrupting a return PC, changing the PID or changing the return register
gives a solver counterexample. The adapter model still uses an ABI return
contract. This is modular validation with separate queries, without a
single instruction-fetch-to-return simulation in AnTT.

[stop.py](stop.py) matches fixed x86 block templates, reads branch displacements
and selected immediates, checks local helpers by entry and imported calls by
PLT relocation, and compares the resulting guards, fd effects, retry outcomes,
signal arguments and returns against a separate stop relation. It checks
arbitrary signed pid, descriptor and force words, a null pointer alternative,
a valid separate descriptor slot otherwise, policy and errno values through
4095 and open outcomes from -4095 through INT_MAX. Zero represents call
success. The two EINTR back edges re-establish their respective input state
for the next call. This is a conditional block model. It assumes normal
instruction execution, DF clear, valid private stack and TLS, a preserved
canary, SysV-compliant callees, stable handle ownership, the behavior of
the two local helper calls and syscall/libc contracts. It checks WNOWAIT,
P_PIDFD, signal choice, syscall number, errors and FD updates. Eight semantic
mutations produce SAT counterexamples. An unsupported encoding is rejected.
The 263 bytes have satisfiable block guards. The model omits the unreachable
canary failure call and padding. This result is less detailed about memory
than the [wait/release instruction model](../native_c/). There is no
general C compilation proof, spawn byte theorem or indefinite progress claim.

## Reproduce

From the library directory, use new output directories under an existing
private work directory. Set RATTLE and RATTLE_LIBRARY to the matching compiler
and standard library, and export Z3 with an absolute solver path.

```sh
v=verification
a="$v/accounting"
bash build.sh "$WORK/ledger" "$a/src/main.rt"
ledger="$WORK/ledger/app"
python3 -B "$a/measure.py" --ledger "$ledger" --elf "$ELF" --manifest-output "$WORK/manifest.json"
python3 -B "$v/native_c/check.py" "$ELF" --output "$WORK/c" --negative-controls --solver-timeout 400
python3 -B "$a/compose.py" --elf "$ELF" --ledger "$ledger" --c-receipt "$WORK/c/receipt.json" --out "$WORK/frames"
python3 -B "$a/stop.py" --elf "$ELF" --ledger "$ledger" --out "$WORK/stop"
```

The measurement command replays arithmetic on the frozen evidence. It does
not rerun the solver. Its reference of 306,369 bytes is the union of allocated
executable PROGBITS sections of this monitor. It excludes shared objects and
kernel code. The source denominator includes every pinned input file once,
including the three Ubuntu headers used only for context. The old four-file
total is taken from its pinned original receipt. Lines include blanks and
comments. Compiler and kernel semantic percentages stay unavailable.

For the Rattle theorem use the fresh preparation described in [core](../core/).
The same command with `retry/verify.py` and a different output checks the
bounded policy.

```sh
python3 -B "$a/verify.py" --compiler "$RATTLE" --source-root "$SOURCE" \
  --checked-logic "$LOGIC" --core-artifacts "$PREP/core" --preparation-receipt "$PREP/receipt.json" \
  --input-helper "$v/rattle_lifecycle/verify.py" --receipt-helper "$v/core/verify.py" \
  --work-dir "$WORK/ledger-proof"
```

## On-demand observations

On the reviewed host only, with the existing read permission, use the
[fixed capture](../kernel/native/capture.py) and the pinned solver.

```sh
python3 -B "$a/window.py" --ledger "$ledger" --image "$VMLINUX" --system-map "$MAP" \
  --z3 "$Z3" --output "$WORK/private-window"
```

The checker validates the disk version, takes a sample, validates that
captured code and resamples. It requires one build, one boot, two matching
sets of all 68 bytes and a window of at most 60 seconds measured with
CLOCK_BOOTTIME. The cap is a local freshness choice. Any failure invalidates
this run. Only the aggregate summary belongs in public evidence. Raw files
and logs must remain private. This procedure never writes kernel text or
changes live patch settings. It proves neither atomic capture nor continuous
stability and confers no validity on a later invocation.
