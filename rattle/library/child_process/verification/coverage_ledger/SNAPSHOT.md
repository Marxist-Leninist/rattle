# Frozen executable and kernel evidence snapshot

`snapshots/20261220/manifest.json` describes the exact monitor with SHA-256
`8c9105dd283c8dbe5e58f7ec78d5c9696b89cd08a24d06ada9e5333978f95131`
and the separately identified disk kernel, runtime capture and Linux source
inputs. It is a fixed historical snapshot; replacing an installed executable
does not update these results.

Run the public accounting without private evidence or additional packages:

```sh
python3 ledger.py snapshots/20261220/manifest.json
python3 -m unittest -v test_ledger
```

The [AnTT interval proof](../interval_union/README.md) binds this exact manifest
and checks six numerator and six denominator equalities. It establishes the
mathematical normalization algorithm. The production Python parser and sweep
remain separately tested implementations without a refinement theorem.

## Recomputed selection counts

| Selection | Raw length | Unique length | Named denominator |
| --- | ---: | ---: | ---: |
| C contracts | 186 bytes | 161 bytes | Four C export bodies, 1,076 bytes |
| AnTT instruction facts | 18 bytes | 18 bytes | Two wrapper/adapter envelopes, 177 bytes |
| Heterogeneous C and AnTT locations | 204 bytes | 179 bytes | Six symbol envelopes, 1,253 bytes |
| Disk kernel | 68 bytes | 68 bytes | Pinned `.text`, 23,068,672 bytes |
| Runtime capture | 44 bytes | 44 bytes | This capture bundle, 68 bytes |
| Linux source | 223 lines | 223 lines | Four pinned files, 11,084 lines |

The C entry and iteration selections contain 25 bytes of excess multiplicity.
The six AnTT instruction sites are in `.rattle.text`; the C export bodies are
in `.text`. Their selected locations are disjoint in this exact ELF. Symbol
names alone are insufficient because this ELF also contains import veneers
with the same names as C exports.

The 179-byte row is an explicitly heterogeneous location-selection union. The
C contracts and the AnTT instruction equations establish different properties.
This union does not upgrade either property, establish reachability of the AnTT
sites, or describe all executable code in the monitor.

The runtime-to-disk row in the JSON report is separately labelled
`reference_normalized`: 44 selected captured bytes divided by the distinct
disk image's 23,068,672-byte reference size. It is not a whole-running-kernel
coverage fraction. Neither the 68-byte capture nor its selection establishes
continuous runtime integrity. Disk and runtime numerators are never added.

## Reconstructing the pinned snapshot

The complete private inputs are needed to rerun identity checks and the 18
snapshot regression methods. They include the monitor, original checker
receipts and capture metadata. `snapshot.py` lists their exact digests and
rejects substitutions. The ELF reader in `../abi/image.py` is pinned before
its code is evaluated. No receipt paths, boot identifier or live kernel
addresses appear in the public output.

```sh
python3 snapshot.py --inputs /path/to/coverage-inputs --output /path/to/new-result
RATTLE_COVERAGE_INPUTS=/path/to/coverage-inputs python3 -m unittest -v test_ledger test_snapshot
```

The builder imports the previously accepted behavioral checks; it does not
rerun those original solvers. It verifies their frozen identities, their
recorded acceptance conditions and the coordinate conversions needed for
accounting. A hash identifies evidence; it does not authenticate its origin.

The source-line bundle is a canonical disjoint sum of four source-file line
spaces. Its identity is the digest of the public file/hash/count/offset
manifest in `provenance.json`. Disk offsets are relative to the hash-pinned
extracted `.text` section. Runtime offsets are relative to the concatenated
captured symbols described in that same provenance record.

## Open whole-system goals

The manifest explicitly requests diagnostics for `whole_native`,
`complete_adapter` and `continuous_runtime_stability`. All remain open.
Unproved core, effect-aware foreign linking, adapter control flow and stack
ownership, libc implementation, scheduler/concurrency/signals and source-to-
runtime refinement remain visible in the dependency graph. The graph is an
accounting aid, not a composition theorem. No compiler-wide or kernel-wide
semantic-correctness percentage is assigned.
