# SG cleanup claim decisions

This package decides whether a proposed state transition may commit for one
cleanup target. A successful result is the next phase number. **255 rejects
the request. Zero is a successful completion or release.** The model performs
no storage or network operations.

## Adapter contract

Use `policy.decide` with the following positional argument groups in order.

| Fields | Representation |
| --- | --- |
| `target, requested_target, owner, actor` | Unsigned 64-bit non-recycled IDs. Target and requesting actor must be positive. Owner zero denotes an unowned row. |
| `generation, expected_generation` | Unsigned 64-bit revision of the target row and the revision observed by the caller. |
| `phase, expected_phase, action` | Unsigned 8-bit codes. Undefined codes reject. |
| `now, expires, new_expires` | Unsigned 64-bit timestamps from one authoritative clock, in the same units. Equality with expiry means expired. |
| `digest, restored_digest` | SHA-256 strings, exactly 64 lowercase hexadecimal characters each. An empty string denotes absence. |
| `size, restored_size` | Unsigned 64-bit byte counts. Both must be equal and positive for verification, planning and application. |

The Python adapter rejects booleans masquerading as integers and malformed
fields. Each digest maps to a presence bit and four big-endian 64-bit words
in Rattle. This comparison checks equality alone. The adapter must authenticate
actors, canonicalize targets, protect aliases, and obtain evidence from a real
backup and independent readback. Serialize transitions per target. Resolve
the stored phase, owner, expiry, evidence and generation inside the same
transaction as the comparison and update. Preserve the generation when
clearing a row. Increment it exactly once on every accepted action, even a
renewal. A row at the maximum revision rejects further commits and needs
administrative recovery. Reserve enough revisions for closing work before
starting any operation near the limit.

| Code | Action | Source and condition | Destination |
| ---: | --- | --- | --- |
| 1 | Claim | Free with no owner, or expired phase 1–4 with an owner. New expiry is in the future. | 1 claimed |
| 2 | Record backup | 1, with digest and positive size | 2 backed up |
| 3 | Verify restore | 2, with matching independent evidence | 3 restored |
| 4 | Plan | 3, evidence still matches | 4 planned |
| 5 | Start application | 4, evidence still matches | 5 applying |
| 6 | Complete | 5, even after expiry | 0 free |
| 7 | Report failure | 5, even after expiry | 6 needs repair |
| 8 | Repair | 6 with a new future expiry | 1 claimed |
| 9 | Release | 1–4 | 0 free |
| 10 | Renew | 1–4, new expiry later than the current one | Same phase |

All actions compare the nonzero target, expected phase and expected generation.
All except claim require the current owner. Actions 2–5, 9 and 10 also require
a live lease. Phases 5 and 6 cannot be claimed by another actor. Claim and
repair must clear old evidence. Use the proposed backup on action 2, the
stored backup and proposed restore on 3, and stored evidence on 4 and 5.
Keep the exact target, immutable receipt, manifest, plan and revision tied
together. A cleanup worker must check that the live object still matches the
plan and obtain separate authority to change it. The predicate alone does
not grant permission to delete anything.

## What was checked

The total Rattle functions cover the typed input domains, including the full
256-bit digest comparison. The `decide` postcondition states the decision
table, required generation and target checks, evidence required for phase 5,
owner exclusion and completion restrictions. `advance` proves a successful
successor does not wrap, while `stale_after_commit` proves the same snapshot
cannot satisfy a later comparison. This is conditional on the adapter
actually committing the successor with an atomic compare-and-swap.

The linked self-test executed 114 decision probes and five generation probes
and returned zero. Eight deliberate implementation changes failed the intended
theorem goals. The proof uses the recorded upstream sliced core profile.
The Python cross-check exercised the same 114 decision probes, every 8-bit
phase/action pair, every 8-bit phase/expected pair, a finite product of
boundary conditions, all 256 individual digest bit changes, malformed inputs
and two competing-claim traces. Its 272,748 checks are enumerated in
`crosscheck.json`. Counts can overlap. The Python binding, database atomicity,
backup authenticity, physical deletion and external effects are outside the
closed Rattle verdict.

## Replay

Use the compiler and source checkout that produced a successful, fresh
upstream core run via the child process library's Rattle lifecycle runner.
The verifier requires a new output directory.

```sh
ulimit -s 65536
python3 -B check.py --compiler /path/to/compiler \
  --source-root /path/to/repository --core-run /path/to/upstream-run \
  --work-dir /path/to/new-check
python3 -B crosscheck.py
```

The receipt retains file hashes and substitutes portable names for local
paths. The executable is a closed self-test for the decision policy.

## SQLite coordinator

Install `track.py`, `policy.py` and `guard_status.py` side by side under
`/opt/rattle-reclaim/bin/`. Expose the executable `track.py` with
a symlink at `/usr/local/bin/sg-reclaim`. Keep the installation and
`/var/lib/sg-rattle-reclaim/` private to trusted operators. It requires
Linux, Python 3.10+ and the standard library. The database defaults to
`/var/lib/sg-rattle-reclaim/tracker.db`. The global `--db /absolute/path`
option selects a separate ledger for testing. Every agent coordinating real
work must use the same ledger and a stable, distinct agent name.

```sh
sg-reclaim status
sg-reclaim status /absolute/path/to/target
sg-reclaim guard-status
```

The first command reports up to 100 occupied rows and the 20 most recent
transitions. The second shows the exact generation, phase, file identity and
first conflicting reservation. The third examines up to eight recent cleanup
guard receipts, skipping entries larger than 128 KiB and never returning
private target paths from those receipts.

A change has the syntax
`sg-reclaim VERB PATH --agent NAME --generation N --phase CODE [options]`.
Take both expected numbers from the last observed row. Never refresh them
automatically after a refusal. Check why ownership changed first.

| Verb | Additional inputs |
| --- | --- |
| `claim`, `renew`, `repair` | Optional `--ttl SECONDS` between 1 and 86400, default 900 |
| `backup` | `--digest HEX --bytes N --receipt LABEL` |
| `verify` | Same fields from the independent restore with a distinct receipt |
| `plan` | `--digest HEX --bytes N --plan HEX --receipt LABEL` |
| `apply` | `--digest HEX --bytes N --plan HEX` matching the stored plan and restore |
| `complete`, `fail`, `release` | No additional fields required |

All mutations accept an optional receipt label where one is not required.
Use a compact, nonsecret evidence identifier of at most 192 ASCII characters.
Successful commands emit JSON with `ok` true. Changes include the resulting
`row`. Policy and storage refusals exit 1 with an error message. Malformed
CLI syntax exits 2. The tracker never reads target contents, verifies a remote
archive, or removes a target. Recording an attestation does not authenticate
it. Labels identify participating workers by convention, so the process
boundary must restrict access to trusted operators.

SQLite serializes writes with `BEGIN IMMEDIATE`, full synchronous commits
and a conditional update on the path, target ID, generation and phase.
Path discovery walks components without following symlinks. Noncanonical
paths are refused. Active overlapping directories, hard links and detected
ancestor aliases block acquisition. Device and inode checks detect many
substitutions. They cannot detect arbitrary in-place content changes, inode
reuse or changes after inspection. The worker and independent cleanup guard
still need to recheck live identities and hashes. Targets in phases 5 and 6
remain occupied after expiry. A failed operation on a missing or replaced
target can require operator reconciliation before repair.

The event log retains at most 256 metadata records. Target rows retain the
latest generation even after release to prevent stale lease reuse. The set of
unique targets and agent names can grow. No complete receipt payload goes into
this database. To replay the integration tests, run
`python3 -B -m unittest -v test_track.py` from this directory.

The separate `python3 -B race.py` test starts 32 competing claim processes
in eight slots against a temporary database and one free target snapshot.
It checks one commit, 31 stale refusals, generation 1, one event and unchanged
fixture contents. `race.json` records the local run and code hashes.

## Bounded status reads

For a known guard receipt, use `sg-reclaim guard-status --receipt ID`.
An ID must contain exactly 32 lowercase hexadecimal digits. The reader
checks a single regular file relative to the guard directory without
following a link. The response gives metadata only. An oversized or
changed file has no usable status. Without an ID the command enumerates
the directory to select the eight most recently modified records.

The optional compact status projection reads up to 24 active rows and
12 events in one SQLite read transaction. It uses one ordered index
range per active phase. An exact active count still requires a count
over the occupied index. The ordinary CLI retains its previous limits.
