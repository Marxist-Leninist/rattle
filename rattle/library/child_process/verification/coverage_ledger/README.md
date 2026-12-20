# Representation-scoped evidence ledger

`ledger.py` validates a bounded JSON manifest and measures the union of selected
ranges. It is an accounting tool, not a theorem checker. A declared accepted
theorem and its evidence digest do not authenticate the evidence, re-run the
checker, or demonstrate that the evidence actually says what the manifest says.
Receipt validation and binding to real artifacts must happen independently.

The report always includes `whole_native_proved: false` and
`semantic_correctness_percent: null`. Even a closed declared theorem graph does
not change those fields. Byte or line selection is never interpreted as a
percentage of semantic correctness.

## Run

```sh
python3 ledger.py example.manifest.json
python3 ledger.py actual.manifest.json --output new-report.json
python3 -m unittest -v test_ledger.py
```

The example is synthetic; its all-zero and all-one digests identify no real
artifact or accepted theorem. Its intervals `[2,5)` and `[4,9)` select seven
distinct bytes, giving the fraction `7/20`. Its memory assumption keeps its
dependency graph open.

The CLI reads only the manifest path given explicitly by the caller. Manifests
cannot direct file access or shell commands. `--output` creates a new file and
refuses to overwrite an existing file. Validation errors return exit code 2.
JSON output is sorted and contains no timestamps, so identical input produces
identical output.

## Public Python API

- `load_manifest(text)` parses strict JSON and validates it; the result is a
  manifest dictionary. Duplicate object keys and nonfinite numeric constants are
  rejected.
- `validate_manifest(dictionary)` validates a manifest and returns it unchanged.
- `build_report(dictionary)` validates again and returns the report dictionary.
- `union_intervals(intervals)` returns the sorted union as disjoint half-open
  intervals. Adjacent ranges coalesce. It performs no allocation per byte.
- `LedgerError`, a subclass of `ValueError`, represents malformed input and
  invalid measurement requests.

## Schema version 1

The top-level object requires `schema_version`, `artifacts`, `nodes`,
`claims`, and `measurements`, and accepts optional `goals`. The version must be
the integer `1`. All listed
object fields below are required except where explicitly marked optional.
Unknown fields are rejected rather than silently ignored.

### Artifacts

Each artifact has:

| Field | Meaning |
| --- | --- |
| `id` | Unique ASCII identifier |
| `sha256` | Declared lowercase, 64-character content digest |
| `representation` | `source_text`, `linked_elf`, `disk_kernel`, or `runtime_capture` |
| `object_instance` | Canonical name of this particular source or executable object instance |
| `coordinate_space` | `artifact_byte_offset`, `elf_virtual_address`, `line_index`, or `capture_byte_offset` |
| `unit` | `byte` or `line` |
| `extent` | Nonempty list of half-open intervals forming the artifact's declared coordinate extent |

Identity is the tuple of digest, representation, object instance, coordinate
space and unit. Two IDs claiming the same identity are rejected, even if their
declared extents differ. A measurement accepts claims on exactly its artifact
ID; IDs are never treated as an invitation to merge separately declared
artifacts. Identical source text in distinct module instances can be represented
separately, but the ledger will not combine their measurements.

All intervals use artifact-global coordinates. Symbol names are not separate
coordinate spaces. Aliased symbols and overlapping functions must share the
same global offsets so that union removes their overlap. Function-relative
coordinates must be translated by an independently validated mapping before
they enter this schema. That mapping is part of the producer's evidence, not a
fact established by this ledger.

Line units and `line_index` coordinates require each other and a `source_text`
representation. `capture_byte_offset` requires `runtime_capture`. Source-line
indices are zero-based; a published inclusive source range at lines 10 through
12 becomes `[9,12)`. The producer is responsible for using the actual bound
source artifact and an appropriate denominator. A derived bundle may define its
own canonical global line coordinates, but its bundle digest and coordinate
mapping must be recorded and checked independently.

### Nodes

Each node has `id`, `kind`, `status`, `dependencies` and `evidence_sha256`.
Node kinds are `theorem`, `assumption`, `test`, `identity`, and `unresolved`.
Statuses are `accepted`, `assumed`, `open`, and `rejected`. An `accepted` node
requires a valid evidence digest; other statuses may set the digest to `null`.

Dependencies are unique node identifiers. A missing dependency is allowed in a
manifest so that an incomplete proof graph can be represented, but it blocks
closure. All reachable nodes must be declared accepted theorems for
`dependencies_closed` to become true. Accepted tests, identity observations and
assumptions cannot discharge a theorem dependency. Directed cycles also block
closure. Traversal is iterative and does not assume acyclicity.

This closure test is about manifest declarations only. It does not establish
that a theorem's formal statement entails another theorem's required premise,
or that its list of dependencies is complete. Those are further obligations.

The optional top-level `goals` array names unique node identifiers to analyze
even when no selected-byte claim refers to them. It defaults to an empty array.
Missing goal nodes remain explicit blockers. Results appear in
`requested_goal_analysis` and share the same traversal and reporting budgets
as claim dependencies. This can expose goals such as complete adapter execution,
whole-native execution and continuous runtime stability without inventing byte
coverage for them. An accepted declared goal does not alter the report's
`whole_native_proved: false` field.

### Claims

Each claim has `id`, `artifact_id`, `node_id`, `property`, `mode`, and `ranges`.
`property` is an ASCII identifier for the claimed property. Modes are
`conditional_contract`, `instruction_semantics`, `source_contract`, and
`selection`. `ranges` must be nonempty and within the artifact's extent.
The first three modes require a `theorem` root node when the node is present.
An accepted test or identity observation may contribute only a `selection`
claim; it cannot masquerade as an accepted semantic theorem. A missing root is
retained as excluded evidence with an explicit dependency blocker.

A claim is counted only when its root node is declared `accepted`. Claims with
missing, open, assumed or rejected root nodes remain explicit excluded claims.
An accepted conditional result can therefore contribute to a selection count
while its unresolved assumptions continue to block dependency closure.
Different properties or claim modes may be unioned for an explicitly
heterogeneous selection, which is labelled as such in the report. That union
does not make the different semantic conclusions interchangeable.

### Measurements

Each measurement has `id`, `label`, `kind`, `artifact_id`, `denominator`, and
`claim_ids`. The sole optional field is `reference_artifact_id`, required only
for a `reference_normalized` measurement.

For `kind: "selection_ratio"`, the denominator uses the same artifact identity
and coordinates as every selected claim. All selected ranges must be contained
in it. The denominator itself must be inside that artifact's extent and have
positive size. This restriction applies even to currently excluded claims, so
later acceptance cannot silently change the meaning of the measurement.

For `kind: "reference_normalized"`, the denominator belongs to the distinct
artifact named by `reference_artifact_id`. Both artifacts must use the same
unit. This produces a clearly labelled ratio against a reference, not coverage
within the selected artifact. For example, captured runtime bytes divided by
an on-disk `.text` size belongs in this category. It cannot establish that the
whole running kernel has been observed, and may exceed 100 percent.

## Outputs and limits

Each measurement includes its canonical numerator and denominator intervals,
their raw counts, the reduced `exact_fraction`, and a decimal percentage string
rounded to twelve places. Fractions remain authoritative. Accepted and excluded
claim IDs, property/mode/kind categories, graph blockers and artifact identity
references remain visible. There is no total across measurements: their
representations, semantic claims and denominators need not be comparable.

`selected_raw_length` sums all admitted input range lengths before union.
`duplicate_selected_length` is that raw total minus the distinct numerator.
This is multiplicity excess, not the number of distinct coordinates covered
twice: a coordinate appearing in three admitted ranges contributes two excess
units. Excluded claims contribute neither raw nor distinct length.

JSON input is capped at 8 MiB. Each top-level record list is capped at 4,096
entries, the entire manifest at 50,000 input intervals, and the dependency graph
at 32,768 edges. Measurements may contain at most 32,768 claim references in
total. A single report permits 262,144 cumulative dependency-traversal steps and
262,144 emitted range/dependency/claim items; requests that exceed those budgets
are rejected. These bounds prevent a small manifest with many shared graphs
from creating arbitrarily repeated dependency lists. Interval endpoints must be
integers in `0..2^64-1` with
`start < end`; booleans and zero-width intervals are rejected. Names have bounded
lengths. IDs use ASCII letters, digits and `_.:-`; descriptive text uses NFC
Unicode without control, surrogate, private-use or unassigned characters.

These limits bound input size; they are not a formal proof of the Python
implementation's time or memory usage. The implementation's interval arithmetic
is separate from any Rattle arithmetic theorem unless an independently checked
translation and execution binding is supplied.
