# Counts 19.5B: whole-dialogue order-only curriculum preparation

This is an isolated **dataset staging and matched-run audit harness**, not a trainer,
model release, or result from 400M retained entries. No real chat data, raw external
dataset rows, model checkpoint, or private infrastructure information is included.

## What is implemented

* Accept only complete alternating user/assistant dialogues, 10–40 messages
  (5–20 exchange pairs), bounded payload and content-token counts. Never cut a
  dialogue to meet a budget. These structural rules do not measure semantic coherence.
* Normalize NFC/whitespace for exact deduplication fingerprints; stable representative
  independent of input order. SQLite disk-backed staging; input lines bounded,
  32 MiB SQLite cache target and disk temp store. This is not a measured RAM ceiling.
* Union all exact normalized first prompts and source-namespaced supplied family
  IDs transitively before splitting whole components 80/10/10 by seeded hash.
  Cross-source exact duplicates are grouped via their identical opening. This is
  **not fuzzy/semantic deduplication**, nor proof that the base model hasn't seen
  the heldout data. Freeze the staged corpus before splitting: new lineage edges
  can change component IDs and split assignments; group proportions need not be exact.
* Select a fixed whole-dialogue subset from seeded hash order under a content-unit
  budget; export exactly this same membership in mixed hash order and long-first
  order. Both arms have equal assistant-content and total content exposure by
  construction. This compares order, not different training populations or an
  optimal long-context policy.
* Require actual trainer receipts with matching baseline, tokenizer/template,
  training membership and evaluation hashes, seed and training configuration,
  equal actual exposure/update budgets and equal distinct-new-surviving retained
  key cardinality **at least 400,000,000 per arm**, before treating a run as matched.
  The audit is not independently authenticated proof of those receipts; integrate
  real trainer counters and objectively verify the output checkpoint keys. A
  unit of standalone content-token length is not a retained entry, and candidate
  count updates can collide or be evicted. Do not use the staging counts as such.

## Source allowlist and scope

Metadata inspected 2026-12-24, not full downloads:
* [H4 UltraChat 200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k):
  MIT metadata, heavily filtered synthetic UltraChat, messages are role/content
  objects; viewer reports 2–14 messages. Only 10–14 can satisfy the default minimum.
* [Original THUNLP UltraChat](https://github.com/thunlp/UltraChat) and
  [MIT license](https://github.com/thunlp/UltraChat/blob/main/LICENSE):
  original dataset is generated dialogue; the project states MIT distribution.
  The loader accepts an explicit alternating `data` string list for this source.
* [AppliedLucent synthetic_conversations](https://huggingface.co/datasets/AppliedLucent/synthetic_conversations):
  Apache-2.0 card, approximately 16k synthetic conversations, 10–20 speaker-tagged
  turns. Its raw format is a transcript string; this harness deliberately does not
  heuristically parse that string. A separately tested adapter must convert its
  documented real speaker tags to complete role/content messages and preserve
  family lineage before admission.

Pin exact dataset revisions and retain license notices/attribution at actual use.
No real user chat allowed; source labels/manifest are operator attestations,
not automatic provenance guarantees. Regex rejects obvious emails, long numeric
sequences and controls but is **not a PII detector**; independently inspect
synthetic source provenance, screen for PII and low-quality/unsafe material, and
add similarity clustering and heldout contamination checks before scale. Review
actual dataset distribution rights and any derived text, not just metadata labels.
No original dataset data has been redistributed here.

## Run

Python 3.12 and tiktoken with existing o200k_base for actual tokenizer smoke.
`python3 test_curriculum.py` creates local synthetic fixtures and temporary outputs.
Use `--fixture` explicitly for synthetic test data: no mixture with real supply.
For a reviewed, pinned public synthetic corpus, prepare JSONL records with
`source`, `messages` (alternating role/content), optional source-local `family_id`.
Pass `--sources reviewed_sources.json`, a source-keyed map of objects with
`license`, immutable 40-hex `revision` and `synthetic_reviewed: true` fields.
The loader does not fetch data. Run on a suitable existing scratch host, not
a full disk or a fragile home device.

```
python3 curriculum.py --input dialogues.jsonl --out isolated-new-dir --seed counts19.5b-v1 --budget 10000000 --tokenizer o200k_base --sources reviewed_sources.json
python3 audit_training_receipts.py mixed-receipt.json long-first-receipt.json
```

Fresh output dir required. Output contains staging SQLite, train arms,
validation/test JSONL and manifest. Keep staging and actual data private and
subject to dataset terms. Freeze all artifacts, hash the actual trainer input
serialization, use existing model's exact tokenizer/template/EOS boundaries,
same per-arm update counting and checkpoint retention policy; no template token
count or training integration is proved by this preparatory script. Stop if
validation or test is empty or insufficiently diverse; do not choose hyperparameters
on test. Retain same train membership and data seed for comparisons; log held-out
assistant-target NLL/perplexity, multi-turn consistency, repetition, coverage,
latency, and bootstrap by dialogue-group, with prespecified metrics and seeds.

## Rattle proof

`ffi_core.rt` and `ffi_core.antt` are a small arithmetic theorem under explicit
preconditions: admitted exchange-pair count 5..20, content units 1..65536,
units not exceeding remaining budget. The returned budget is exactly
remaining minus units and bounded by remaining. Both theorem and typing passed
using a pinned existing Rattle compiler/checked core. The Python admission gate
has boundary tests, **not a formal verification link** to the Rattle function.
No proof of Unicode, privacy, dedup, role parsing, tokenization, SQLite, trainer,
ABI, or quality. To reproduce the Rattle proof, use a compiler with matching
core interface/codegen-interface/contracts and checked logic artifacts (see
proof digest receipt); invoke `theorem --crate-name ffi_core --library-crates core
--threads 1 --checked-logic CHECKED_LOGIC --interface CORE_RTI
--codegen-interface CORE_RTC --contracts CORE_CONTRACTS --logic-hashes HASHES
[--logic MODULE=PATH ...] --output ffi_core.theorem --antt Lib.antt=ffi_core.antt
ffi_core.rt`, then `typing` with the same common options, theorem as input and
`--output ffi_core.typing`. Use matching complete logic inputs; no unproved
compiler build is claimed verified.

## Resource qualification before actual 400M comparison

Measure the actual candidate-update generation rate, distinct new retained
fraction r, and candidate updates per serialized token u on a bounded
representative existing CPU scratch run, with merge and dedup policy identical to
the release. Each arm needs at least 400M/r candidate updates and
400M/(r*u) serialized tokens at measured rates; compute time depends on measured
lookup/sort/merge throughput, not input bytes alone. These are planning formulas
not benchmark observations. From a 78.33 GB compressed 13B-entry reference,
linear same-representation estimates are 2.41 GB for 400M entries and 117.5 GB
for 19.5B entries. Actual sizes vary with compression and distribution, and
temporary raw blocks, sort/merge runs, old/new checkpoints, both arms and rollback
copies can substantially exceed final compressed size. Measure peak scratch,
free disk and memory, throughput and integrity before committing capacity.
No new spend, no large downloads, no live deployment or trainer changes.
