# Counts 13B cross-Continue repetition regression (evaluation only)

An isolated synthetic oracle for the 32K Rattle decoder's output, not a new
inference algorithm. It runs on standard Python without a model, a GPU, SG
connections, or private prompt history. The source is based on public 32K
commit `a4fb44c3c5a34eb60823ebf70a5438c4e5d09dd0`; no underlying decoder or
proof source is changed.

## Reproduce

```sh
python3 test_repeat_oracle.py
python3 test_repeat_oracle.py --json-fixtures > synthetic-cases.json
python3 repeat_oracle.py synthetic-cases.json
```

Seven independent unittest groups pass: 28 named synthetic cases (16 loop
positives, 12 no-loop controls), all 2,085 possible nonempty two-chunk splits
of one exact period-2 passage, and 150 seeded token cases with matching
two-cycle negatives. The matrix includes period 1, 2, and 3; near-overlap
cycles; a period-3 base containing two equal blocks; simulated 90-second
timeout and multiple Continue boundaries; literal repetitions, quotations
and recall; quote corruption/truncation; extra unlicensed repetition; and
unrelated paragraphs. A simulated boundary is not a live latency test.

## Feed candidate output

Use `evaluate(kind, chunks, protections, final=True)` from
`repeat_oracle.py`. The chunk list must contain only **new continuation
deltas for one answer in order**, never prompt/history snapshots or the
previous answer replayed beside its new bytes. Concatenate exactly; a split
can fall between words or in a paragraph delimiter. In paragraph mode,
blank-line boundaries identify blocks and the normalization uses Unicode
NFKC, casefolding and lexical tokens. In token mode, numeric model token IDs
are explicit unsigned 32-bit values; `-1` is a synthetic boundary marker
added by the test adapter, not a real tokenizer ID. Real token adapters need
to identify intended block boundaries and supply those markers.

The oracle operates on three completed consecutive block cycles with a
period of one, two or three. Exact normalized equality is a separate signal
from near overlap: length similarity and trigram-set Jaccard similarity
must both reach 80%. The minimum block length is 20 lexical or fixture
tokens. The emitted event contains the first qualifying block index,
exclusive end index, period, classification and the chunk on which the
evidence became complete. Use `final=False` while a turn is incomplete:
an unterminated last paragraph does not count yet. Use the final flag
when the answer is complete, even if its last paragraph lacks a trailing
delimiter. Offsets are zero based.

A trusted evaluation fixture may supply `protections`, a list of
`{"start": <zero-based block index>, "literal": [<blocks>]}` with the
**required literal reference output** for legitimate quotes, repeated
refrains, or recall. Matching literal text is compared exactly after
stripping only framing whitespace; token blocks compare integer by
integer. Only matching prescribed blocks are exempt, and loops entirely
inside exempt spans do not flag. Truncation or changes report preservation
mismatches, while an extra unlicensed repeat can still flag. Model output
cannot declare its own exemptions. This is an evaluation oracle, not a
production content filter.

## Scope and limitations

The input caps are 64 chunks, 262,144 characters, 192 blocks, 2,048
lexical/fixture tokens per block, and 32,768 tokens total. The CLI accepts
128 cases and 4 MiB of JSON. A limit breach is explicit, never silently
truncated. These are evaluation bounds, not claims about model capacity.
The lexical heuristic can miss paraphrases, periods above three,
noncontiguous repetition, or loops without usable paragraph boundaries.
It can flag legitimate repeated prose where the evaluator has not supplied
an intended literal reference; it does not establish model intent or
quality. Detection is retrospective and the chosen thresholds are not
validated on production data. It never changes text or stops inference.

The suite is intended to test Rattle decoder candidates independently.
It is Python fixture/heuristic evidence only: no additional Rattle theorem
was run, no new native decoder tested, no production inference or live
coverage measurement was performed, and no model-quality improvement is
claimed.
