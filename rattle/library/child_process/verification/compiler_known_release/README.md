# Known-contract release: complete core remains unproved

The new compiler built successfully and passed fresh preparation, helper theorem
and typing, and all seven semantic negative controls. The complete-core theorem
still stopped at the sampled RSS limit; required full-core typing was not reached.
The [audited result](RESULTS.md) records **0/1 complete theorem-plus-typing
acceptance**, tied with its historical failed reference. No cross-run speed or
completed peak-memory improvement is established, and this compiler was not
promoted as a production memory fix.

The candidate drops the decoded `known` contracts after their last layer-building
use and removes that owner from a later forget tuple. It preserves all 38 phase
markers, the pre-transfer cache release, diagnostic context, Claims, assembly and
checked-interface gates. The [owner trace](reviews/known-owner-review.md) shows
one decoded core Contracts value on this invocation; that object count does not
measure reclaimed heap bytes. The recorded stop marker is immediately before
the native facade call, and does not locate the internal allocation responsible.

Run [50590383627](https://github.com/Marxist-Leninist/rattle/actions/runs/50590383627)
used recipe revision `4a5ad1b24c396269f7bb9c1fced825d55aaa3be2`, with compiler
source parent `4dc633f9d4988f1ef8232f0f9603259134395325`. All 641 proof mappings,
one proof thread, required typing and resource limits remained in force.

## Preserved evidence

- [Exact candidate ZIP](https://github.com/Marxist-Leninist/rattle/releases/download/verification-tools-20261220/Rattle-Compiler-Known-Release-50590383627.zip):
  105,050,199 bytes, SHA-256
  `2f76a328847673a41fa1f14e8c9ec18370b7ada6cf7441e197b7bf961bb69455`.
- [Historical producer ZIP](https://github.com/Marxist-Leninist/rattle/releases/download/verification-tools-20261220/Rattle-Compiler-Release-Kept-50587313067.zip):
  155,092,625 bytes, SHA-256
  `88d5e81c8536eb7c35efd38fa32d66850ffaa58f257801c5e1c491bc67c00751`.

`records/` contains 88 unchanged text records selected from the candidate ZIP,
plus its analysis, auditor, admission controls, independent review, raw GitHub
metadata and preservation receipt. `records/identity.json` binds this complete
102-record text selection to the exact terminal run and artifact. Both accepted
binary helper objects and individual compiler-build records remain in the ZIP.
No accepted complete-core theorem or typing object exists in this result.

`recipe/` contains every file in the reviewed freeze, four prepared source
snapshots and the prelaunch reviews. These are distinct from proof acceptance.
`EVIDENCE-INDEX.json` inventories this published directory. The original result
report is preserved in `records/RESULTS.md`; the top-level report changes only
relative evidence references to match this directory layout.

## Replay the evidence audit

Download both exact ZIPs into this directory, then use a new JSON output file:

```sh
python3 -B records/analyze.py Rattle-Compiler-Known-Release-50590383627.zip \
  --recipe recipe --producer Rattle-Compiler-Release-Kept-50587313067.zip \
  --run-record records/terminal-run.json --artifact-record records/artifact-metadata.json \
  --run 50590383627 --commit 4a5ad1b24c396269f7bb9c1fced825d55aaa3be2 \
  --sha256 2f76a328847673a41fa1f14e8c9ec18370b7ada6cf7441e197b7bf961bb69455 \
  --bytes 105050199 --output audited-known-result.json
```

This validates archived records and identities; it does not execute a compiler
or replay a proof. [Auditor documentation](records/AUDITOR.md) gives its exact
acceptance rules and limits. Recorded hashes prevent inconsistent attribution
under the stated execution assumptions; they do not authenticate CI execution
or establish a compiler, checker, foreign-interface or Linux theorem.

The whole native executable retains `--unproved`. The newer canonical core
candidate containing the separately accepted selected proofs has not received
a complete-core replay from this experiment.
