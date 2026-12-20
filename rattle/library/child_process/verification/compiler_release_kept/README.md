# Earlier cache-release comparison

The [audited results](RESULTS.md) report a completed engineering experiment:
both rebuilt compilers passed the helper theorem/typing and seven semantic
negative controls. **Both full-core attempts stopped at the RSS limit inside
the native facade-call interval.** Neither completed the theorem or reached its
required typing step. The completion ranking is tied at 0/1 per arm; this is
not a percentage of compiler correctness.

Run [50587313067](https://github.com/Marxist-Leninist/rattle/actions/runs/50587313067)
used revision `556ddaa6ea59e5cfec13ffb0c8f6158183b707f2`. Its two source trees
have the same 38 markers. The candidate adds one `std::alloc::release_kept()`
call before `Project.send_ahead`; all proof mappings and limits remain the
same. Exact recipes, source manifests and reviews remain in that run revision.

The [durable ZIP](https://github.com/Marxist-Leninist/rattle/releases/download/verification-tools-20261220/Rattle-Compiler-Release-Kept-50587313067.zip)
is 155,092,625 bytes with SHA-256
`88d5e81c8536eb7c35efd38fa32d66850ffaa58f257801c5e1c491bc67c00751`.
It includes both exact compiler binaries, native image/generator, accepted
helper objects and raw evidence. The compact `records/` selection contains 168
text records plus `identity.json`; it intentionally omits four helper binary
proof objects retained in the ZIP. The original `curation.json` describes the
larger extraction, while `compact-selection.json` and `identity.json` describe
this published text selection. The original result report’s `analysis.json`,
`observations.json` and `curation.json` are preserved under `records/`.

The unchanged result auditor is preserved at `records/analyze.py`. Its original
workspace layout used relative input paths. `replay_audit.py` supplies explicit
input locations, verifies the pinned auditor source, and invokes that same
auditor with its existing checks. The three required recipe files are in
`recipe/`. Download both this comparison ZIP and the preceding
[phase ZIP](https://github.com/Marxist-Leninist/rattle/releases/download/verification-tools-20261220/Rattle-Compiler-Phase-Diagnostic-50584282704.zip),
which supplies the independently bound command templates and producer inputs.
From this directory, replay into a new JSON result file:

```sh
python3 -B replay_audit.py --recipe recipe \
  --producer Rattle-Compiler-Phase-Diagnostic-50584282704.zip \
  Rattle-Compiler-Release-Kept-50587313067.zip \
  --sha256 88d5e81c8536eb7c35efd38fa32d66850ffaa58f257801c5e1c491bc67c00751 \
  --bytes 155092625 --run 50587313067 \
  --commit 556ddaa6ea59e5cfec13ffb0c8f6158183b707f2 --output audited-result.json
```

This rechecks evidence identity, commands, controls and nonempty accepted
objects. It does not replay the proofs or establish a compiler theorem.
`records/terminal-run.json`, `artifact-metadata.json` and `identity.json` bind
the observed GitHub run and artifact to the selected records.

The [source retention audit](../compiler_retention/README.md) distinguishes
live frontend data from unused allocator caches. The unsuccessful candidate
has not been deployed as a demonstrated memory fix; `--unproved` remains.
