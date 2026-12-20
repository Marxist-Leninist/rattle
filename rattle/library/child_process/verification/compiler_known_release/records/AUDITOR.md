# Independent auditor for the known-owner release candidate

`analyze.py` audits the recorded result of **one fresh compiler candidate**.
It never launches a compiler, proof checker, native image, generator or CI
job. Its only output is a new analysis JSON file; it refuses to replace
an existing one.

The reviewed recipe freeze is
`4c5f6dcee358a0324c33ec0880789654b81471b7b0c7b9a6e306ffa4d0188a93`.
Its historical producer is the 155,092,625-byte
`Rattle-Compiler-Release-Kept-50587313067.zip`, SHA-256
`88d5e81c8536eb7c35efd38fa32d66850ffaa58f257801c5e1c491bc67c00751`.
The earlier `77bfce498e42f1ec44219af97ce4d0798cf4655a66a0e3b50953ca52aa8eb9ed`
compiler and its failed full-core attempt remain historical references.
They are not rerun or relabelled as a new baseline.

## Invocation

Use Python 3.11 or later and the standard library. Recipe and producer paths
are explicit; the script does not assume the original workspace location.
Provide the terminal Actions run JSON and artifact metadata JSON obtained
and preserved independently of the archive. The metadata must agree with
the requested run, recipe commit, workflow, archive length and digest.

```sh
python3 -B analyze.py CANDIDATE_ARCHIVE.zip \
  --recipe FROZEN_RECIPE_DIRECTORY \
  --producer Rattle-Compiler-Release-Kept-50587313067.zip \
  --run-record terminal-run.json --artifact-record artifact-metadata.json \
  --run 50590383627 --commit 4a5ad1b24c396269f7bb9c1fced825d55aaa3be2 \
  --sha256 EXPECTED_ARCHIVE_SHA256 --bytes EXPECTED_ARCHIVE_BYTES \
  --output analysis.json
```

If the frozen workflow is stored in the repository's workflow directory
instead of inside the recipe directory, supply its path with `--workflow`.
All other files listed by the freeze manifest must be present in the
recipe directory. The auditor reads and parses pinned data from `reuse.py`
without importing or executing that recipe code. It rejects optimized
Python and checks local files and both archives again before publishing
the analysis.

The run and artifact metadata are caller-supplied evidence. Their hash and
identity checks do not independently authenticate CI execution. They
prevent accidental or internally inconsistent cross-run attribution under
that stated trust boundary.

## Required acceptance evidence

The auditor requires the exact candidate stage order: fresh logic, core
interface, core contracts, positive helper theorem, helper typing, all
seven distinct negative controls, and the complete-core theorem attempt.
Complete-core typing must appear exactly after a successful full theorem.
Missing, duplicate, reordered or failed required controls are rejected.

Each negative must be a normal code-1 refusal with its intended semantic
goal, the unproved-goal diagnostic, the exact expected phase path, and no
accepted object. A resource stop cannot count as a semantic rejection.
Each accepted helper or complete theorem/typing stage must have exactly
its named, nonempty, digest-matched object in the archive. Empty output
maps or self-consistent empty object files cannot establish acceptance.

Commands are matched to the pinned producer command
templates, with only the reviewed source, work and output path changes.
The full theorem retains all 641 distinct canonical mappings, one thread,
theorem/contracts minimum type depth 2 and search depth 128. Typing remains
at depth 128. Selection, slicing, trial mode, added axioms, unproved flags
and disabled callee checking are rejected.

The exact build/source association includes the candidate compiler,
script inventory, source manifest and all three patch files, source tree,
profile, historical reference, generated source stamp, generator/native
image and their before/after boundary receipts. The archived manifest and
patch copies themselves are hashed. Production and mutated helper inputs
must match the pinned sixteen-file inventory. Proof source and logic
fingerprints must match the retained producer after the permitted path
substitutions.

Proof limits must be exactly the recipe's derivation from the build
limits: at most 4 GiB sampled process-group RSS, 8 GiB per-process address
space, 1 GiB memory/disk floors and a 0.05-second sampling period. Raw
commands, logs, metrics, phase labels and per-step receipt fields must
agree. These are checks of recorded evidence, not a new measurement or a
hard RSS guarantee.

`full_core_established` is true only when both the complete theorem and
typing are accepted. A successful workflow conclusion does not affect
that calculation. The combined completion index uses 1 for theorem plus
typing, 0 for incomplete, and labels the old reference as historical.
It makes no speed or memory-superiority comparison between runs.

An artifact whose build or required controls did not complete is rejected
by this acceptance auditor. That rejection is not a diagnosis of a proof
error and does not erase its raw build or resource-stop evidence. Such an
incomplete run needs a separately scoped factual report.

## Focused admission controls

`guard_controls.py` exercises the auditor's admission gates using actual
pinned producer command/record/object bytes plus explicitly labelled small
mutations and synthetic run-identity fixtures. It does not run any compiler
or establish any theorem. Run it with explicit paths:

```sh
python3 -B guard_controls.py --recipe FROZEN_RECIPE_DIRECTORY \
  --producer Rattle-Compiler-Release-Kept-50587313067.zip \
  --output NEW_CONTROL_RECEIPT.json
```

The frozen auditor at
`7450e395fa1bafce22458220bcf55c58c60e2ebf75a8ae3d38167480f5bd1403`
passed 26 focused guard controls. Receipt `auditor-controls-v2.json` has
SHA-256 `1b55b327d83e2e9502fb75ac9a167ad156e25b14ff964d6ea631e22367530b84`.
The earlier 21-control receipt is retained as historical evidence for the
previous auditor version. No candidate artifact has been audited by these
controls.

This auditor does not prove compiler equivalence, destructor contracts,
the mathematical soundness of the proof checker, FFI correctness or Linux
correctness. Hashes identify bytes and detect persistent changes; they do
not turn those trust assumptions into proofs.
