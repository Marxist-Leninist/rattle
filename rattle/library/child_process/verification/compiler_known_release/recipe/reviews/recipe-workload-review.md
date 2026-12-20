# Independent review of the known-owner release experiment

**Verdict:** no concrete blocker found to the already authorized bounded
build and proof attempt at freeze manifest
`4c5f6dcee358a0324c33ec0880789654b81471b7b0c7b9a6e306ffa4d0188a93`.
This is a read-only source and receipt review. The reviewer ran no build,
compiler proof, regression suite, supervisor control or CI job. No proof
acceptance or memory improvement is reported here.

## Source and build association

The new body retains the previous candidate's 38 markers and pre-transfer
cache release. Its only further semantic edit is `drop(known)` after the
trial/full Gathering branch, with `known` removed from the later forget
tuple. Reversing just that edit restores the previous instrumented candidate
byte for byte. The checker, claims, assembly, source-selection and error
paths remain in the same order. The four prepared source files match the
new manifest exactly.

The recipe creates one fresh candidate from pinned parent
`4dc633f9d4988f1ef8232f0f9603259134395325`. It checks the exact patches,
working-tree changes, profile, bootstrap seed, producer archive and built
compiler. Before/after recipe, source, generated-input and output bindings
are retained. The historical `77bfce498e42f1ec44219af97ce4d0798cf4655a66a0e3b50953ca52aa8eb9ed`
compiler is imported only for byte identification; the new build and
workload never execute it as a new baseline.

The ordinary compilation path reaches type and borrow checking. The
separate `ordinary-build-scope.md` records the primary source path and
digests. A successful future build would therefore be evidence of ordinary
compiler acceptance of the changed source. It would not prove destructor
contracts, panic freedom, semantic equivalence or compiler/native
correctness. The final recipe README states this distinction.

## Retained tools and native image

The producer archive is fixed at 155,092,625 bytes and SHA-256
`88d5e81c8536eb7c35efd38fa32d66850ffaa58f257801c5e1c491bc67c00751`.
The recipe pins all twelve extracted payloads and checks the producer's
build, source, generated stamp, workload and failed full-core result.
Reference metadata must identify the recorded RSS stop in
`project:facade-check`; it cannot become a successful or newly measured
baseline by changing a result label.

The exact generator is executed from its verified private PATH slot.
Generated modules and mounts are recreated in the fresh build directory.
The new source stamp must differ from the reference stamp. Regenerated
shims, imports, ABI listings and logic-hash source must match the retained
native image's boundary before and after linking. A mismatch rejects
reuse. No native-image or generator correctness theorem is inferred from
these identity checks.

## Proof workload and acceptance

Comparison with the previous reviewed workload shows the proof command
construction is unchanged; the adaptation removes the second arm and
adds the explicitly historical reference record. Fresh checked logic,
core interface and core contracts are created for the new compiler.
Earlier proof objects and caches are not substituted for these stages.

The required sequence remains the positive lifecycle theorem and typing,
then seven distinct semantic mutants, then the complete 641-file core
theorem. Each negative must exit normally with code 1, its expected goal
diagnostic, the normal unproved-goal message, the expected phase-marker
path, and no theorem output. Resource stops cannot satisfy that condition.

The full theorem keeps one thread, theorem/contracts minimum type depth 2,
search depth 128 and all canonical proof mappings, without selection,
slicing, trial mode, added axioms or callee exclusions. Full-core success
also requires the separate depth-128 typing command to finish normally
with a nonempty output. Accepted output files are copied, hashed and
retained; final checks bind their originals and copies, generated controls,
source inputs and checked-logic contents.

The unchanged resource supervisor is SHA-256
`1f1d48e65b61e362727e118cc68e537e0bd85f0be98a15e2f992866281e9dfe4`.
The proof policy retains at most 8 GiB address space, 4 GiB sampled
aggregate process-group RSS and 1 GiB host-memory/disk floors. The direct
child and process-group cleanup scope is documented; sampled observations
are not a hard RSS guarantee. No supervisor regression was rerun by this
reviewer.

## Evidence and reporting

The author's frozen recipe receipt records nine successful small controls,
including the actual twelve-payload producer audit, historical-reference
binding, and rejection of a changed historical receipt. I read the script
and receipt and matched their final source hashes; this is not an
independent execution of those controls.

The previous failed run and the forthcoming candidate have different
execution histories. They must retain distinct result identities. No
cross-run speed or memory-superiority conclusion follows from them. A
green workflow can record valid controls and an incomplete full-core
attempt; only actual theorem plus typing acceptance can change the
full-core completion result. Whole compiler, FFI and Linux proof status
remain outside this experiment.

All 15 files in the freeze manifest were rehashed unchanged at the end of
the review. Exact hashes and source comparisons are recorded in
`recipe-workload-review.json`.
