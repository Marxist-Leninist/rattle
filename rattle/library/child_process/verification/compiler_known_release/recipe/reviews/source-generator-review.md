# Known-release source and generator review

**Verdict: GO for the parent-authorized bounded experiment.** No concrete
source-delta or generator/native-image reuse blocker was found at frozen
manifest `4c5f6dcee358a0324c33ec0880789654b81471b7b0c7b9a6e306ffa4d0188a93`. This is a prelaunch engineering
review, not compiler/proof acceptance or evidence of a memory improvement.

## Exact source comparison

The parent remains `4dc633f9d4988f1ef8232f0f9603259134395325`.
I compared all four prepared files with the prior release-kept candidate.
Three are byte-identical. The theorem source changes from
`bf92dbaa910760495d072cde6d55c8c979b76438fdcbf750756d4df7390b614b`
to `c9e94fbd616f58ff33dfc2baef7d34602e9845353300d5194406fcc11cf26f6f`
only by inserting the comment/`drop(known)` after the Gathering branch and
removing only `known` from the later forget tuple. Undoing these edits
recovers the previous candidate exactly.

All **38 unique markers**, their per-file sequences, the pre-transfer
release call and the later global release are retained. The error explanation,
Claims, Assembly, checked-Interfaces and complete output/dependency paths are
unchanged. The proposed Rust native-observation patch is absent. This change
releases one decoded owner; it does not discard its diagnostic borrowers or
claim that other frontend owners vanish.

## Reuse and build association

I independently streamed the actual 155,092,625-byte producer ZIP and checked
its SHA-256 `88d5e81c8536eb7c35efd38fa32d66850ffaa58f257801c5e1c491bc67c00751`.
Across the archive reads, all twelve selected payloads matched the recipe pins,
including generator `8a3fe580…`, native image `9980da91…`, historical
compiler `77bfce49…`, the build/workload records, original boundary records
and generated identities. The archive members were not executed.

The recipe retains the justified Rattle-only reuse boundary: exact parent
source plus four pinned Rattle-body edits, unchanged standalone AnTT/Rust
allocator/facade/bootstrap inputs, and a verified private generator PATH slot.
It regenerates all three generated modules and mounts, requires a new compiler
source stamp, and rejects reuse unless shims, foreign imports, ABI listings and
logic hashes equal the old native boundary both before and after linking.
Build receipts associate the exact new compiler with its source, seed, profile,
scripts, generated inputs and retained tools. The old compiler is a bound
historical failed reference, not a newly executed comparison arm.

Reviewed primary recipe identities:

| File | SHA-256 |
|---|---|
| source-manifest.json | `f19b10b4795ea46507c0ba42f951667ee987a1540ff8278959fa1d3963866396` |
| known-release.patch | `e435f7addc03bd633636627f4c831ea3908c4fb3c3799375819e048cbd42c79a` |
| build-candidate.sh | `c21467842573dc018ca7280b46a91c1a6646234e8173dc0dd10fcbc4ea2a38b9` |
| reuse.py | `fc92f750c75bd487e93952ced53f7f9c19aa8865106f74c21618118faf7a2cd7` |
| build_receipt.py | `14f945c65fdc1fc7f0c1b06ea899b4bc0e353a8dfcde83fa00562eb76e2eb134` |
| measure_workloads.py | `fce0471a381fbe39821089c2c082eb9288ff8b9e301a8d6a5171b68fa2601e5f` |
| unchanged measure.py | `1f1d48e65b61e362727e118cc68e537e0bd85f0be98a15e2f992866281e9dfe4` |

All fifteen entries in FINAL-HASHES.json were independently rehashed and matched.
The workload delta selects one fresh candidate while retaining the strict
641-mapping, one-thread theorem/typing profile and the existing source, control,
resource and final-receipt gates. No cap increase or process-lifetime change was
introduced. The workflow does not deploy to production.

## Interpretation limits

A successful fresh bodies build would show ordinary compiler acceptance,
including borrow checking, as traced in the adjacent
`ordinary-build-scope.md`. It would not establish a theorem of the new
destructor call's contracts, panic freedom, semantic equivalence, the native
compiler or its borrow checker. Those claims remain absent from the recipe.

I read the author's nine-control record but did not rerun its controls.
I ran no compiler, proof workload or deployment, modified no recipe source,
and made no SG mutation. Source and archive observations establish the stated
bindings; they are not immutable execution attestation. Memory savings and
full-core completion must be reported only from a later actual result.

The earlier frontend audit's pristine claim/assembly anchors are corrected in
`../../core-continuation-0338/frontend-retention-review-erratum.md`
(SHA-256 `88f1efcc3463989ebfb70f124c254118746ff9eb52bf29a1517c986570ad7c2c`):
`claims.check` is line 62 and `assemble` line 67. The original frozen audit
and candidate bindings remain unchanged.
