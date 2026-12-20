# Known-owner release candidate: recorded result

The fresh compiler built successfully and passed its helper theorem, helper typing check and all seven semantic negative controls. **The complete-core theorem still hit the unchanged 4 GiB sampled RSS limit.** No complete-core theorem or typing object was produced. This candidate has not removed the resource blocker, and it is not a compiler, FFI or Linux correctness result.

The independent evidence auditor accepted the recorded input, command, output and identity bindings. Its `full_core_established` result is **false**. A successful Actions job means the experiment and its required controls completed; it does not change that proof verdict.

## Experiment identity

| Item | Exact identity |
|---|---|
| Actions run | [50590383627](https://github.com/Marxist-Leninist/rattle/actions/runs/50590383627) |
| Recipe commit | `4a5ad1b24c396269f7bb9c1fced825d55aaa3be2` |
| Branch | `verification/proof-known-release-20261220` |
| Underlying compiler source | `4dc633f9d4988f1ef8232f0f9603259134395325` |
| Frozen recipe manifest | `4c5f6dcee358a0324c33ec0880789654b81471b7b0c7b9a6e306ffa4d0188a93` |
| New compiler SHA-256 | `bd543e46d8da9d2b3e1a5f352338f9ca1f403ba982168badf1c96982190ae0c9` |
| Build receipt SHA-256 | `fd5cdf5e5e352db23cf3e4fc6e1c6155a4b78c450e52c2210aa9e64d4ce0b686` |
| Workload receipt SHA-256 | `bd014b887ece53721732c61f1cf901d1cc08a458f2d128779c5caddaeb9d251a` |
| Actions artifact | `17351742768`, `proof-known-release-50590383627` |
| Exact ZIP size | 105,050,199 bytes |
| Exact ZIP SHA-256 | `2f76a328847673a41fa1f14e8c9ec18370b7ada6cf7441e197b7bf961bb69455` |

The exact archive is durably available as [Rattle-Compiler-Known-Release-50590383627.zip](https://github.com/Marxist-Leninist/rattle/releases/download/verification-tools-20261220/Rattle-Compiler-Known-Release-50590383627.zip).

Only one new compiler and workload were run. The earlier compiler `77bfce498e42f1ec44219af97ce4d0798cf4655a66a0e3b50953ca52aa8eb9ed` remains a historical failed reference from run 50587313067. It was neither rebuilt nor rerun here.

## Source change and build gates

The candidate retains the previous 38 phase markers and pre-transfer `std::alloc::release_kept()` call. It adds `drop(known)` after the last Gathering use and removes only `known` from the later `mem::forget` tuple. Undoing those two edits restores the previous candidate's theorem source byte for byte. Diagnostics, Claims checking, Assembly, stored interfaces and native checking remain in the reviewed source path.

The build used the exact retained seed, standalone generator and native image. It regenerated all three generated source modules and mounts, including a fresh source stamp. Before and after linking, the regenerated shims, imports, ABI tables and logic identities had to match the retained image. The successful fresh build records ordinary type and borrow-check acceptance. It does not establish destructor contracts, compiler equivalence or native correctness.

The source audit traces one whole decoded core-contract entry in this owner on the exact full-core preparation path. That is an outer object count, not a measured heap size. Separate stored-interface and native owners remain; serialized contract bytes must not be treated as RSS bytes reclaimed by the drop.

## Actual checks

| Stage | Recorded result | Elapsed seconds |
|---|---|---:|
| Fresh checked logic | Accepted, exit 0 | 40.3353 |
| Core interface, depth 128 | Accepted, exit 0 | 0.8591 |
| Core contracts, depth 2 | Accepted, exit 0 | 79.5846 |
| Helper theorem, depth 2 | Accepted with a nonempty archived object | 1.7818 |
| Helper typing, depth 128 | Accepted with a nonempty archived object | 0.5991 |
| Seven distinct semantic negatives | Each normally rejected with exit 1 and its expected goal | 1.72–1.80 each |
| Full core theorem with 641 proof mappings | Stopped by the RSS guard, exit -15 | 104.2289 |
| Full-core typing | Not attempted because the theorem was not accepted | — |

The full command kept all 641 canonical proof mappings, one proof thread, theorem depth 2, search depth 128, no excluded modules and no added axioms or weakened proof options. A successful full theorem would have been followed by typing at depth 128. Both the accepted-object presence checks and the negative-control checks were independently audited from the raw archive.

## Resource-stop observation

| Quantity | Recorded value |
|---|---:|
| Sampled process-group RSS limit | 4,294,967,296 bytes |
| Per-process address-space limit | 8,589,934,592 bytes |
| Host free-memory floor | 1,073,741,824 bytes |
| Free-disk floor | 1,073,741,824 bytes |
| Polling sleep setting | 0.05 seconds |
| Pre-cleanup stop observation | 104.104273621 seconds |
| Phase at that observation | `project:facade-check` |
| RSS at that observation | 4,296,069,120 bytes |
| Address space at that observation | 8,217,083,904 bytes |
| Largest sampled group address space | 8,221,687,808 bytes |
| Wait-accounted peak child RSS | 4,298,121,216 bytes |

The log contains the same 32-marker prefix through `project:global-release` and `project:facade-check`, with no facade-return or accepted/assembly suffix. It reached the marker placed after the existing global release. The broad facade interval still includes native preparation, parser teardown, resolver construction and checking; these markers do not establish which internal native allocation or checking stage caused the growth.

RSS is sampled, not a hard kernel-enforced process-group cap, and shared pages can be counted more than once. The stop censors the completed peak and runtime. The old reference was not rerun on this runner, so this result establishes neither a memory-saving amount nor timing superiority.

## Combined completion index

| Rank | Entry | Completion index |
|---|---|---:|
| Joint 1 | New known-release candidate | 0 / 1 |
| Joint 1 | Historical pre-transfer-release reference | 0 / 1 |

This index uses 1 only for an accepted complete theorem **and** typing object; 0 means that completion is unestablished. It is not a percentage of compiler correctness, a speed ranking or a memory ranking.

## Evidence and reproduction

`records/analysis.json` is the actual accepted audit result, SHA-256 `a57443b15361ce139ec01030f6cf39b66e4d542553fa3d91e343afdaae8eedee`. The canonical auditor is `records/analyze.py`, SHA-256 `7450e395fa1bafce22458220bcf55c58c60e2ebf75a8ae3d38167480f5bd1403`; its 26 focused admission controls and independent review records are retained separately. `records/AUDITOR.md` gives the portable invocation with explicit recipe, producer, terminal-run and artifact-metadata paths.

`records/observations.json` collects the measured result and exact identities. `records/curation.json` hashes **88 text records, totaling 1,854,125 bytes**, copied without alteration from the exact ZIP into `records/`. The selection includes command, metric, sample and log records, source/patch receipts and generated/production/mutated Rattle inputs. Individual compiler-build records remain in the ZIP.

Both accepted binary helper objects remain only in the exact ZIP, with their byte sizes and hashes listed in the curation manifest. There is no accepted full-core object. Raw GitHub terminal-run, artifact and job metadata are retained alongside the audit. The private transfer intermediate `sg-transfer.json` and SG tool-wrapper/advisory text are excluded from the public curation.

The auditor rechecks recipe, archive and metadata identities before publishing its result. These checks detect persistent byte changes and inconsistent attribution under the stated trust boundary; they do not authenticate CI execution or prove the checker, compiler, foreign interface or kernel. The whole-native result remains unproved.
