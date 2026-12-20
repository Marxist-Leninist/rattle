# Independent single-candidate result-auditor review

**Verdict: GO for using the reviewed auditor on the forthcoming artifact.** No concrete remaining blocker was found. This is a source and evidence-binding review; it does not establish a new proof result.

The reviewed analyzer is `analyze.py` SHA256 `7450e395fa1bafce22458220bcf55c58c60e2ebf75a8ae3d38167480f5bd1403`. Its recipe freeze remains `4c5f6dcee358a0324c33ec0880789654b81471b7b0c7b9a6e306ffa4d0188a93`. The earlier recipe review was left unchanged.

## Checks reviewed

The required order is logic, core interface, core contracts, helper theorem, helper typing, seven negatives in the order gate/clear/wait/exit/pid/stop/lost, and the complete core theorem. Exactly one complete-core typing step must follow an accepted theorem. Both must pass before the full-core result can be true. The complete theorem retains all **641** proof mappings, theorem depth **2**, search depth **128**, typing depth **128**, one thread and no exclusions, slicing, trial mode or added axioms.

Each negative requires its intended goal, normal exit status 1, the expected checker-marker path, bound raw command/log/metrics, and no accepted output. The original and seven mutated source pairs are checked against all 16 pinned generated-input hashes. Accepted helper/full-core theorem and typing objects must be nonempty and agree with both output digests and the exact archive object inventory.

The auditor binds the new compiler bytes, source manifest and changed-source hashes, generated ABI/logic/source stamp, retained generator/native image, and equal before/after reuse records. Commands match the pinned producer templates after explicit path remapping. The previous compiler `77bfce49…` remains a historical failed reference, not another newly executed arm. The ranking records completion only; it does not rank cross-run speed or memory.

Supplied terminal/API records must agree on run ID, head commit, workflow path, artifact identity, archive size and digest. The proof policy retains at most 4 GiB sampled group RSS, 8 GiB per-process address-space limit, and 1 GiB host/disk floors. Inputs are rechecked before exclusive result creation and readback.

## Finding resolved

The initial analyzer `d288bf56…` pinned local source records and receipt fields but did not hash the four copies carried inside the result archive. A stale or changed archived source copy could therefore escape that consistency check.

The final analyzer adds `archived_source_gate` for `source-manifest.json`, `phase-markers.patch`, `release-kept.patch` and `known-release.patch`. Removing only this function and its call recovers the initial analyzer's exact SHA256, confirming the narrow delta. All four members are now hashed against the frozen pins before the rest of the audit.

## Control evidence and limits

I read the complete control driver `bd7905038a5bae139e374e82d5fcc2c4198c5460ebf72b61607b8cfce060cb69` and its 26-pass record `1b55b327d83e2e9502fb75ac9a167ad156e25b14ff964d6ea631e22367530b84`. The new controls include actual source bytes in a small archive and separate changed-byte rejection for each of the four copies. Those records are admission-guard evidence; they are not candidate execution or full-core proof evidence. I did not rerun them.

No actual new candidate artifact was audited in this review. The root must supply its terminal and artifact identities after CI completes. Preparation outputs retained only as digest records remain dependent on the trusted execution receipts; the archived accepted theorem/typing objects are directly read and hashed. API/capture records are not authenticated execution evidence, and before/after checks do not exclude arbitrary transient changes restored between observations. Sampled RSS supervision is not a hard RSS cap. Budget stops do not establish completed peak memory or throughput. An ordinary successful compiler build does not prove compiler correctness or destructor contracts.

Review performed without executing the auditor, controls, compiler, proofs or CI, and without SG or recipe mutations. Exact review identities and findings are recorded in the companion JSON.

