# One known-owner release candidate

This experiment builds and checks **one new compiler candidate**. The previous cache-release candidate is a pinned historical failed reference; it is neither rebuilt nor rerun. The target is a complete core theorem and typing under the unchanged budget, with no cross-run speed or memory-superiority claim.

The previous matched run [50587313067](https://github.com/Marxist-Leninist/rattle/actions/runs/50587313067) passed both control suites, but both full-core attempts hit the sampled RSS limit after the existing global release, in the `project:facade-check` interval. Neither full theorem nor full typing was accepted. Its candidate compiler is `77bfce498e42f1ec44219af97ce4d0798cf4655a66a0e3b50953ca52aa8eb9ed`.

## Source delta and trust

The source parent is still `4dc633f9d4988f1ef8232f0f9603259134395325`. All 38 fixed markers and the previous pre-transfer `std::alloc::release_kept()` call are retained. The only new edits in `compiler/proving/prover/src/theorem.rt` drop the owned `known: Vec<Contracts>` after the trial/full Gathering branch and remove only `known` from its later `mem::forget` tuple. Undoing these edits recovers the previous candidate byte-for-byte.

The source audit found no subsequent Contracts read after that boundary. `Plan`'s declared borrow lifetime comes from Headers and ClosedItems; its Contracts input has a separate lifetime. Project, Layers, Interfaces, diagnostic context, claims checking, assembly and all proof arguments remain intact. Other frontend owners and required theorem outputs remain alive.

This is an experimental implementation change. Ordinary construction performs normal type and borrow checks; acceptance is not a theorem of destructor contracts, panic freedom, semantic equivalence or native compiler correctness. Existing compiler, allocator, facade and checker assumptions remain. No new memory-saving bound is claimed. The workflow performs no production deployment.

## Exact reuse and fresh identity

The producer is [Rattle-Compiler-Release-Kept-50587313067.zip](https://github.com/Marxist-Leninist/rattle/releases/download/verification-tools-20261220/Rattle-Compiler-Release-Kept-50587313067.zip): 155,092,625 bytes, SHA-256 `88d5e81c8536eb7c35efd38fa32d66850ffaa58f257801c5e1c491bc67c00751`. Its build receipt is `1d3fd7a9c497d97438c80bc018d7188a80f9d2c66ba880ddca8473b13b7d6e8e`; workload receipt is `523f68fb080b62fa1b021d00e695759980e466ed11c9855bacb75c932048d53e`.

`reuse.py` pins twelve payloads, including the historical compiler and its source, build, workload, stamp and boundary records. The historical compiler is hashed during import and never executed as a new observation. The seed remains `31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a`, standalone generator `8a3fe5801f0f1fe789be372f0234772fa890cf5e77ebdde23ccecd685c38c465`, and native image `9980da911864f150123f594c692a61f4950289f77c9c538c1fda1681ffd30e01`.

Only the four exact Rattle-body files differ from the parent. Standalone AnTT, Rust allocator/facade, bootstrap and all other tracked inputs are unchanged. No Rust/Cargo rebuild is planned. One fresh worktree regenerates all three generated modules and mounts through the exact verified private generator slot, without fallback. Its compiler source stamp must differ from the historical reference. Shims, foreign imports, ABI listings and logic hashes must match the retained image before and after linking, or reuse fails. Source, recipe, tool, seed, archive and output bindings are checked before and after work.

## Strict proof attempt

The candidate receives fresh checked logic, core interface at depth 128 and contracts at depth 2. It must accept the production lifecycle theorem and typing, then normally reject all seven semantic mutants at their exact intended goals with no theorem output. Resource stops do not count as successful negative controls.

Only then does it attempt all 641 pinned core proof mappings, unsliced, with one proof thread, theorem depth 2/search depth 128, ordinary callee checking, no excluded modules and no added axioms. Complete-core typing at depth 128 is mandatory after theorem acceptance. Accepted helper objects and any accepted full theorem/typing objects are archived and hashed. Intended generated/mutated source bytes, dependencies, logic caches and final output bindings remain checked.

Proof limits remain at most 8 GiB per-process address space and 4 GiB sampled aggregate process-group RSS, with 1 GiB free host-memory and disk floors. If initial headroom lowers the build RSS allowance, proofs retain that smaller allowance. The default full theorem/typing timeout is 600 seconds. The unchanged supervisor keeps the group leader unreaped through cleanup and uses checked parent-death handling for its direct child. RSS is sampled; group-escaping processes and broader descendants after unexpected supervisor death remain outside that guarantee.

Markers retain their previous meaning. `project:facade-check` follows global release but spans native preparation and checking; it neither attributes allocations nor establishes internal checker entry. `antt:accepted` precedes claims checking/assembly. The two outer return markers can accompany errors. The pre-cleanup stop observation and post-cleanup log label are separate.

## Reproduction and result interpretation

The registered workflow has read-only permissions and downloads the durable pinned seed/producer. With a fresh source checkout and those inputs:

```sh
bash build-candidate.sh SOURCE_CANDIDATE SEED_COMPILER PRODUCER_ZIP ARTIFACTS
python3 -B measure_workloads.py --source-candidate SOURCE_CANDIDATE --artifacts ARTIFACTS --work FRESH_WORK --full-core-seconds 600
```

Optimized Python is rejected and provenance gates use explicit exceptions. The five historical supervisor controls bind its unchanged bytes; they are not relabelled as new runs. Small recipe controls cover actual producer payloads, historical-reference binding and rejection of changed inputs. Before/after checks detect persistent changes, not arbitrary changes restored between observations or independently authenticated execution.

Completion score is 1 only for an accepted new full theorem **and** typing, otherwise 0 for an incomplete attempt with valid controls. The historical reference retains its recorded 0. Stopped runs do not measure completed peaks; differences between hosts/runs establish no timing superiority. A green workflow can mean valid controls with an incomplete theorem. Whole compiler, FFI and Linux correctness remain unestablished, and native builds retain `--unproved`.
