# Independent phase and allocator review

20 December 2026. This addendum leaves `REVIEW-FINAL.md`, the A/B receipts, the phase package and every proof input unchanged. It used read-only Git-object access on GETH and local ELF/source inspection. It ran no compiler, proof, build, regression or allocator experiment.

## Phase diagnostic gate: GO for the reviewed frozen package

The final package is suitable for its stated purpose: identify the last observed compiler phase at a bounded stop. It establishes no memory improvement or full-core completion.

I independently verified that removing the 28 added static diagnostic writes recovers all three pinned original source files. There is no proof-call, proof-flag, condition, lifetime or logic change. The source manifest's three corrected original-line locations now match. The native-image reuse gate binds the old archive/receipt/image and checks regenerated shims, imports, ABI and logic material before and after linking. The workload keeps the complete 641-entry map, one compiler proof thread, theorem depth 2, search depth 128, subsequent typing depth 128, and the same positive and seven semantic refusal controls.

The final observer captures `stop_observation` before termination and records `post_cleanup_log_phase` separately. I inspected, but did not rerun, the author's five successful v3 controls. Its timeout control records `theorem:generate` at stop and a different `cleanup:term` marker written during SIGTERM cleanup. Thus cleanup output does not overwrite the reported stop phase. Existing ownership/termination and acceptance gates remain intact.

The hard per-process address-space limit and sampled process-group RSS/floor stops remain distinct. Marker output and samples are observations, not atomic phase attribution, and instrumentation itself affects timing. `antt:accepted` denotes the successful kernel-check return at its precise call site; later claims/assembly and final workload acceptance still have their own gates.

Final reviewed anchors:

| File | SHA-256 |
| --- | --- |
| `phase-markers.patch` | `ac157b8daf03f3a6e417f6ad140b9132d730d1e30aa9b3182efbff1f591ed93e` |
| `phase-sources.json` | `5b7c41beb0965e81dc5f8aaf4a23d70dec2e39a506f9ba813bd04cf7065352a0` |
| `measure.py` | `1f1d48e65b61e362727e118cc68e537e0bd85f0be98a15e2f992866281e9dfe4` |
| `measure_workloads.py` | `926adfeed243c78916fbc0587591c01d3de645218ca76a73cdd8778736fe32be` |
| `supervisor-controls.json` | `a3adb074a743a0dbb6f8ff1a3284e4d28b6602416d3056d75d375651b5e11ab5` |
| `README.md` | `e4290104bcec528e32169523b119a20acb5a793a159ec06a2c85c95221b6d731` |

## Actual allocation paths

**No supported allocator environment setting was found that controls this build's custom allocation paths.** Generic glibc or mimalloc tuning is therefore not an evidence-backed next experiment for this executable.

All source references below are to exact parent commit `4dc633f9d4988f1ef8232f0f9603259134395325`. The capture `allocator-audit/sources.json` records full Git-blob hashes and either complete contents or explicitly bounded excerpts. Local `allocator-audit/inspect.py` checks the preserved archive and payload identities, then parses their ELF metadata and selected symbols without extracting or executing the binaries.

The inspected native image is SHA-256 `9980da911864f150123f594c692a61f4950289f77c9c538c1fda1681ffd30e01`; baseline compiler is `f33002fbf311d44a0c1d4df229dbcbed5bdb06e401a992fb12f615fdc35747e0`. Both are x86-64 ELF static PIEs with no PT_INTERP or DT_NEEDED entries. The build recipe selects `x86_64-unknown-linux-musl`. Both payloads contain the custom Rust allocator definitions; the compiler also contains the Rattle heap allocation/free routines. These observations corroborate the pinned recipe; they are not a compiler/linker refinement theorem.

| Path | Actual mechanism and memory consequence | Pinned primary source |
| --- | --- | --- |
| Rattle allocations | `std` supplies `heap::Heap` through the default allocator macro. Small blocks use per-thread heaps; large freed blocks can remain mapped in size-class slots. Source comments estimate about 400 MiB retained, potentially twice that after shrinking; this is the implementation's estimate, not a measured contribution to the stopped run. | `rattle/library/std/src/alloc.rt:9,21–32`; `heap/src/alloc.rt`; `heap/src/alloc/kept.rt:4–17,67–90` |
| Rust/AnTT general allocations | The native image installs `image::allocator::Allocator` as Rust's global allocator. Adjusted sizes up to 1 MiB use its classes, thread caches and shared pools. Larger/high-alignment requests fall back to `std::alloc::System` in the musl image. | `rattle/bootstrap/image/main.rs:18–19`; `allocator.rs:18–27,44–48,332–384` |
| Custom Rust pools | New chunks map 64 MiB plus alignment space. Each span-size pool keeps up to its 8 MiB page budget; later free spans receive MADV_DONTNEED and remain mapped for reuse. Thus releasing physical pages does not necessarily release virtual address space. The file has no munmap path or environment reader. | `rattle/bootstrap/image/allocator.rs:113–164` |
| AnTT term tables | AppendVec directly reserves PROT_NONE ranges and makes prefixes writable in 64 MiB chunks. Default session capacities adapt to RLIMIT_AS, aiming at about one quarter of that limit; pages need not become resident merely because they are reserved. This arena path is present in the native image's symbols. | `antt/crates/antt-appendvec/src/reserve.rs:4–16,92–107,123–226`; `antt-terms/src/syntax.rs:382–455` |
| AnTT stacks | Parser workers reserve 1 GiB each, with up to four retained parsers. They are ended before a check starts; the checker then uses a 1 GiB kernel stack. Background freeing can also request a large stack. These are separate from the Rattle compiler's 4 MiB worker stack. No claim is made that all four parser workers existed in either stopped run. | `rattle/compiler/antt-facade/src/stacks.rs:4–5,31–35,70–95`; `check.rs:106–119,381–391`; `antt/crates/antt-terms/src/lib.rs:102–130`; `rattle/compiler/limits/src/lib.rt` |

The exploratory capture also includes `antt/kernels/proved/store/src/{raw,life,hint}.rs`. Those files are not used here as evidence that this native image runs that separate store. The actual arena attribution above uses its directly linked AppendVec path.

## Which existing controls apply?

The repository's `rattle/bazel/malloc.bzl:9` defines `GLIBC_TUNABLES` with 64 MiB top padding, huge pages and a large tcache count. That is a Bazel execution setting, not a hook in either custom allocator. The pinned bootstrap image instead has its explicit custom allocator and musl fallback. The `MiMalloc` export in `bootstrap/image/for-antt/lib.rs:12` is an alias for this same custom allocator; it does not establish upstream mimalloc environment support.

I found no `getenv`, `env::`, glibc/mimalloc option or tunable reference in the pinned custom allocator and Rattle heap source trees. The binary's lack of the candidate environment strings corroborates that search but is not a proof of all possible runtime behavior. No glibc arena/tcache setting, mimalloc setting or preload replacement is recommended for this static artifact.

Two source-level mechanisms are real but are not environment switches:

- `std::alloc::release_kept()` calls Rattle heap trimming/release routines. Adding a call would be a new compiler implementation change. It releases freed Rattle blocks; it does not reclaim live proof objects, Rust pools, active term arenas or large stacks.
- Arena sizing already observes RLIMIT_AS. Increasing that limit can increase the default arena reservation as well as permit more address space. Therefore a larger virtual cap is not a neutral experiment in reservation behavior, even when proof flags remain identical.

## Next bounded observation

Wait for the already authorized phase diagnostic. If it locates a pre-check stop, the next useful read-only measurement is to align the phase with thread count and mapping-level Size/Rss/Pss, including PROT_NONE reservations and anonymous mappings. Summaries should omit live addresses. An external smaps capture is still an observation, not an atomic census or a proof of allocation liveness.

That separates retained heap pages, live allocations, term reservations and stack reservations before choosing a code change. The approximately 7.7 GiB virtual / 4 GiB resident stop cannot currently be assigned to any one of these mechanisms. No new run, environment change, cap change, tuning claim or performance ranking follows from this audit.
