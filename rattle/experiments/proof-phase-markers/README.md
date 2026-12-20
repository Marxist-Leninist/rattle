# Locating the complete-core proof's resource stop

This is one experimental baseline compiler with fixed diagnostic output. It is not a memory optimization and does not establish compiler native correctness. The source parent is `4dc633f9d4988f1ef8232f0f9603259134395325`; only 28 `std::io::write_all(2, static_bytes)` calls are added in three files. Removing those new lines recovers all three pinned originals byte for byte. No proof call, lifetime, resource limit, selection rule, logical axiom, or instruction model is changed.

The preceding matched experiment, Actions run `50578831304`, built both compilers and passed both lifecycle theorem/typing and seven-error control suites. Both complete-core attempts stopped at a 4 GiB sampled RSS budget. They produced no complete-core theorem, and their full-core logs were empty. That observation supplies the reason for this diagnostic. It does not establish which internal phase allocated the memory or show that the lifetime patch improved it.

## What the markers mean

`phase-sources.json` records each fixed label, source path, and original source line. The phases cover front-end source checking, body elaboration, proof-file reading, contract loading, solving and stating, planning and selection, inference and project preparation, goal generation, final project construction, layer gathering, AnTT checking, and assembly. `theorem:after-generate` is immediately after `generate` returns. `theorem:pre-check` precedes `check_and_assemble`; `antt:check` precedes the actual `prover.check_on` call inside it.

Several labels have deliberately limited meanings:

- `theorem:checked-return` means `check_and_assemble` returned a result, which can be `Err`. It is not proof acceptance.
- `cli:proved-return` means the mapped `check_theorem` call returned a result, which can be `Err`. It occurs before writing a theorem file.
- `antt:accepted` means `prover.check_on` returned `Ok`. Claims checking and native assembly checks still follow it.
- `theorem:assembled` means the assembly call returned `Ok`; the ordinary remaining theorem and output checks are still required.
- There is no "released" label: this baseline preserves all original lifetimes, including the original `forget` calls. A later comparison would need the same marker placement on both arms, with accurate labels around an actual release.

The supervisor adds a passive marker field to its existing RSS samples by reading at most the final 16 KiB of the log. The process ownership, unreaped-leader cleanup, direct-child parent-death handling, resource checks, and return-code logic remain those of the reviewed supervisor. Every memory sample still controls the same stop policy; the additional field does not affect that decision. Raw logs preserve the complete printed sequence, while samples retain only the most recently observed complete line. Before a resource or time stop, `stop_observation` preserves that iteration's elapsed time, reason, phase, sampled RSS and sampled address space. The final log-tail label is stored separately as `post_cleanup_log_phase`, so cleanup output cannot overwrite the threshold observation.

These are observations, not atomic snapshots. A label can lag or straddle a memory sample, short phases can fall between samples, and a failed diagnostic write can leave the last observed label behind the executing code. Phase labels do not attribute individual allocations, live objects, or retained allocator pages. The raw sequence and source locations bound what can reasonably be inferred. The final theorem/typing outputs and the ordinary checker result determine proof acceptance; no label does.

Diagnostic writes can add elapsed time and may retry interrupted writes. The enclosing supervised command retains its wall-time and resource bounds. No speed or lower-memory claim should be based on this run. The positive and semantic-negative controls require their complete expected marker paths, so missing diagnostic output cannot quietly count as a successful control run.

## Reusing the exact native image

The workflow retrieves two durable prerelease assets from `verification-tools-20261220`:

- `rattle-seed-31a995f7.zip`, SHA-256 `23d89132ef4601cbfe31db0086d51b6b64612c69ed01323c9bb4fdc14481ade6`; its compiler must be exactly 111,878,736 bytes with SHA-256 `31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a`.
- `Rattle-Compiler-Memory-AB-50578831304.zip`, exactly 125,562,872 bytes with SHA-256 `1ab5eda263621df7ef032b698673b042bec7b9aabe335b82038ffd076162d1d3`.

`reuse.py` extracts only four named members from the second archive. It pins the original build receipt and native-image bytes, as well as the original generated ABI and logic-hash sources. The marker-only build regenerates the AnTT shim table, foreign import table, ABI listings, and logic hashes. Every one must match the original bytes before the old image is passed to the linker. The same checks run again afterward. The reused image has SHA-256 `9980da911864f150123f594c692a61f4950289f77c9c538c1fda1681ffd30e01`.

The native image reuse is an engineering byte-identity check. It is not a compiler, linker, C ABI, allocator, or operating-system proof. The standalone AnTT generator is rebuilt from the unchanged pinned source; the large Rust native runtime image is reused only after the explicit gates pass. The generator executable is fingerprinted before use and after copying into the artifact, so it can also be preserved for later reproducible work.

## Bounded build and proof sequence

The workflow makes a fresh common-source worktree and applies only `phase-markers.patch`. It uses the same pinned seed, O3 options, and compiler profile as the prior baseline, with serial crate compilation and two compiler/build threads. The build policy retains a 1 GiB free-memory floor and a 1 GiB free-disk floor. A successful build is not proof validation.

The separate proof policy remains exactly one proof thread, at most 8 GiB per-process address space, at most a 4 GiB sampled process-group RSS stop, 1 GiB free-memory and free-disk floors, and a default 600-second complete-core command limit. The proof commands freshly prepare logic, the core interface at depth 128, and core contracts at depth 2. They then check the actual lifecycle theorem and its typing and require all seven faulty helper bodies to fail with the expected goal and exit code 1. Timeout, signal, and resource stops never count as successful negative controls.

Only after those controls does the runner attempt the complete-core theorem with all 641 pinned proof modules, minimum theorem type depth 2 and search depth 128. No modules are excluded or selected, and there are no sliced, trial, unproved-module, no-callees, or added-axiom options. Complete-core typing at depth 128 runs only if the complete theorem is accepted. Both must succeed before `full_core_established` can be true, and final source, generated-input, cache, compiler, and output bindings must remain intact.

The entire run is a single diagnostic arm. A green workflow may mean `controls_passed_full_core_incomplete`. A supervised resource stop remains an unfinished proof, with the last observed phase and raw log retained for diagnosis. The native build's existing unproved boundary remains in place.

## Reproduction and evidence

The registered `native-i5.yml` workflow on the separate diagnostic branch performs the exact sequence. The equivalent build invocation is:

```sh
bash build-diagnostic.sh SOURCE_ROOT PINNED_SEED PREVIOUS_AB_ZIP NEW_ARTIFACT_DIRECTORY
python3 -B measure_workloads.py --source SOURCE_ROOT --artifacts NEW_ARTIFACT_DIRECTORY --work NEW_WORK_DIRECTORY --full-core-seconds 600
```

The artifact contains the diagnostic compiler and generator, exact native image, marker patch and source manifest, original and current build receipts, both image-reuse receipts, generated sources, resource policies, raw commands, logs, sampled memory/phase rows, seven separate negative results, and any accepted theorem/typing outputs. Source and tool fingerprints bind these records to the run. Existing result files are rejected rather than replaced.

`supervisor_controls.py` runs five tiny, separate controls for success, deliberate exit 1, timeout, aggregate parent/child RSS, and a leader that exits before its TERM-resistant child. Its success control also checks a real marker observation in sampled output. These tests validate the supervisor behavior they exercise; they are not compiler or theorem proofs.
