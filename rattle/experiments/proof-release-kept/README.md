# Matched release-kept experiment

This is an experimental compiler engineering comparison. It does not establish native compiler correctness, allocator correctness, a complete core theorem, or a foreign-interface/Linux verdict. Production retains `--unproved` until the broader proof boundary is actually closed.

## Measured reason for this experiment

Phase diagnostic [50584282704](https://github.com/Marxist-Leninist/rattle/actions/runs/50584282704) completed generation, project finish and layers. Its complete 641-module core theorem then stopped at the unchanged sampled RSS budget. The pre-cleanup observation was `antt:check` at 126.968909315 seconds, with 4,302,901,248 bytes aggregate RSS and 8,242,900,992 bytes aggregate address space. There was no `antt:accepted` marker and no complete-core typing run. The helper theorem, typing and seven semantic rejection controls passed.

That outer marker precedes `Project.check_on`, including `send_ahead`, conversion in `Project.run`, an existing global `heap::release_kept()` call, and `facade::check`. It therefore does not locate the stop inside those operations or establish that the existing cache flush was reached. The source's approximate cache capacities are not measured occupancy or promised savings.

## The exact comparison

Both arms start from `4dc633f9d4988f1ef8232f0f9603259134395325`, use identical fixed markers, seed, O3 profile and native tools, and build into separate fresh directories. The candidate adds exactly one existing safe API call immediately before `self.send_ahead(pool)` in `compiler/antt/src/project.rt`, originally line 619:

```rattle
std::alloc::release_kept();
```

This is separate from the previous early-drop experiment. It changes no explicit lifetime/drop, contract, axiom, logic checker, proof selection or proof argument. The wrapper trims the current thread's Rattle heap and releases available already-freed global blocks. It cannot reclaim live compiler data or Rust/AnTT allocations. Concurrent frees/refills and a contended spare-list lock affect what a particular call returns to the OS. The original later global release remains present in both arms.

The ownership justification is the existing safe API and allocator invariants, subject to their model/compiler assumptions and normal heap-thread lifetime. No new allocator theorem or memory bound is claimed. This run measures a candidate; it does not assume a benefit.

The 28 earlier markers are retained. Ten nested markers are identical in both arms:

| Marker | Observation |
|---|---|
| `project:pre-transfer` | Before the candidate-only release; baseline performs no release here |
| `project:send-ahead` | Immediately before `send_ahead`; candidate release has returned |
| `project:sent-ahead` | Transfer returned, before worker dismissal |
| `project:run` | Worker dismissal returned, before `Project.run` |
| `project:convert` | `Project.run` entry, before decomposition/conversion |
| `project:converted` | Library conversion loop completed, before axiom registration |
| `project:drop-maps` | Before the existing three-map drop |
| `project:global-release` | Before the existing global release call |
| `project:facade-check` | Existing release returned, immediately before the native facade check call |
| `project:facade-return` | Facade call returned, before testing acceptance |

Markers report control flow, not a proof verdict or allocation attribution. The native facade itself performs preparation before checking. `antt:accepted` means the outer `prover.check_on` returned `Ok`, before `claims.check` and assembly. `theorem:checked-return` and `cli:proved-return` can accompany `Err`. Log-tail/RSS samples can straddle boundaries; `stop_observation` is retained before cleanup and `post_cleanup_log_phase` is separate.

## Exact tool reuse and fresh source identity

The durable producer archive is [Rattle-Compiler-Phase-Diagnostic-50584282704.zip](https://github.com/Marxist-Leninist/rattle/releases/download/verification-tools-20261220/Rattle-Compiler-Phase-Diagnostic-50584282704.zip), 105,025,406 bytes, SHA-256 `b3e972b2edc67761c42503ce47a2196f8a15491657e2d3985d60812447857597`.

`reuse.py` pins that archive, its build and boundary receipts, and every retained payload. The standalone generator is `8a3fe5801f0f1fe789be372f0234772fa890cf5e77ebdde23ccecd685c38c465`; native image is `9980da911864f150123f594c692a61f4950289f77c9c538c1fda1681ffd30e01`. The producer receipts remain unchanged. No Cargo rebuild or native boundary change is intended.

The standalone Rust generator depends on the pinned AnTT and allocator/build inputs, which these four Rattle-body edits do not modify. Each arm receives the exact verified generator in its own `build/cargo/release/antt` slot. The recipe checks both executable identity and the actual shell resolution, without fallback. All three generated modules and mounts are regenerated independently, including the compiler source stamp. Candidate and baseline source-stamp hashes must differ. The original ABI listings, logic hashes, generated AnTT shims and foreign imports must match byte-for-byte before and after linking, or reuse is rejected.

All provenance checks use explicit exceptions; optimized Python is rejected. Before/after checks detect persistent changes, not arbitrary changes that are restored between observations. The compiler, supervisor, OS, filesystem, seed and native toolchain remain trusted engineering components, not newly proved implementations.

## Proof workload and resources

Builds run sequentially under the existing build policy. Proof/checker commands use a separate policy: at most 8 GiB per-process address space, at most 4 GiB sampled aggregate process-group RSS, and 1 GiB free host-memory and disk floors. If initial headroom gives a smaller build RSS limit, proofs retain that smaller limit. The proof time limit defaults to 600 seconds per complete theorem/typing command. No cap is increased.

Each arm uses fresh checked logic, core interface at depth 128, core contracts at depth 2, the production lifecycle theorem and typing, and all seven semantic mutants. A rejection must be a normal exit 1 at the exact intended goal with no theorem output; a timeout/resource stop is never a successful negative control. Only after those controls does the runner attempt all 641 core proof mappings, unsliced, one proof thread, theorem depth 2/search depth 128, and ordinary callee checking. No modules are excluded and no weakening flag or axiom is added. Complete-core typing at depth 128 runs only after its theorem succeeds.

All accepted helper objects, and any accepted complete-core theorem/typing pair, are archived with hashes. Generated production/mutant inputs are checked against their intended bytes. Source, compiler, tool, recipe, dependency and cache bindings gate the final result. A successful workflow can mean both control suites passed while complete core remains incomplete; the receipt explicitly distinguishes these outcomes.

The unchanged supervisor keeps the child-group leader unreaped through group cleanup and uses checked parent-death handling for the direct child. Group RSS is sampled. Descendants that deliberately leave the group, or survive the direct child after unexpected supervisor death, are outside that guarantee. The five previously recorded supervisor controls remain bound to the identical `measure.py`; they are not relabelled as fresh runs.

## Reproduction

The branch's registered `.github/workflows/native-i5.yml` uses read-only repository permissions, two fresh pinned worktrees, the durable pinned seed ZIP, and the durable producer archive. The seed remains `31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a`. With those inputs locally, run:

```sh
bash build-matched.sh SOURCE_BASELINE SOURCE_CANDIDATE SEED_COMPILER PRODUCER_ZIP ARTIFACTS
python3 -B measure_workloads.py --source-baseline SOURCE_BASELINE --source-candidate SOURCE_CANDIDATE --artifacts ARTIFACTS --work FRESH_WORK --full-core-seconds 600
```

The comparison is one baseline-first then candidate trial. Completed full-core theorem plus typing is the primary completion score: 1 for an accepted bound pair, 0 for an incomplete attempt with valid controls. Equal scores are tied. Stopped RSS observations are censored at the shared budget; they cannot establish a completed peak-memory reduction or a speedup. Any later performance claim must reflect the actual receipts and this limitation. No candidate is deployed by this workflow.
