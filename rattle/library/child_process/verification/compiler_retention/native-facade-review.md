# Native facade source trace

**Pinned source:** `4dc633f9d4988f1ef8232f0f9603259134395325`. This read-only audit traces what `facade::check` does and where it already releases ownership. It makes no allocation measurement, memory-saving claim or new proof claim. No code, environment setting, build or proof run was changed.

## What a stop at `project:facade-check` would mean

That Rattle marker is immediately before the Rust facade call. It does not show whether parser teardown, project preparation, AnTT session construction or checking has occurred. The Rattle caller already drops its three temporary maps and calls the global `heap::release_kept()` before this marker; that releases eligible Rattle blocks, not live Rust/AnTT owners.

The actual export is `check::check` in [facade lib.rs](https://github.com/Marxist-Leninist/rattle/blob/4dc633f9d4988f1ef8232f0f9603259134395325/rattle/compiler/antt-facade/src/lib.rs). Its implementation is [check.rs](https://github.com/Marxist-Leninist/rattle/blob/4dc633f9d4988f1ef8232f0f9603259134395325/rattle/compiler/antt-facade/src/check.rs).

| Phase | Actual operations | Ownership and release boundary |
| --- | --- | --- |
| Entry and stack transition | `check` makes a cache PathBuf; `report_of` installs its once-only hook/no-huge-pages behavior, calls `end_parsers`, then `with_large_stack` | Parser senders are dropped and workers joined before fresh checker-thread work. Each large stack reserves 1 GiB lazily; that is not 1 GiB measured RSS. |
| Project preparation | `run` checks faults/shadowing, shares roots, validates modules, gathers dependency records and stand-ins, counts definitions, divides by floors and splits large modules | Project still owns libraries, generated payloads, floors/homes/handles and tables. Interface Arcs are moved into a local owner for later validation/encoding. |
| Resolver construction | `Attempt::new` builds roots/names; `resolver` builds layout and HeldTexts, drains libraries into Arcs and clones references into plugins | An explicit library owner outlives the resolver. Whole libraries are shared through Arcs; their source/module/pieces payloads remain live. HeldTexts also owns its text map. |
| AnTT session/checking | `check_modules` retains texts, enters attempts, builds prelude/session state, loads a dependency graph, calls `elaborate_graph`, validates records and writes carried parts | Globals, Table, graph, reports, scope tables and source/plugin owners have different lifetimes. This call can restart. |
| Facade validation/encoding | `run` may retry, joins damage checks, validates input hashes, errors, verdicts, axioms and carried results, then encodes the output | It releases libraries and later globals/modules through asynchronous `FreedAside`; interface Arcs and Table remain needed for encoding. |

The preparation details are in [Project](https://github.com/Marxist-Leninist/rattle/blob/4dc633f9d4988f1ef8232f0f9603259134395325/rattle/compiler/antt-facade/src/project.rs), [Library](https://github.com/Marxist-Leninist/rattle/blob/4dc633f9d4988f1ef8232f0f9603259134395325/rattle/compiler/antt-facade/src/library.rs) and [Floors](https://github.com/Marxist-Leninist/rattle/blob/4dc633f9d4988f1ef8232f0f9603259134395325/rattle/compiler/antt-facade/src/floors.rs). Their sizes scale with the project; this is a statement about source ownership, not an attribution of the observed RSS peak.

## Existing reclamation boundaries

[Parser teardown](https://github.com/Marxist-Leninist/rattle/blob/4dc633f9d4988f1ef8232f0f9603259134395325/rattle/compiler/antt-facade/src/stacks.rs) waits for jobs, removes queue senders and joins retained parser threads. The [large-stack helper](https://github.com/Marxist-Leninist/rattle/blob/4dc633f9d4988f1ef8232f0f9603259134395325/antt/crates/antt-terms/src/lib.rs) then starts and joins a fresh checker thread.

Within [`check_modules_once`](https://github.com/Marxist-Leninist/rattle/blob/4dc633f9d4988f1ef8232f0f9603259134395325/antt/crates/antt-elab/src/session/checks.rs), existing cleanup releases the graph loader after elaboration, ends its loop, drops completed graph work, clears graph nodes and drops `scope_globals` before constructing the final import result. The returned `LibraryChecked` still owns Globals, Table and reports.

Before encoding, the facade takes handed-back parts and separates Table from Globals/modules. `FreedAside::drop` starts detached work that uses another large-stack thread to destroy held data. Therefore a drop here can overlap later encoding; it does not establish that RSS has already fallen. Retry recovery explicitly drops checked state and uses `Arc::into_inner` to regain library ownership, rejecting unexpected remaining owners. These are existing boundaries, not proposed lifetime changes.

## Best next observation, only if the result warrants it

**Place the next narrow before/after observation around `check_modules(&roots, &mut resolver, options)` in `Attempt::new`.** This separates native facade preparation/resolver construction from AnTT's session/graph/checking path. Record the return before error propagation; a return is not acceptance, and retries can repeat the pair. A small earlier observation after `end_parsers` and at the large-stack closure's entry would identify the existing parser-stack release transition.

For module-level progress, an existing supported API already exists: [`CheckOptions.progress` / `Progress::to`](https://github.com/Marxist-Leninist/rattle/blob/4dc633f9d4988f1ef8232f0f9603259134395325/antt/crates/antt-elab/src/session/options.rs). The facade currently inherits `None`. It can report `Begun`, `Done` and `StartsOver`. Its documented interface returns no decision, is absent from cache keys, and preserves verdict/report/step/cache-file behavior in normal execution. A listener can still panic or affect timing. Events before a failed or restarted check are not an accepted theorem; `Done` is a module-local verdict and `to_come` is only an estimate.

**Adding Rust observations changes the native-image implementation.** A future diagnostic would require a newly reviewed and bound native image, source manifest and receipts. It cannot use the current image unchanged while claiming to contain those observations. No such patch or build was made here.

## Evidence limits

The trace does not say which inner phase the forthcoming run reaches, how much memory any owner holds, how many parser stacks actually exist at a sample, or how much any release would reclaim. Virtual reservation is distinct from committed RSS. No arbitrary allocator environment setting, weakened proof flag, new axiom/exclusion or unproved memory bound is recommended.

The companion JSON records the exact source hashes, phase operations, owner structures, release points and observation caveats.

