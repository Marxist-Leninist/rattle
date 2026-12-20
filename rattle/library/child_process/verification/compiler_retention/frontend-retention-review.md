# Frontend state retained across native checking

## Status and source boundary

This is a read-only source analysis at commit **4dc633f9d4988f1ef8232f0f9603259134395325**.
The companion JSON binds 24 primary files by Git blob and SHA-256 and records the
inspected ranges. No source lifetime was changed, no compiler or proof process
was run, and no allocation size, resident-memory saving or performance improvement
was measured.

The current call boundary retains substantially more frontend *state* than the
successful-return path reads. That is a statement about source ownership and
uses, not a measurement of the amount of live allocation. The most concrete
first direction is to let the preparation phase relinquish its owned borrow-check
solutions after claim accounting. Removing the broad diagnostic state would need
a larger, behavior-preserving separation of preparation, checking and explanation.

## The actual boundary and its gates

In [theorem/checking.rt](https://github.com/Marxist-Leninist/rattle/blob/4dc633f9d4988f1ef8232f0f9603259134395325/rattle/compiler/proving/prover/src/theorem/checking.rt),
`check_and_assemble` calls `prover.check_on(project, pool)` at line 47.
The result divides into two materially different paths:

- On error, lines 50–60 run the existing ordered explanation pipeline: contract
  tactics, unkept contracts, target messages, hidden-part advice, assembly and
  owed-debt advice, generated answers, `explain_all`, answer skeletons, source
  notes and finally claim diagnostics.
- On success, line 63 still calls **`claims.check()?`**. A trial can then return
  the checked interface without machine code. A full theorem must also call
  **`assembly.assemble(prover, &checked, below)?`** at line 68.

The native checker does not receive `Headers`, `Plan`, `Selected`, `solved`
or `known` as parameters to this call; it receives the prepared owned
`Project`. Those frontend values remain in the outer Rattle call frames.
The source does not justify bypassing the claim check, assembly computation,
coverage checks, linking or dependency records.

## Retained owners and their actual later uses

| Value | Owned or borrowed data visible in the pinned source | Use after native checking returns | Consequence for a future lifetime change |
|---|---|---|---|
| `headers: Headers` | Owns resolver `Definitions`, contract summaries, location map, constants, statics, earlier item data and other sets. `Definitions` itself contains items, names, paths, loaded interfaces, macros and resolver tables. | Only the error branch in `check_and_assemble`: type classification, scalar/name errors, sizes, first values, parametric obligations and source locations. | Full `Headers` is not a success-path requirement here, but cannot be freed while its borrowers or existing diagnostic calls remain. |
| `plan: Plan<'a>` | Borrows header items, closed items, summaries, unstated items and other item references; owns declaration/MIR maps, function plans, use lists, level maps, opaque-type and marker tables. | Only error explanation here, including hidden binders, recursive-size advice, first-value descriptions, parametric requests and skeleton rendering. | A stable diagnostic projection could in principle replace these later reads. A simple count/name list would not preserve the existing behavior. |
| `selected: Selected<'p,'a>` | Owns a MIR `Unit`, static/thread-local vectors and omitted-item list; function entries borrow `Planned` and `Callee` data from the plan/header chain. | Only error explanation here: selected recursive functions, selected MIR first values, described statics, thread locals and missing spec proofs. | Replace its diagnostic information before releasing it; then release plan before headers. The order is a real borrowing constraint. |
| `solved: Vec<SolvedItem>` | Owned in outer `check_theorem`; each entry owns borrow-check `Solution` data and ranged-body metadata while borrowing elaborated bodies. `Solution` includes statement/variable origins, holds, liveness, loans and hidden origins. | Its last read in `prove_stated` is `Claims::new` at theorem.rt:373. No later checker, assembler or explanation call reads it. | No new post-check summary is needed beyond the already-created Claims. The outer owned vector must be handed off or otherwise released by its owner after all generation/claim borrows end; dropping the borrowed slice cannot free it. |
| `known: Vec<Contracts>` | Owns decoded declarations, summaries, hidden definitions, rules, returned items, claims and other contract metadata; `contracts` is a slice alias. | Its final functional read in this body is through `Gathering::add` before line 445. It is then only passed to `mem::forget`. | Once prepared project and owned layers have been formed, this is another concrete owner whose early release merits compiler-checked investigation. The returned `Plan<'a>` borrows headers, not the `contracts` parameter of `plan_crate`; do not confuse decoded Contracts with the separately retained checked Interfaces. |
| `claims: Claims` | Already an owned `BTreeSet<ItemId>` plus `Vec<Location>` of unchecked claims; it borrows none of the source, headers or solutions. | Both `check()` on success and `explain()` on failure. | Retain this existing summary and its exact placement. Its source explicitly identifies claim accounting as trusted; treating it as optional would weaken acceptance. |
| `assembly: Assembly` | Owns crate name, selected `AsmFunction` metadata, reference MIR, linked IDs, a goals module and borrowed-layout preparation data. `take_goals` already moves the goals module into the project when assembly functions exist. | Error translation, and success-path assembly using the accepted interface plus below-crate interfaces. | Keep the assembly/claims checks, selected references, linking and AVX-512 decisions. A separate final-assembly record is possible in design, but compute cannot simply move before the accepted interface exists. The preparation-only borrowed-layout field is used by stub construction. |
| `layers` and `foreign` | Owned output theorem metadata, MIR, headers, dependency/use records, hidden parts, linking and foreign information, assembled before the native call. | `completed(layers, machine_code, foreign)` and theorem serialization after success. | These are required output state, not discardable diagnostics. They must survive or be faithfully materialized elsewhere, with the same acceptance boundary. |

Primary definitions: [Headers](https://github.com/Marxist-Leninist/rattle/blob/4dc633f9d4988f1ef8232f0f9603259134395325/rattle/compiler/proving/prover/src/headers.rt),
[Plan](https://github.com/Marxist-Leninist/rattle/blob/4dc633f9d4988f1ef8232f0f9603259134395325/rattle/compiler/proving/goals/src/plan.rt),
[Selected](https://github.com/Marxist-Leninist/rattle/blob/4dc633f9d4988f1ef8232f0f9603259134395325/rattle/compiler/proving/prover/src/select.rt),
[SolvedItem](https://github.com/Marxist-Leninist/rattle/blob/4dc633f9d4988f1ef8232f0f9603259134395325/rattle/compiler/proving/prover/src/generated.rt),
[Claims](https://github.com/Marxist-Leninist/rattle/blob/4dc633f9d4988f1ef8232f0f9603259134395325/rattle/compiler/proving/prover/src/theorem/claims.rt),
[Assembly](https://github.com/Marxist-Leninist/rattle/blob/4dc633f9d4988f1ef8232f0f9603259134395325/rattle/compiler/proving/prover/src/theorem/assembly.rt),
[Gathering](https://github.com/Marxist-Leninist/rattle/blob/4dc633f9d4988f1ef8232f0f9603259134395325/rattle/compiler/proving/prover/src/layers/gathering.rt).

### Existing end-of-process retention is explicit

[theorem.rt](https://github.com/Marxist-Leninist/rattle/blob/4dc633f9d4988f1ef8232f0f9603259134395325/rattle/compiler/proving/prover/src/theorem.rt):190–207
owns `solved`, `moved` and `hidden`, borrows them into preparation, and
intentionally forgets them only after `prove_stated` returns.
Lines 464–467 similarly forget selected/preparation/diagnostic owners after the
native call; `mem::forget` is not a reclamation boundary.

The CLI caller also retains `sources`, elaborated `bodies`, original `mir`,
checked `batches` and `session` across the theorem call, then deliberately
forgets them at [proofs.rt](https://github.com/Marxist-Leninist/rattle/blob/4dc633f9d4988f1ef8232f0f9603259134395325/rattle/compiler/cli/rattle/src/proofs.rt):388–390.
Error rendering still uses `sources` before that. Releasing only an inner owner
does not establish that all frontend representations disappear.

The earlier local `early-release.patch`, SHA-256
`5a6bedbb6b15ac83b59113bc4c7cd11899cb63ef32561537ee24411e3f68dcf4`,
drops exactly `wanted`, `trimmed`, `in_scope`, `of_closures`, `words`,
`inferred` and later `opaque`. It leaves the owners and diagnostic borrow
chain above intact. The source audit does not label those seven values small in
bytes or infer the size of the remaining values from the capped A/B outcome.

### MIR representations must be distinguished

A `Unit` owns vectors of named packed MIR. `Selected::only` makes owned
selected vectors; `Gathering::add_layer` moves its layer's selected MIR into
the resulting `Theorem`. Packed MIR clones copy their byte vectors in
[packed.rt](https://github.com/Marxist-Leninist/rattle/blob/4dc633f9d4988f1ef8232f0f9603259134395325/rattle/compiler/mir/src/packed.rt):99–109 and 182–192;
they are not merely reference-count increments. That identifies possible
distinct retained representations, but supplies no count or size for this run.
The actual theorem output still needs its MIR and dependency metadata.

## What a genuine diagnostic projection would have to preserve

A future separation could return an owned preparation result containing the
exact Project, Layers, Foreign, Claims, final assembly state and a diagnostic
record. That is an architectural direction, not an implemented refactor.

Some projections are concrete: the set of source locations that name types
(`hidden_errors::is_at_type`); function names and hidden-binder advice;
recursive-size messages; selected static/thread-local IDs and their missing
proof names; first-value rejection keys/messages; and parametric-obligation
names and locations. The full source maps and function-use graphs need not
necessarily remain if exactly the information those handlers read is copied
into owned records first.

There is a nontrivial late dependency. `Answers::explain` records actual
native refusals, then `add_skeletons` chooses open goals based on those
refusals. `Attempt::skeletons` calls `Skeleton::marks/given/answer`, which
currently consult the Plan, source types, levels and hidden binders. Therefore
one cannot just precompute one final error string before the check. A projection
needs the same per-goal data and conditional selection behavior, or an exactly
bound reconstruction on the error path. The first-value, hidden-end and
parametric handlers also filter, replace and order errors; preserve those rules
and unknown-error passthrough, not merely the final acceptance bit.

A reconstruction approach would have to retain or reload the **same bound
source/dependency/configuration snapshot**, verify it again, reproduce the
same identities and generated context, and handle reconstruction failure
honestly. Re-reading mutable source paths after the checker returns is not an
equivalent implementation. This is a broader change than releasing `solved`
or decoded `known`, and is not selected here.

## Concrete next investigation, without a patch

First inspect a preparation-to-check ownership handoff that ends the owned
`solved` lifetime after generation plus Claims creation, and ends decoded
`known` after all layer/dependency materialization. This avoids redesigning
late diagnostics. Exact caller ownership, outstanding borrows, destructor
contracts and failure paths must be checked by the compiler before treating
it as a viable implementation.

Only then consider the larger diagnostic projection for
`Selected → Plan → Headers`. Retain the source-independent Claims gate,
assembly validation, complete generated project, no-skipped-item accounting,
law/parametric proof citations, layer/type/header/dependency checks, all module
mappings and source provenance. A successful refactor would still require
matched accepted/refused behavior and genuinely completed proof checks;
source inspection alone supplies neither.

No native/Rust arena reclamation, allocator tuning, memory saving or compiler
correctness theorem is established by this analysis. A release-kept call frees
eligible already-freed blocks; it does not by itself dispose of these still-owned
frontend values.
