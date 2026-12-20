# Does full core populate `StatedCrate.known`?

**Yes. For the exact successful fresh preparation and full-core path, this owner contains one decoded `Contracts` value for core itself.** It is not empty merely because core has no lower crate dependencies. This conclusion is a source trace, not an allocation measurement or a new accepted proof.

The trace is pinned to compiler source `4dc633f9d4988f1ef8232f0f9603259134395325`. The frozen known-release recipe leaves this construction path unchanged; it adds the later `drop(known)` after Gathering's final use. All source hashes, Git blob IDs and command-record hashes are in the companion JSON.

## Construction and retention

1. In `compiler/cli/src/arguments.rt`, the contracts list starts empty (line 270), and `--contracts` pushes a path (603). The `--antt` proof/spec mappings use a separate list (604). Thus 641 proof mappings do not mean 641 `Contracts` entries.
2. The fresh core preparation command has **zero `--contracts` inputs**. CLI `proofs.rt` calls `read_contracts` for its dependencies (105); with no paths, it returns an empty `below`. In `contracts/passing.rt`, `pass_on` creates its result solely by iterating `below` (116–138), so the passed-contract sidecar is also empty. The successful contracts stage constructs core's own checked `Contracts` (contracts.rt 236–262) and writes it separately from the passed list (CLI proofs.rt 116–144).
3. The full theorem command supplies **one** `--contracts …/core.contracts`, source `core/src/lib.rt`, and all **641** proof mappings. `read_contracts` decodes the whole object, sees an empty passed list, records its separate interface, and calls `whole.add_to(&mut all)` (CLI proofs.rt 227–270). `Contracts::add_to` inserts/replaces the actual whole object; `place_in` creates the first slot when needed (passing.rt 192–198, 236–248). The returned vector therefore has exactly one entry for core.
4. CLI moves that vector into `Prover::check_theorem` (proofs.rt 360–379). The prover moves it into `state_crate` (theorem.rt 171–203). `Unchecked::unless_known` finds core already present, checks its freshness, and returns `None` with no new debts (unchecked.rt 47–71). **It does not remove core from the vector.** Its early memory cleanup frees definitions in other `stated`/validation modules, not the `known` entry.
5. `state_crate` stores the vector in `StatedCrate` (theorem.rt 565–614). `prove_stated` takes ownership and borrows `known.as_slice()` (227–237), including for the final Gathering operation (428–440). The pristine code retains it through checking and then calls `mem::forget` (464–467). The candidate's new drop therefore acts on a present owned core-contract object on this path.

## Counts and memory interpretation

| Quantity | Source-derived count on this successful path |
|---|---:|
| Preparation's lower-contract inputs | 0 |
| Passed-contract objects written beside core | 0 |
| Whole core-contract inputs to the theorem | 1 |
| Entries in `StatedCrate.known` | 1 |
| Separate stored-interface entries | 1 |
| Authored proof-file mappings | 641 |

These are outer object/list counts. Nested declaration, summary, name and other collection counts have not been measured. The `Contracts` type owns a declaration `Unit` and several `IdVec` collections (contracts.rt 54–90), but their presence does not establish any retained-byte amount.

The stored AnTT interface is separate: `read_before` returns a decoded contract value alongside a `StoredInterface` containing records and a file-tail descriptor (CLI proofs.rt 765–782). The `Interfaces` map and native checking remain outside the candidate's drop. The serialized `core.contracts` file size therefore must not be presented as the heap size freed by `drop(known)`. Generated copies, other owners and allocator behavior can also affect whether a drop reduces RSS. The CLI's other variable called `known`, of type `KnownLogic`, is a different owner.

The current recipe's command construction was read alongside the pinned prior command templates: `core_contracts.command.json` SHA `bac7fa94…` and `complete_core_theorem.command.json` SHA `8710707e…`. They establish the zero/one input distinction and 335 preparation-spec versus 641 theorem-proof mappings. This note does not treat those historical records as the new candidate's execution result.

No compiler, proof, control or CI job was run for this trace. No candidate or SG source was changed. Any measured saving—or lack of saving—must come from the actual completed experiment, with the same resource-stop and sampling qualifications as before.

