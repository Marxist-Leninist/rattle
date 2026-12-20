# Core theorem composition and type-depth audit

## Result

The existing Rattle command-line workflow does **not** provide a checked merge of independently generated `--only` theorems into one complete theorem for the same core crate. Repeating selected checks remains useful for developing real proofs, but their successful receipts are not a complete-core certificate.

There is substantial checked composition machinery already in the logic. It combines complete crates, and it combines item proofs and partitions of checking work under one shared crate description. A bounded-memory implementation could build on those rules without adding an axiom. It would need a new, checked assembly path from independently produced partitions to one exact, complete core description. This audit identifies that missing path; it does not implement it or demonstrate its memory use.

The depth setting is a separate matter: contracts/theorem depth **2** with typing depth **128** is an intended monotone configuration. A theorem's depth is a **minimum ambient program limit**, not an enumeration of types nested at most twice. Provided the complete dependency, coverage, typing and linking checks succeed, such a theorem applies to the target with limit 128. No complete-core proof was run or newly accepted in this audit.

## Evidence and scope

The primary source snapshot is commit `a1fcbbde3998bcfded484ad5845cb13f01453dd1`. The compiler whose help text was inspected has SHA-256 `31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a`. The source files were read from that fixed Git object, copied to the `source/` directory in this package, and checked against per-file digests. The manifest records their identities. The binary help agrees with the inspected interface; this is not a proof that the compiler binary implements its source correctly.

This was a read-only source audit. The only compiler invocation was `--help`. No theorem, typing, verdict, regression suite or CI job was executed by this audit. Existing regression source was inspected as corroborating evidence, not reported as a newly observed test result. The source and proof inputs used by other work were not changed.

All paths below are relative to the repository root. A line number identifies the start of the relevant definition or check in the captured snapshot.

## 1. What the current interface actually supports

| Interface | Existing behavior | What it does not establish |
|---|---|---|
| `contracts ROOT` | Checks specifications and exports the contract information used by later proofs. Own contracts may be reused by a theorem. | That all implementing bodies satisfy those contracts. |
| `theorem ROOT --only PREFIX` | Proves selected functions and required dependencies; a real theorem still checks the supplied authored proof files. | Coverage of all remaining core obligations. |
| `typing THEOREM` | Checks one theorem's exact MIR, headers and static initialization at the requested limits. | The bodies omitted from that theorem, or a union of other selected theorems. |
| `verdict THEOREM...` | Links crate/layer theorems, closes imports, checks code correspondence and typing, and constructs a program verdict. | A same-crate shard merge operation. |
| `--sliced` | Exports item proofs so a later program can retain and recheck the subset it reaches. | Complete-library coverage, or a merge of independently checked copies of the same crate. |
| `--trial --only ... --no-callees` | A diagnostic mode which writes no theorem. | A reusable proof certificate. |

The captured `compiler-help.txt` states these boundaries at lines 19, 21, 23, 59, 64, 68 and 69. In the implementation, `rattle/compiler/cli/rattle/src/proofs.rt`, line 466, accepts exactly one input for `typing`; line 470 rejects any other input count. Its `read_theorems` at line 556 reads each theorem and stored interface, checks the recorded interfaces, and calls `all_layers`. The latter, in `rattle/compiler/proving/prover/src/layers.rt`, line 33, only concatenates each input's lower layers and upper layer.

The serialized `Theorem` in `rattle/compiler/proving/prover/src/theorem.rt`, line 76, carries the exact selected MIR, `left_out` items, headers, typing evidence, minimum depth, proof dependencies, sliced item metadata and layer identity. There is no same-crate shard-union operation in this path. In particular, typing does not replace this selected MIR or clear its omitted items.

## 2. Concrete barriers to simply passing selected theorems to `verdict`

### Omitted-item checks are per input

`rattle/compiler/proving/prover/src/select.rt`, line 601, implements `find_missing`. It first collects references in supplied MIR. Starting at line 614, it scans **each theorem's own** `left_out` list. A referenced omitted item produces `Error::NotProved`. It does not first form a same-crate union and remove omissions supplied by another input.

This check is not an inventory proof for every unreferenced library item. Its purpose is to give an early diagnostic for code needed by a linked program. Therefore a successful program link also cannot be read as proof of every unused core function.

### Independent selected builds reuse the same logical module identities

`Place` in `rattle/compiler/proving/prover/src/layers.rt`, line 44, identifies a logical library by crate and optional automatically assigned lower-layer number. Its `path` at line 52 and `name` at line 72 do not include a proof-partition identifier. Two independent upper-layer core theorems consequently use the same logical library identities.

This matters at the AnTT record check, rather than merely at a filename convention. Exporting checks pass on records and assume that their imported interfaces belong to one build. A final check which exports nothing validates the collected records: `rattle/compiler/antt-facade/src/check.rs`, line 450, chooses `Taken::Unlinked` for exporting steps and `Taken::LinkedBy(...)` for the final step.

`antt/crates/antt-elab/src/interface.rs`, line 450, implements that final validation. It rejects two distinct records with the same root at line 469, two steps checking the same module at line 472, missing writers at line 481, missing dependency writers at line 484, and a cyclic build dependency at line 559. Identical inherited records are deduplicated by `Records` before this check; distinct same-module shard builds are not converted into one proof by that deduplication.

The regression source `rattle/compiler/antt-facade/tests/linking.rs` has examples of rejected circular proof interfaces at line 82 and inconsistent opaque definitions at line 94. Those are existing tests, not tests rerun here. Their comments also make explicit why an intermediate exporting success cannot replace the final link.

### Duplicate definitions and imports must still be reconciled logically

The final generated program proof requires imports from earlier linked crates, exact code correspondence, pairwise distinct identifiers and agreement of rules. These checks are generated in `rattle/compiler/proving/prover/src/verdict/staged.rt`, line 314. `IdsAreApart` is defined in `rattle/logic/statements/src/Linking/Staged.antt`, line 82. Overlapping copies of dependency bodies cannot simply be counted twice.

The early ID-origin reader is not itself a same-crate duplicate detector: `rattle/compiler/cli/rattle/src/ids.rt`, line 65, distinguishes different origins of one ID, while repeated identical origins are allowed. The later logical checks are therefore material. Likewise, the layer scheduler in `layers/stacking.rt`, line 16, is a dependency ordering pass, not an independent certificate merger.

These are source-level barriers. This audit did not attempt a verdict over the existing large selected artifacts to obtain another failure receipt.

## 3. Existing logical composition is useful and substantial

The absence of a frontend merge command should not be confused with an absence of a composition theorem.

`rattle/logic/statements/src/Linking/Crates.antt` defines `CrateProofs` at line 91. It includes function proofs, additional specifications, copies, statics, weakenings, rules, laws and a rank bound. `CrateChecks`, at line 232, is built from checks which establish that the proved contents are the exact claimed contents, every required use and export is found, added specifications concern the same bodies, and the relevant static checks hold. The exact-content equality is part of `ChecksFor` at line 219. `crate_is_proved`, at line 568, then produces `CrateIsProved` from those checks.

The important distinction is between a verified local derivation which explicitly depends on callee specifications and an assembled theorem which discharges those uses under the existing rank and ownership rules. Replacing a missing body by its contract would not perform that discharge. Inherited-body handling also deliberately avoids deriving a specification only from itself; see `to_inherit` at line 195.

There are already three relevant forms of decomposition:

1. **Checks in parts.** `rattle/logic/statements/src/Linking/InParts.antt`, line 173, has `checks_in_parts`. It consumes shared checks and `UpTo (PartChecks last) last`, covering every partition of the same fixed contents/imports/exports/proofs. Its conclusion is the complete `CrateChecks` for that description. This is exhaustive logical composition, not sampling selected functions.
2. **Item exports for slicing.** `rattle/compiler/proving/prover/src/link/items.rt`, line 66, builds item code and proof records from one planned crate context. An `ItemProof` includes the full corresponding proof material and uses; see `rattle/logic/glue/src/Items.antt`, line 22. `slice_theorem`, in `link/slices.rt`, line 207, gathers items from an already checked theorem and its dependencies, constructs shared and per-part checks, and calls `crate_is_proved` at line 279.
3. **Complete crate composition.** `rattle/logic/statements/src/Linking/Programs.antt`, line 313, has `all_together`, deriving a combined `CrateIsProved` when every imported use is exported by the earlier crate context. The generated final program also requires the code, identifier and rule checks described above.

Automatic lower layers are another existing facility, but they are created within one theorem run to resolve crate-level definition dependencies. They do not give independent `--only` outputs distinct partition identities.

## 4. The exact missing assembly obligation

A sound separate-check workflow needs a final **same-crate certificate assembly check**. It should produce the same complete-core conclusion that a full theorem run would produce. There is no need to assert a new axiom: the existing `checks_in_parts` and `crate_is_proved` are suitable targets for a checked generator.

The required inputs and checks are concrete:

- One canonical source/MIR/header/contract inventory, one compiler and logic configuration, one target and depth policy, and stable identities for common opaque types, their meanings and rank-dependent proof context.
- Distinct partition module identities, while common modules are checked once and imported through their actual records. Merely renaming output files does not provide this.
- Certificates for every required body and associated obligation, including the law, ownership, rule, inherited-body, static and extra-specification material required by `CrateProofs`. Counting `.antt` files is not a semantic obligation inventory.
- A checked relation between the union of those certificates and the **complete canonical contents**, including exact body equality and correct handling of shared dependencies. No duplicated definition, uncovered required item, or unaccounted import may disappear by editing `left_out` metadata.
- Shared checks and every required part check for that one context, followed by `crate_is_proved`. Recursive body uses must be discharged by the existing rank/reach rules; separately assumed whole-crate conclusions must not justify each other.
- Typing of the assembled MIR and static initialization at the actual target limits, plus final record closure and the applicable final program-link checks. Per-shard typing alone is not a proof that the assembled headers, layouts and code agree.

This is a missing frontend/certificate-assembly path, not a claim that a new foundational composition principle is required. A practical implementation should export local body derivations under a shared specification context, then make the final checker consume the exact union through the existing logic. It must also preserve the final acyclic build-record validation; the logical validity of an individual exporting step is conditional on coherent imported interfaces.

The memory result remains unknown. `checks_in_parts` currently partitions generated checks inside a project; its existence does not establish a fixed memory bound for separate processes. The shared planning context, complete contents/proof index and final union may still be large. A future implementation needs measurements of preparation, each partition, assembly and typing, as well as a genuinely accepted final certificate. No memory saving is claimed by this review.

## 5. Why a full proof map still costs memory with `--only`

`rattle/compiler/proving/prover/src/select.rt`, line 410, gathers words from all authored invariant/proof files when `--only` is present. The accompanying comment says those files are all checked, so what they name must still be stated.

In `theorem.rt`, line 289, the prover computes that authored-word scope in addition to the requested selection. Its proof trimming is gated by `Selection::skips_proofs`, which is true only for a trial with a nonempty selection (`select.rt`, line 53). A real selected theorem does not get that diagnostic shortcut. The theorem pipeline also cites laws and parametricity at line 383 and adds the authored proof files to the project at line 407.

Consequently, preserving the complete canonical proof map while narrowing the requested function does not necessarily avoid planning and checking the context named by the rest of the map. Conversely, reducing the supplied proof map can produce a useful selected result, but it is not evidence that the removed obligations were checked.

The accounting guard in `rattle/compiler/proving/prover/src/headers/accounting.rt`, line 92, checks that every selected function has its required generated goal. The logical `CrateChecks` and later typing/link checks add stronger code/dependency obligations. A credible full-core result therefore needs the required inventory and those gates; a historical count such as 641 proof files is not enough by itself.

## 6. Minimum proof depth 2 and target typing depth 128

### The logical requirement is a lower bound

`Theorem.type_depth` is documented as the least program `max_type_depth` at `theorem.rt`, line 91. `check_theorem`, line 169, states that the theorem concerns programs with at least this depth.

The compiler emits a `type_depth` use in `rattle/compiler/proving/goals/src/uses.rt`, line 197. Its semantics in `rattle/logic/descriptions/src/Use.antt`, line 135, is:

```text
depth <= S.declarations.limits.max_type_depth
```

The generic interface is quantified over arbitrary generic arguments (`Use.antt`, line 118). `Known` in `rattle/logic/sep/src/Statements/Known.antt`, line 30, carries both a known depth and a proof that it is at most the ambient limit. `parts_within`, at line 194, proves extension for an arbitrary concrete witness and associated-part index as depth increases. `known_parts`, line 215, and generic instantiation, line 219, apply that extension.

Thus the relevant arithmetic is `2 <= 128`. This does not reduce the eventual program's depth limit to 2 or discard deep type instantiations from the theorem. Proving with less known information may make a proof harder or cause it to fail; it does not turn missing information into a successful obligation.

### Typing uses the actual target configuration

`rattle/compiler/cli/rattle/src/proofs.rt`, line 490, passes the command's actual limits to `check_typing`. `rattle/compiler/proving/prover/src/layouts.rt`, line 133, runs the typing check before recording `typed_with`. At line 260 it builds every `PartPasses` with `quote_limits(limits)`, and at line 286 constructs `TypedCrate` with those same limits.

At verdict, `find_too_deep` in `verdict.rt`, line 198, rejects an ordinary top-level theorem whose minimum exceeds the target limit. The separate typing reuse gate at line 278 requires the stored configuration to match the actual configuration exactly; otherwise the verdict generates a new typing check.

This is also the intended build arrangement: `rattle/library/core/BUILD.bazel`, line 9, sets `needs_type_depth = 2`; `rattle/bazel/proofs.bzl`, line 146, applies that override only to contracts and theorem. The attribute documentation at line 296 says the theorem holds at every larger depth and that constants/futures must fit the proof minimum.

The same default core BUILD file also enables slicing and lists four unproved-module families. Those are **separate options** and cannot be inherited into a strict complete-core claim. The depth rule is not a justification for those exclusions. A future strict run must retain its no-selection/no-exclusion requirements.

### Search exhaustion and runtime limits are different

With explicit search depth 128, proof depth 2 does not lower search effort to 2. `rattle/compiler/limits/src/effort.rt`, line 76, takes the maximum of the requested search depth and compilation depth.

Concrete exhaustion paths are conservative: `traits/src/solver/budget.rt`, line 88, marks give-up and returns `Stepped::GaveUp`; the depth subtraction at line 107 does the same. `traits/src/solver.rt`, line 530, propagates this as `Progress::GaveUp`. Default-contract expansion in `proving/descriptions/src/code.rt`, line 276, and member expansion in `proving/statements/src/terms.rt`, line 350, return `Error::AtSearchLimit`.

This is not a claim that every failed heuristic immediately rejects an entire crate. Some bounded searches stop providing facts. That is different from accepting or dropping a required proof obligation: successful source accounting, AnTT checking, dependency closure, typing and linking remain required. A timeout, memory stop, unknown result or nonzero checker exit supplies no theorem acceptance.

Finally, the contracts allow aborts at the **actual program's** resource limits; `cli/rattle/src/proofs.rt`, line 612, explicitly warns that lowering those limits weakens a verdict. Keeping target typing/verdict depth 128 preserves that target configuration. Minimum proof depth 2 does not prove unlimited memory, stack or scheduler behavior, nor the correctness or termination of foreign code.

## Recommended next step

Keep the accepted selected core proofs as precise, separately scoped results. Use the matched compiler memory experiment to decide whether the unchanged complete theorem pipeline can be made to fit. If partitioning becomes necessary, implement a shared-context certificate generator and final same-crate assembly check against the existing logical combinators, with an exact obligation inventory and final typing. Until that final certificate is accepted, describe the work as selected proofs and composition infrastructure, not complete core or whole-native verification.
