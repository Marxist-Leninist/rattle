# Rattle open questions: first experimental implementation set (2026-12-23)

This is an opt-in research integration branch. It incorporates five independently tested prototypes without modifying the default compiler or claiming a complete proof of any new target or system. The branch integrates the exact topic-directory Git trees, not merely links to unfinished proposals.

| Open question | First implemented slice | Remaining compiler/proof work |
| --- | --- | --- |
| Unified effects | [Typed effect row lowering and checker](../contracts-effects-resources-20261223) | Integrate grammar, effect subsumption and inference with the existing verified frontend; show lowering preserves semantics. |
| Legible contracts | [Named readable clauses and examples](../contracts-effects-resources-20261223) | Human-readable diagnostics, migration lint and user study; preserve existing AnTT semantics via translation proof. |
| Stack and heap abort-freedom | [Compositional resource admission and executable budget controls](../contracts-effects-resources-20261223) | Connect actual stack layout, allocation sizes, alignment, recursion and backend optimization to resource proofs; fail closed on unknown bounds. |
| Liveness and constant time | [Bounded progress and abstract trace noninterference checks](../liveness-ffi) | Fairness-parametric temporal logic, relational semantics, observable trace refinement through compiler and a hardware timing model. |
| Proved FFI | [Restricted pure provider composition and negative identity checks](../liveness-ffi) | Link machine-code refinement theorem across languages, ABI/ownership/aliasing and foreign effects; no trust in declared contract alone. |
| Freestanding kernel | [Actual x86-64 entry stub and ELF admission](../freestanding-targets) | ISA and hardware semantics for interrupts, privilege, paging, MMIO, failure and assembly; no kernel-boot theorem yet. |
| More targets | [Target-qualified proof artifact identities, x86/AArch64 profiles](../freestanding-targets) | Architecture-specific backend semantics, calling conventions and loader/OS theorems; shared portable-library contracts refined per target. |
| Distributed verification | [Loss/duplicate/reorder/restart model and composition](../distributed-verification) | Parameterized inductive invariants, inductive system composition over unbounded sessions, fairness assumptions and network serialization refinement. |
| Incremental adoption | [Bounded process bridge for Rust/JS/JVM/.NET](../ecosystem-toolchain) | Establish direct ABI and build-graph integration, verify caller/bridge and compiler artifacts end to end. |
| Toolchain and packages | [Offline exact-version DAG lock and hash-checked build planning](../ecosystem-toolchain) | Standard package schema, signed proof/build artifacts, reproducible dependency resolution, trust and registry policy; no live registry. |

## Tested evidence

- Effects/resource: 23 regression tests; 300 independent resource-trace models; budget and duplicate-manifest negative CLI controls.
- Liveness/FFI: 1,485 states, 2,592 progress transitions, 768 paired abstract traces, 16,384 restricted provider input pairs; adverse controls, C syntax check.
- Freestanding: genuine assembled/linked x86 entry shim; 33 negative controls, 21,760 arithmetic cases, four target identity groups. AArch64 structural fixture only.
- Distributed: 4,082 states, 64,153 transitions (reachability and induction checks); two-session product 2,116 states and 33,580 transitions; duplicate effects, forged ACKs and lost durable state rejected.
- Ecosystem: 26 checks including actual Node → Python bridge → native process; no native Rattle build or non-JS client compilation yet.

These are bounded test or model-checking results. Four local Rattle contract fixtures have now passed native theorem AND typing checks (8 successful phases) against hash-pinned compiler, core and logic inputs. See [native-proof-receipt.json](native-proof-receipt.json) for scope and artifact digests. No general proof, real timing claim, verified foreign executable, physical kernel boot, or registry deployment is asserted.

## Pinned origins
- `rattle/experiments/liveness-ffi`: topic commit `786304fb68f3c5dfc38ebd648894d046edd9da82`, directory tree `977853aa508a39df922cf3769fdf55b4beb34b5c`.
- `rattle/experiments/distributed-verification`: topic commit `df3c6d8dcb8a1260ff7c8bb00009b4244c1ea7fa`, directory tree `10e101969d988cb522e327636756b026882a5493`.
- `rattle/experiments/freestanding-targets`: topic commit `e85ff55ceeabf6fba731439e0ffb5ad3c9ac1d04`, directory tree `3c21e375210543a3f8d22f9dd8a04640006773cf`.
- `rattle/experiments/contracts-effects-resources-20261223`: topic commit `4e0cdd7fe9549eb80f3ee3eac2bc590a9936cf39`, directory tree `a92e6fd4064c7b5459cd2db94e0804fd3654bc8c`.
- `rattle/experiments/ecosystem-toolchain`: topic commit `340891380d0d492adf74af4906ec8327a6936492`, directory tree `a09925b4c5cce0acac85421f850f11b1d5b9e465`.

## Integration policy
Keep the default branch unchanged until the exact compiler/source/logic/core inputs, proof outputs, negative controls and relevant native entry points have been checked. Distinguish theorem/typing, native functional behavior, target admission, timing-model assumptions and executable verification. Next extend the checked local contracts into compiler transformations, effect inference, resource semantics and target-specific executable claims before proposing broader language changes.
