# Ordinary build acceptance and the new owner release

This is a read-only source audit at repository commit
`4dc633f9d4988f1ef8232f0f9603259134395325`. No compiler build, proof, control,
or source edit was performed by this reviewer.

The proposed new compiler body inserts `drop(known)` after the last
`Gathering::add` use of the decoded contracts, and removes only `known`
from the later `mem::forget` tuple. The future build must accept the actual
modified body; source inspection alone does not establish that acceptance.

## What the ordinary compilation path checks

The ordinary `bodies` path does reach the Rattle borrow checker:

- `rattle/compiler/cli/rattle/src/bodies.rt`, line 35, calls
  `Session::bodies_and_interfaces`.
- `rattle/compiler/driver/src/bodies.rt`, line 35, calls `check_layouts`.
- `rattle/compiler/driver/src/outputs.rt`, lines 180–190, runs `check_mir`;
  lines 298–311 propagate MIR and reported failures.
- `rattle/compiler/driver/src/passes/demands.rt`, line 379, and
  `passes/stages/early.rt`, line 90, invoke `check_typed` before lowering.
- `rattle/compiler/driver/src/passes.rt`, line 596, calls `check_borrows`.
  In `passes/borrows.rt`, lines 45–54, the ordinary admitted-borrow and
  promised-lifetime checks return their failures.

Thus a successful fresh build is evidence that the changed source passed
the ordinary compiler checks, including its borrow checking. It should not
be described as an AnTT theorem about the changed compiler or about the
implementation of the borrow checker itself.

`rattle/compiler/proving/prover/src/generated.rt`, lines 441–479, has a
separate `solve_all` route through `borrowck::solve_item`, used in proof
preparation. Its existence does not imply that ordinary compilation skips
borrow checking.

## Limits of the build result

`rattle/compiler/cli/rattle/src/build.rt`, line 4, explicitly distinguishes
ordinary program construction from proof checking. A successful ordinary
build supplies no standalone proof of the new destructor call's contracts,
its panic behavior, the compiler's semantic correctness, or the native
image. The planned fresh positive and negative proof workloads exercise
the resulting compiler; their receipts must record their actual outcomes.
They are not a theorem about all future executions of the compiler.

This distinction does not block the authorized bounded engineering
experiment. It constrains how any eventual successful build is reported.

## Exact primary source digests

| Repository-relative source | SHA-256 |
| --- | --- |
| `rattle/compiler/cli/rattle/src/bodies.rt` | `9e187440ff1ecfd3cb82b602ae52f363372f405875950bcb483952d336354c7b` |
| `rattle/compiler/cli/rattle/src/build.rt` | `11a1700953b7989041bb7bfc6899ad088cb5c7d8182f89c139c3050c9a64658b` |
| `rattle/compiler/driver/src/bodies.rt` | `18af23a1b237f3af79f162873b3f1c0a326ece12f86b65dc706f6e05f241d608` |
| `rattle/compiler/driver/src/outputs.rt` | `8a3105c6db08620aa07dece4e54dbf8419f0d8eaf9b368c988a14a0950fd380f` |
| `rattle/compiler/driver/src/passes.rt` | `cbdd2317ef83b668995b041ee2b38a21baf9008320ad9e5fb788371f1c822f56` |
| `rattle/compiler/driver/src/passes/borrows.rt` | `80e5c3f1469d0a2e5cb88c59be8bc1fdbb4a0a72b2b2f2d39ebe27113c6d1463` |
| `rattle/compiler/driver/src/passes/demands.rt` | `1e1f671335fc89a3bdf08a6cd6fc863b5cbe5cb6127ce1acdd9c8e2093563b93` |
| `rattle/compiler/driver/src/passes/stages/early.rt` | `3e072e9fc28aa706a1a88343c47e8951cebc72fa4ef097812e5aacd504566991` |
| `rattle/compiler/proving/prover/src/generated.rt` | `88d1f49bff833d9f68796841def29e018907801732d5dfbc471bc5622b15d7db` |

The digests identify the inspected bytes. They are not a mathematical
soundness argument or an independent authentication of execution.
