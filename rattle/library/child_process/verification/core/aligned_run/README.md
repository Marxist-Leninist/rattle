# Checked safety and totality of the actual aligned-run caller

The actual core function `slice::disjoint::unproved::aligned_run` passed a
selected Rattle/AnTT theorem and its subsequent typing check. The proof checks
the real caller, its required callees, and the mandatory core type/ownership
laws. A separate fresh-contracts control that multiplies its returned count by
four was rejected at the intended multiplication-overflow obligation.

This result joins the previously checked GCD and pointer-alignment facts to
the caller's actual slice ownership. It adds no input requirement, axiom,
unproved-module exclusion, `--trial`, or `--no-callees` option.

## What is established

`aligned_run` inherits `#![total]` from `rattle/library/core/src/lib.rt`; its
module chain has no partial override. Under the Rattle source model, its
existing contract therefore requires safe ownership use, no panic, and
termination when no thread is starved. The accepted theorem checks those
obligations, including the guarded divisions, subtraction, additions and
multiplications. Ordinary model rules still permit an abort when a generic
type exceeds the target's layout/type limits. This is the documented totality
meaning in `rattle/docs/GUIDE.md`, rather than a proof of a real scheduler or
unrestricted machine execution.

The function has **no explicit functional `ensures` clause for its
`Option<Run>` result**. This result does not give callers a new postcondition
describing the returned interval, its maximality, or its byte balance. The
arithmetic module separately contains checked universal lemmas about those
formulas; such lemmas are not automatically a functional contract for the
function's return value.

The unsafe outer `align_to` and `align_to_mut` functions remain unproved. Their
existing source comment saying that these conversions have no contract remains
appropriate. Validity of values of the new element type, aliasing/lifetime
conversion, and a usable functional contract for those public wrappers are
further work.

## Small source change and the missing ownership fact

The caller now retains the old and new element sizes in locals. Its zero-size
guards, start-versus-length guard, GCD-based divisions, and returned formulas
retain their original meaning and order. A new private total helper
`element_size` calls the same sizing intrinsic as `size_of::<T>()` and exposes
the existing slice-storage bound in an ordinary postcondition:

```rattle
#[inline]
#[total]
fn element_size<'a, T>(elements: &'a [T]) -> usize
    ensures {
        (2 * result < 2 ^ usize_bits)
        × (length elements.now * result < 2 ^ usize_bits / 2)
    }
    ensures* { specs.fact (result ≡ specs.size_of T-name) }
{
    crate::intrinsics::size_of::<T>()
}
```

`AlignedLayout.antt` proves this actual helper body. It learns `IsSlice` from
the owned shared slice without consuming the caller's ownership, uses
`decoded_length` to connect the modeled length to the real slice count, and
uses the layout intrinsic's genuine size identity. The byte bound is an
existing consequence of valid slice ownership, not an extra precondition or
runtime assertion. `AlignedOwnership.antt` records the corresponding general
ownership-to-arithmetic lemmas.

For the remaining arithmetic, write `a = size(T)`, `b = size(U)`, `n = len`,
`s = start`, `d = gcd(b, a)`, `o = b/d`, `t = a/d`, and
`k = (n-s)/o`. The guards give positive `a` and `b` and `s <= n`.
`AlignedArithmetic.antt` supplies the nonzero GCD/quotient facts. The ordinary
division bound gives `k*o <= n-s`, so `s + k*o <= n`. For the count, `k <= n`
and `t <= a` give

```text
k*t <= n*a < address_space/2 < address_space.
```

The essential last bound comes from the real slice ownership through
`element_size`. Before that connection was added, the checker reported the
actual caller's `overflow_mul-result-2` obligation. Exact-divisibility lemmas
also establish the mathematical byte-balance formula and end-boundary cases.
The proof is universal in the model variables; it is not a collection of
finite arithmetic fixtures.

## Observed checks

| Required gate | Observed result | Elapsed time | Peak child RSS |
| --- | --- | ---: | ---: |
| Actual selected caller theorem | Accepted | 70.236 s | 3,367,591,936 bytes |
| Typing of that theorem | Accepted | 2.829 s | 734,552,064 bytes |
| Count-times-four control, after fresh preparation | Intended proof refusal | 68.637 s | 3,367,256,064 bytes |

The combined validation index is **3 of 3 required gates**. For the controlled
comparison, the original caller ranks first by satisfaction of the required
safety obligations; the count-times-four variant ranks second and is rejected.
This is a named gate index, not a percentage of core semantics, compiler
correctness, or whole-system proof coverage. Those percentages are unavailable
and represented as `null` in `summary.json`.

The positive run used the exact successful interface/contracts phases from an
earlier attempt on the same source. The interface took 1.252 s and contracts
took 73.787 s. That earlier attempt's theorem had failed; its theorem result
and theorem cache were not reused. The final positive run checked a fresh
theorem cache using 51 explicit proof-map entries and 54 required exports.

The negative control changes only

```rattle
count: blocks * new_per_block,
```

to

```rattle
count: blocks * new_per_block * 4,
```

in both source aliases. It preserves the helper, guards and proof map. Fresh
interface and contracts steps pass. The theorem then returns the normal
compiler failure code with exactly one function error and exactly
`overflow_mul-result-3`: the additional multiplication must remain below the
target address space. It does not stop for memory, disk, timeout or input
binding. Typing is not attempted for this rejected theorem.

An arithmetic witness explains the failure: write the address space as
`A = 2^usize_bits`. With unit element sizes, `start = 0`, and `len = A/4`,
the slice byte bound `len < A/2` holds but the mutated count equals `A`.
On the current x86_64 target, `A = 2^64`. This is an explanatory
numeric witness; the recorded negative evidence is the checker's refusal of
the safety obligation, not a separately checked theorem of its negation.

## Incremental canonical patch

Apply only [`core-aligned-run.patch`](core-aligned-run.patch) to the separate
core review baseline `98d5678c7102772f50455a6fce5116865a45cbd4`.
[`canonical-changes.json`](canonical-changes.json) records the exact before and
after hashes of its six files:

| File | Change |
| --- | --- |
| `third_party/rust/core/src/slice/disjoint/unproved.rt` | Retained sizes and the proved private size helper |
| `core/proofs/Sequences/AlignedArithmetic.antt` | Checked arithmetic lemmas and caller tactic |
| `core/proofs/Sequences/AlignedOwnership.antt` | Checked slice/layout transfer lemmas |
| `core/proofs/Sequences/AlignedLayout.antt` | Checked `element_size` body proof |
| `core/proofs/Sequences.antt` | Registers the three modules |
| `core/proofs/Lib.antt` | Exports the caller tactic and `element_size-by_hand` proof |

The paths above are under `rattle/library`. The active core source is a
tracked symlink to the canonical third-party source. The patch preserves the
baseline's existing GCD, hidden-address and alignment changes and all existing
hidden proof exports. Textual `git apply --check` passed against baseline
files independently compared to the recorded Git objects.

The source body and the three new leaf proof files are byte-identical to the
accepted selected result. **The full canonical proof map with these root
exports has not been replayed.** Installing this patch is not a claim that all
of core has passed, and separately accepted selected results are not a
complete-core certificate.

## Portable reproduction

The `reproduction/` directory preserves the exact v5 verifier, map and selected
proof files. Its `changed_sources/` payload reconstructs the accepted hydrated
source from the original verified input bundle. The bundle must provide
`source/`, `checked_logic/`, `toolchain/compiler`, and
`verification/rattle_lifecycle/verify.py`. Use the successful original
fresh-core dependency receipt bound to those inputs. Do not rewrite receipt
paths or serialized artifacts to make a different input appear identical.

The resource supervisor is supplied byte-for-byte as
`reproduction/resource_supervisor.py`. Python 3 and the pinned compiler are
sufficient; these commands download or install nothing. Choose new work
directories, retain the positive source/records while assessing the control,
and allow at least 4 GiB free space for a fresh positive run. Running both
positive and negative pipelines without intermediate verified compaction
needs additional space for the second preparation/cache.

```bash
aligned_inputs=/absolute/path/to/inputs
aligned_logic_receipt=/absolute/path/to/fresh-core-dependency-receipt.json
aligned_work=/absolute/path/to/new/aligned-run-work
mkdir -p "$aligned_work"

python3 -B reproduction/stage_source.py \
  --original-source "$aligned_inputs/source" \
  --output "$aligned_work/source" \
  --receipt "$aligned_work/staging.json"

python3 -B reproduction/verify.py \
  --input-bundle "$aligned_inputs" \
  --source-root "$aligned_work/source" \
  --resource-helper reproduction/resource_supervisor.py \
  --logic-receipt "$aligned_logic_receipt" \
  --work-dir "$aligned_work/positive"

python3 -B reproduction/verify_negative.py \
  --positive-receipt "$aligned_work/positive/receipt.json" \
  --positive-source "$aligned_work/source" \
  --input-bundle "$aligned_inputs" \
  --resource-helper reproduction/resource_supervisor.py \
  --logic-receipt "$aligned_logic_receipt" \
  --work-dir "$aligned_work/negative" \
  --output "$aligned_work/negative.assessment.json"
```

The positive pipeline runs fresh interface preparation at depth 128, contracts
at depth 2, the selected theorem at depth 2, and typing at depth 128. Search
depth is 128 and compiler threads are fixed at one. These are the existing
generic minimum-depth theorem rules; lowering the contract/theorem minimum
does not silently turn the typing step into a depth-2 check.

The verifier applies an 8 GiB virtual-address limit, a sampled 4 GiB compiler
RSS threshold, 1 GiB host-memory and filesystem-free floors, and a 4 GiB
initial available-memory gate. Sampling is every 0.05 s. RSS supervision is
software sampling, not a hard RSS cap or a complete bound on arbitrary process
trees. The reviewed parent-death mechanism covers the direct worker/compiler
chain. Each step's default timeout is 480 s. Resource failures cannot count as
accepted proofs or as successful semantic negative controls.

For a proof-map-only iteration, `--prepared-receipt` may reuse only successful
interface/contracts phases on exactly the same source. The runner validates
the exact original commands, final metrics, logs, tools, source/logic inputs
and six artifact hashes. It places only those six regular files into a new
clean prefix, using hardlinks on the same filesystem, and checks its exact
membership and bytes before and after. No sibling contracts cache or failed
theorem is imported. Fresh preparation also passes only that clean prefix to
the theorem step.

The new negative convenience launcher was not used for an additional compiler
run during packaging. The recorded real control used the same frozen verifier
and equivalent isolated mutation metadata. Its standalone assessor was run
against the actual receipts and both complete core source fingerprints. The
portable source payload was checked by full-tree hash reconstruction against
the accepted source. `portability-check.json` distinguishes these packaging
checks from proof execution.

## Evidence preservation and scope

`summary.json` contains the exact raw-receipt, compiler, source, proof-map,
theorem and typing hashes and measurements. Private records retain the full
commands, logs, source snapshots, observations and receipts. The complete
accepted theorem and typing objects are preserved separately in
`accepted-artifacts.tar.gz`, with a full-member readback receipt. Completed
preparation artifacts and generated caches were likewise compressed and every
member compared with its original hash before their task-owned uncompressed
duplicates were removed. No shared input or successful source was removed.

The patch files and candidate/stage statuses inside `reproduction/` are frozen
historical checker inputs. In particular, `reproduction/aligned-run.patch` is
an earlier source draft; it is not the final incremental canonical patch.
The supplied manifest/payload and explicit selected proof map define the
reproduced snapshot. The accepted arithmetic file also retains its historical
draft-status comment to preserve exact checked bytes; the completed receipt
supersedes that comment. The canonical patch installs the final checked leaf
modules, while the selected reproduction map overrides the older canonical
draft copies in the historical source snapshot.

The first two attempts exposed proof-authoring issues and then the missing
count-storage bound. Later attempts identified the helper's explicit sizing
proof and its generated lifetime field. Their diagnostics and receipts remain
preserved and are not counted as successes. The accepted result uses the
corrected actual helper proof, not a guessed goal name or weakened statement.

Trust remains in the compiler/checker implementation, supplied checked logic,
Rattle source semantics, and the execution environment. Hashes identify
observed bytes; they do not prove mathematical soundness or authenticated
immutable execution. This result establishes no full-core, compiler-wide,
native-code, libc, kernel, scheduler, or whole-system theorem, and includes no
new deployed executable or native build.
