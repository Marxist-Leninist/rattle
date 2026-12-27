# Bounded native GEMM optimization

The fixed loop admitted **native_256** on the recorded NVIDIA GeForce GTX 1650. Forward GEMM now uses one native arithmetic launch; both input gradients use two more. The previous adapter performs per-column matrix-vector launches plus packing and transposes. The new implementation uses logical transpose addresses and no numerical scratch allocations.

This is an experimental FP32 operator release. It preserves the earlier releases, production selectors and active trainers. The callable forward-only interface is documented in [USAGE.md](USAGE.md); default construction checks the saved qualification and replays the fixed selection decision.

## One combined matched ranking

| Rank | Implementation | Combined index (higher is faster) |
| --- | --- | --- |
| 1 | PyTorch | 100.000000 |
| 2 | Admitted native Rattle (256 threads) | 84.541780 |
| 3 | Original Rattle composition | 1.438069 |

The admitted native path is 58.788 times faster than the old composition under this protocol. PyTorch remains fastest; the admitted path takes 1.1828 times its geometric-mean operator latency. These ratios describe the saved paired measurements, not a confidence bound.

PyTorch is normalized to 100. The six equally weighted cells are the three original shapes, each measured as forward-only and forward plus both input gradients. Every cell uses the geometric mean across three seeds of the per-seed median of seven paired trials. Each trial averages ten complete operator calls; paired ordering rotates and reverses as declared in the frozen protocol. All methods use preallocated outputs. Baseline packing, transposes, Python launch/check costs and final synchronization are included. Construction, input transfers and reference checking are excluded.

The index ranks this fixed operator workload. It does not establish an optimizer-step, full Transformer, Dory Q4 or whole-application speedup.

### Exact cells and spread

| B,M,K,N | Operation | PyTorch ms | Original Rattle ms | Admitted Rattle ms |
| --- | --- | --- | --- | --- |
| [2, 8, 16, 16] | forward | 0.054918 | 2.886215 | 0.065197 |
| [2, 8, 16, 16] | forward_and_gradients | 0.110899 | 7.165905 | 0.124516 |
| [2, 16, 32, 24] | forward | 0.038685 | 2.862812 | 0.047065 |
| [2, 16, 32, 24] | forward_and_gradients | 0.090937 | 9.793544 | 0.101521 |
| [1, 32, 64, 32] | forward | 0.037797 | 1.803129 | 0.049611 |
| [1, 32, 64, 32] | forward_and_gradients | 0.088378 | 7.739088 | 0.101864 |

The full trials and per-seed median absolute deviation, minimum and maximum are retained in `native/gpu_report.json` and `native/selection.json`. A 1% decision boundary can be sensitive to timing variation; this release applies the declared rule to the saved medians and does not claim statistical certainty beyond those observations. No best-of-trials result is used.

### Original-family comparison retained separately

| Implementation | Fresh three-shape forward + both gradients index |
| --- | --- |
| PyTorch | 100.000000 |
| Admitted native Rattle (256 threads) | 88.457926 |
| Original Rattle composition | 1.179518 |

The historical PyTorch100/Rattle2.5501716215073826 row remains in `history/original_gemm_gpu_result.json`. That older run used one seed, five trials and PyTorch output allocation. The fresh three-shape family above uses three seeds, seven trials and common preallocation. It is a labeled matched remeasurement. The six-cell index is not directly compared to the historical 2.55 number.

### Forward-only integration evidence

| Implementation | Three-shape forward-only operator index |
| --- | --- |
| PyTorch | 100.000000 |
| Admitted native Rattle (256 threads) | 80.799006 |
| Original Rattle composition | 1.753296 |

This subset measures the callable FP32 forward operator. It is available for integration review, but the measured shapes, value domain and data type do not establish a Dory Q4 or whole-application inference improvement.

## Fixed admit/reject ledger

| Proposal | Decision | Incumbent comparison | Geometric speedup | Worst cell time ratio |
| --- | --- | --- | --- | --- |
| native_128 | admit | old_rattle | 56.976649 | 0.026751 |
| native_256 | admit | native_128 | 1.031798 | 1.028505 |

Both proposals have the same native sequential FP32 FMA arithmetic, with block widths 128 and 256. The loop considers 128 against the original Rattle composition, then 256 against the current incumbent. A proposal needs complete correctness and strict prelaunch evidence, geometric speedup of at least 1.01, and no cell time ratio above 1.05. The regression guard uses the same cell summary statistic as the combined index. No tolerances, workloads or thresholds were changed after measurement.

The proposal, protocol, qualification runner and selector are reusable source files. They do not perform an open-ended autonomous search, alter the current source or choose a fallback implementation. The selector rejects incomplete reports and binds the decision to exact source, proof and emitted binary hashes.

## Numerical and replay evidence

The physical report contains 108 core rows covering forward, dA and dB; 24 asymmetric transpose rows; and 6 same-address changed-input replay rows. Core rows compare each Rattle method with both FP64 host references and PyTorch autograd. The admitted candidate's largest recorded core absolute error against FP64 is 1.58340793e-05; its largest recorded relative L2 error is 2.29928163e-07. The unchanged tolerances are atol=rtol=0.0003.

The cases include batches above one, genuinely rectangular shapes, all four transpose combinations, dimension 1 and 128 boundaries, a batch 8 128×128×128 case, the absolute input bound 16, exact cancellation and zero-input cases. These finite tests supplement the geometry proof; they do not exhaust all finite FP32 inputs in the domain.

Each replay reuses the same six captured allocation addresses, changes A, B and dC, and fills output buffers with NaNs. No-write/poison, stale-output and wrong-sign controls must be rejected. Input immutability, allocation canaries, GPU cleanup and no-PyTorch-arithmetic checks passed. Device observations found no competing compute process at the recorded checkpoints. These observations cannot rule out every unobserved source of timing noise.

## Proof and binary trust boundary

| Evidence layer | What the retained evidence establishes | Limit |
| --- | --- | --- |
| Strict Rattle build | Seven strict stages, scalar admission/index/grid contracts and bounded text emission; no added global axioms or unproved/fallback build option | Foreign ABI/pointer/slice preconditions and the compiler/backend/linker remain trusted |
| Emitted-byte identity | The strict emitter's two complete cubins exactly match the pinned offline assembly images | Equality does not prove NVIDIA floating-point semantics |
| Independent PTX address audit | 48 negated obligations UNSAT and 14 planted mutants SAT across both proposals, including operand layout, transpose, batch stride and bounds | Does not prove ptxas lowering, SASS or FP execution |
| Versioned structural checker | Nine strict build stages, two exact-image native verdicts of zero, 78 preserved corpus verdicts, 375 original faults and 26 new faults rejected, plus 16 positive controls | This is a structural checker, not a complete SASS semantic refinement theorem |
| Physical qualification | Finite numerical, replay, canary and paired timing checks on the recorded device/software | Does not prove all NVIDIA devices, inputs or complete models |

The compiler's emitted axioms manifest explicitly states that no theorem covers the executable, and that its backend, linker, libc and other image code are trusted. This release keeps that statement and does not relabel bounded contracts as a universal NVIDIA hardware proof.

Offline ptxas supplied the instruction templates. The strict Rattle emitter wrote the final text into zero-text ELF scaffolds, and the launch adapter loads those pinned emitted bytes. No PyTorch, cuBLAS or CPU numerical arithmetic substitutes for the Rattle arm.

The checker extension was implemented in this experiment's isolated source directory using the pinned upstream checker and the owner's exact-image disassembly. It adds six narrow signatures across SEL, IADD3, ISETP.OR, LOP3.LUT and two constant-offset I2F.U32.RP forms, bringing the table from 118 to 124 forms. Existing form identifiers, layouts and free-field masks are unchanged. The release retains upstream and changed source, strict build receipts, control receipts and all exact hashes. This locally implemented extension is separate from the independent PTX address audit. Rebuilding the checker requires the separately pinned Rattle compiler and its recorded source dependencies; the release contains their identity manifest rather than an entire compiler checkout.

## Exact supported domain

The API admits contiguous FP32 tensors on sm75 with B in 1..8 and logical M,K,N in 1..128. Input values must be finite with absolute value at most 16. There is no broadcasting, output aliasing or automatic conversion. `validate_values()` checks the value precondition outside timed execution; callers changing inputs must preserve or recheck it. Geometry, allocation identity, capacity, ownership and disjoint output ranges are rechecked for every launch. See [USAGE.md](USAGE.md) for the forward-only and backward interfaces.

The measured environment is NVIDIA GeForce GTX 1650, compute capability [7, 5], driver 595.91.07, PyTorch 2.14.1+cu132, CUDA runtime 13.2, Python 3.12.16. The offline assembler/disassembler were CUDA 13.2.86; their hashes and versions are retained.

## Failure history retained

The first assembly attempt failed before any GPU context because a local `%tid` register shadowed the PTX `%tid.x` builtin. Attempt 2 renames that local register; the two declared algorithms are unchanged. The failure and corrected source/assembly receipts are included.

The original structural checker returned code 705 on both emitted images because 22 words per image used five instruction families outside its existing signatures. The failed verdicts and independent word-level audit are retained. GPU execution was withheld until the isolated six-signature extension completed its strict build and controls and supplied successful exact-image verdicts. No existing checker verdict was bypassed or changed to unconditional success.

An independent review showed that selector v0 accepted ten malformed synthetic reports. That source, the review patch and reproduction receipt remain in the release. The replacement passed 37 rejection controls before any GPU admission. No physical run used selector v0.

## Coordination, cost and publication

The completed strict build has cooperative build identity `f8b1afc8e5976fd118d320851179727b922bacfbb1122b095f6959fc7476cbc2`; all five declared output artifacts were independently pinned by the build coordinator. The GPU execution has a separate durable job receipt. No active trainer, production selector, new rental or instance lifecycle operation was involved. The existing-device lease was released after the run.

The separate checker build has cooperative identity `6f0a6e916f33f3e4c262715bcfbb0ebd70f7a958a246873256ea7f95f4d5816d`; its five declared outputs were also pinned by the build coordinator. Identical work was not redispatched under a new identity.

The recorded explicit transfer payload is 828172 bytes. The observed transfer rate is $2.666667/TB, below the existing $25/TB ceiling. At the recorded rate the explicit-payload estimate is $0.000002009. The receipt estimates payload cost only; SSH/control traffic and provider rounding are unmeasured, so it is not an invoice.

`benchmark_evidence.json` contains read-only SG normalization of the three primary ranking rows and its claim limits. Normalization is not a correctness proof. `verify_release.py` verifies the full manifest and recomputes the saved admission decision without GPU work. `publish_release.py` publishes the experiment subtree and its README entry using atomic compare-and-swap refs, preserving concurrent repository work. Publication receipts are kept separately from the immutable release.
