#!/usr/bin/env python3
"""Render measured receipts without running GPU work or changing selection."""
from pathlib import Path
import hashlib
import json

ROOT=Path(__file__).resolve().parent
P=ROOT/'attempt2'


def read(path):return json.loads(path.read_text())


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(str,row))+' |' for row in rows])


def main():
    s=read(P/'selection.json');g=read(P/'gpu_report.json');protocol=read(P/'optimization_protocol.json')
    assert s['qualified'] is True and g['passed'] is True
    assert s['gpu_report_sha256']==hashlib.sha256((P/'gpu_report.json').read_bytes()).hexdigest()
    method=s['selected_method'];device=g['device']
    labels={'pytorch':'PyTorch','old_rattle':'Original Rattle composition',method:f'Admitted native Rattle ({s["selected_threads"]} threads)'}
    ranking=table(['Rank','Implementation','Combined index (higher is faster)'],[(i,labels[r['implementation']],f"{r['score']:.6f}") for i,r in enumerate(s['combined_six_cell_ranking'],1)])
    original=table(['Implementation','Fresh three-shape forward + both gradients index'],[(labels[r['implementation']],f"{r['score']:.6f}") for r in s['matched_forward_and_gradients_ranking']])
    forward=table(['Implementation','Three-shape forward-only operator index'],[(labels[r['implementation']],f"{r['score']:.6f}") for r in s['forward_operator_ranking']])
    scores={r['implementation']:r['score'] for r in s['combined_six_cell_ranking']}
    cells=table(['B,M,K,N','Operation','PyTorch ms','Original Rattle ms','Admitted Rattle ms'],[(str(c['shape']),c['mode'],*[f"{c['cell_ms'][m]:.6f}" for m in ['pytorch','old_rattle',method]]) for c in s['cells'].values()])
    decisions=table(['Proposal','Decision','Incumbent comparison','Geometric speedup','Worst cell time ratio'],[(r['proposal'],r['decision'],r['incumbent_before'],f"{r.get('geometric_speedup_over_incumbent',float('nan')):.6f}",f"{r.get('worst_cell_time_ratio',float('nan')):.6f}") for r in s['ledger']])
    core=[c for c in g['cases'] if c['method']==method]
    max_abs=max(v['max_abs'] for c in core for v in c['vs_fp64'].values())
    max_l2=max(v['relative_l2'] for c in core for v in c['vs_fp64'].values())
    transfer=read(ROOT/'transfer_receipt.json')
    text=f'''# Bounded native GEMM optimization

The fixed loop admitted **{method}** on the recorded {device['name']}. Forward GEMM now uses one native arithmetic launch; both input gradients use two more. The previous adapter performs per-column matrix-vector launches plus packing and transposes. The new implementation uses logical transpose addresses and no numerical scratch allocations.

This is an experimental FP32 operator release. It preserves the earlier releases, production selectors and active trainers. The callable forward-only interface is documented in [USAGE.md](USAGE.md); default construction checks the saved qualification and replays the fixed selection decision.

## One combined matched ranking

{ranking}

The admitted native path is {scores[method]/scores['old_rattle']:.3f} times faster than the old composition under this protocol. PyTorch remains fastest; the admitted path takes {100/scores[method]:.4f} times its geometric-mean operator latency. These ratios describe the saved paired measurements, not a confidence bound.

PyTorch is normalized to 100. The six equally weighted cells are the three original shapes, each measured as forward-only and forward plus both input gradients. Every cell uses the geometric mean across three seeds of the per-seed median of seven paired trials. Each trial averages ten complete operator calls; paired ordering rotates and reverses as declared in the frozen protocol. All methods use preallocated outputs. Baseline packing, transposes, Python launch/check costs and final synchronization are included. Construction, input transfers and reference checking are excluded.

The index ranks this fixed operator workload. It does not establish an optimizer-step, full Transformer, Dory Q4 or whole-application speedup.

### Exact cells and spread

{cells}

The full trials and per-seed median absolute deviation, minimum and maximum are retained in `native/gpu_report.json` and `native/selection.json`. A 1% decision boundary can be sensitive to timing variation; this release applies the declared rule to the saved medians and does not claim statistical certainty beyond those observations. No best-of-trials result is used.

### Original-family comparison retained separately

{original}

The historical PyTorch100/Rattle2.5501716215073826 row remains in `history/original_gemm_gpu_result.json`. That older run used one seed, five trials and PyTorch output allocation. The fresh three-shape family above uses three seeds, seven trials and common preallocation. It is a labeled matched remeasurement. The six-cell index is not directly compared to the historical 2.55 number.

### Forward-only integration evidence

{forward}

This subset measures the callable FP32 forward operator. It is available for integration review, but the measured shapes, value domain and data type do not establish a Dory Q4 or whole-application inference improvement.

## Fixed admit/reject ledger

{decisions}

Both proposals have the same native sequential FP32 FMA arithmetic, with block widths 128 and 256. The loop considers 128 against the original Rattle composition, then 256 against the current incumbent. A proposal needs complete correctness and strict prelaunch evidence, geometric speedup of at least 1.01, and no cell time ratio above 1.05. The regression guard uses the same cell summary statistic as the combined index. No tolerances, workloads or thresholds were changed after measurement.

The proposal, protocol, qualification runner and selector are reusable source files. They do not perform an open-ended autonomous search, alter the current source or choose a fallback implementation. The selector rejects incomplete reports and binds the decision to exact source, proof and emitted binary hashes.

## Numerical and replay evidence

The physical report contains {len(g['cases'])} core rows covering forward, dA and dB; {len(g['transpose_cases'])} asymmetric transpose rows; and {len(g['replay'])} same-address changed-input replay rows. Core rows compare each Rattle method with both FP64 host references and PyTorch autograd. The admitted candidate's largest recorded core absolute error against FP64 is {max_abs:.9g}; its largest recorded relative L2 error is {max_l2:.9g}. The unchanged tolerances are atol=rtol=0.0003.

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

The measured environment is {device['name']}, compute capability {device['capability']}, driver {device['driver']}, PyTorch {device['torch']}, CUDA runtime {device['torch_cuda']}, Python {device['python']}. The offline assembler/disassembler were CUDA 13.2.86; their hashes and versions are retained.

## Failure history retained

The first assembly attempt failed before any GPU context because a local `%tid` register shadowed the PTX `%tid.x` builtin. Attempt 2 renames that local register; the two declared algorithms are unchanged. The failure and corrected source/assembly receipts are included.

The original structural checker returned code 705 on both emitted images because 22 words per image used five instruction families outside its existing signatures. The failed verdicts and independent word-level audit are retained. GPU execution was withheld until the isolated six-signature extension completed its strict build and controls and supplied successful exact-image verdicts. No existing checker verdict was bypassed or changed to unconditional success.

An independent review showed that selector v0 accepted ten malformed synthetic reports. That source, the review patch and reproduction receipt remain in the release. The replacement passed 37 rejection controls before any GPU admission. No physical run used selector v0.

## Coordination, cost and publication

The completed strict build has cooperative build identity `f8b1afc8e5976fd118d320851179727b922bacfbb1122b095f6959fc7476cbc2`; all five declared output artifacts were independently pinned by the build coordinator. The GPU execution has a separate durable job receipt. No active trainer, production selector, new rental or instance lifecycle operation was involved. The existing-device lease was released after the run.

The separate checker build has cooperative identity `6f0a6e916f33f3e4c262715bcfbb0ebd70f7a958a246873256ea7f95f4d5816d`; its five declared outputs were also pinned by the build coordinator. Identical work was not redispatched under a new identity.

The recorded explicit transfer payload is {transfer['explicit_payload_bytes']} bytes. The observed transfer rate is ${transfer['rate_usd_per_tb']:.6f}/TB, below the existing $25/TB ceiling. At the recorded rate the explicit-payload estimate is ${transfer['estimated_payload_cost_usd_using_gib']:.9f}. The receipt estimates payload cost only; SSH/control traffic and provider rounding are unmeasured, so it is not an invoice.

`benchmark_evidence.json` contains read-only SG normalization of the three primary ranking rows and its claim limits. Normalization is not a correctness proof. `verify_release.py` verifies the full manifest and recomputes the saved admission decision without GPU work. `publish_release.py` publishes the experiment subtree and its README entry using atomic compare-and-swap refs, preserving concurrent repository work. Publication receipts are kept separately from the immutable release.
'''
    (ROOT/'README.md').write_text(text)
    print(json.dumps({'readme_bytes':len(text.encode()),'selected_method':method,'report_sha256':s['gpu_report_sha256']}))


if __name__=='__main__':main()
