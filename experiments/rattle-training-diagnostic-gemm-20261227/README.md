# Rattle transformer diagnostic and native batched GEMM

27 December 2026. The new batched GEMM adapter and both input gradients pass
physical GPU checks. **A complete transformer optimizer step using only Rattle
numerical kernels has not been assembled or qualified.** The previous hybrid
transformer qualification remains failed; the N=8192 replacement has no new
measured GPU result in this continuation.

## Verified work

| Work | Result | Scope |
|---|---|---|
| Same-state attention diagnostic | 594/594 comparisons and isolation checks pass | Nine cases, two live trajectories, 33 checkpoints; only softmax is Rattle |
| Native batched GEMM and both gradients | 24/24 cases pass | Eight shapes times three seeds; FP64 and PyTorch references |
| Exact timing-shape supplement | 3/3 cases pass | Same shapes, seed101, source and input generator as original timing; no retiming |
| CPU checks | 24 layout cases,26 tile-partition checks,12 malformed cases rejected | Finite simulation and dispatch checks |
| Original hybrid transformer | Failed qualification preserved | S128/seed101 loss-curve difference0.0367486288944292 exceeds unchanged0.03 gate |

New physical work used the existing GTX1650 sm75, PyTorch2.14.1+cu132,
CUDA13.2. Original training used GTX1660SUPER and PyTorch2.9.1+cu128. This
is an independent diagnostic environment, not a replacement timing session.

### Transformer diagnostic

Every probe cloned the identical model and stateful AdamW optimizer into both
softmax routes, used the same batch and compared logits, loss, input gradients,
17 parameter gradients and next parameters under the original local tolerances.
Live parameters, buffers, gradients, optimizer state and CPU/CUDA RNG hashes
matched before/after all594 probes. Maximum same-state loss error was
2.384185791015625e-7. Four planted comparison faults were rejected. A CPU
isolation check included existing gradients and nonempty optimizer momentum.

All36 train-input, label, batch-order and initial-weight hashes match the
original nine cases. The original full report is included for direct checking.
The free-running S128/seed101 mean loss difference still reached
0.05142662027969891 in this diagnostic. Both routes finished at100% held-out
accuracy; the curve gate remains failed and no speed index is assigned. The
sampled results support investigating accumulated numerical differences through
optimizer trajectories; they do not prove a sole cause.

### Native matrix component

`gemm/rattle_batched_gemm.py` uses unchanged pinned Rattle mode12 FP32 matvec
and mode0 accumulation cubins. CUDA device copies pack rectangles, gather
columns and transpose. Forward computes A@B; backward computes
dA=dC@B-transpose and dB=A-transpose@dC. There is no numerical PyTorch, cuBLAS
or CPU fallback; a PyTorch dispatch guard rejects Torch arithmetic during
candidate execution.

The interface accepts exact contiguous FP32 [batch,rows,columns] allocations
on sm75, no broadcasting or output aliasing, at most2^24 elements/tensor.
Row tiles are at most128, reduction tiles1024. Scratch is preallocated and
reused. The CUDA 2D-copy ABI matched the installed header. All input-preservation
and canary checks passed. Original24 GPU cases include K1024/1025/2051 and
M1025; maximum absolute reference error was2.288818359375e-5 under fixed
atol=rtol=3e-4. This is a sampled result, not a bound for all allowed tensors.

## Single combined operator ranking

| Rank | Implementation | Combined operator index |
|---:|---|---:|
| 1 | PyTorch batched matrix operations | 100.000000 |
| 2 | Rattle bounded-matvec composition | 2.550172 |

Higher is faster:100 times the geometric mean of three equally weighted
PyTorch/Rattle median wall-time ratios. Five alternating-order trials per shape
include forward, both analytical gradients, packing/transposes and synchronization;
exclude setup/transfers/checking. PyTorch uses three bmm operations with explicit
analytical gradients. Shapes(batch,M,K,N) are(2,8,16,16),(2,16,32,24),(1,32,64,32).
The composition is about39.2 times slower, so it is a functional reference,
not a speed improvement. This is an operator comparison, not optimizer-step
or complete-transformer timing. One timed seed does not support general
reliability claims.

Release review found that the three timing shapes differed from the initial
correctness shapes. The separate timed-shape supplement checks exactly those
inputs against PyTorch and FP64 while preserving every original timing sample.

The earlier published complete native numerical training result remains synthetic
affine regression with64–256 trainable weights,192 SGD steps,three shapes and
three seeds: combined full-step indices Rattle276.7283,manual-gradient
PyTorch244.8517,standard PyTorch-autograd100. Manual PyTorch won the largest
shape. These indices are scoped separately from the operator comparison and
do not establish transformer training:
https://github.com/Marxist-Leninist/rattle/tree/fdfba11f219d1eb03ea9501851505e044d575d7a/experiments/rattle-training-e2e-20261227

## Remaining scope

A complete native transformer still needs this component and other operators,
backward paths, loss and optimizer assembled and qualified as one matched
whole-step graph. This does not assert those other operators are absent from
every Rattle experiment. The current composition's many launches/copies make
performance work necessary before promotion.

The reported N8192 aligned float4/register-cached candidate source was not
available in the shared directories, chat or memory inspected in this pass.
No replacement binary or GPU speedup was verified. Keep the qualified fallback;
the previously reported PyTorch/Rattle ratio0.94547 means about5.8% longer time.
Reported CPU testing does not establish a measured replacement.

The cubins' existing proof scope is unchanged. Python composition, CUDA copies,
runtime behavior, hardware and complete model training are not covered by a
new end-to-end theorem. Sampled silicon tests cannot prove all NVIDIA hardware.

## Reproduce and inspect

Exact sources, cubins, preregistered protocols, raw reports, original failed
report, SG benchmark-evidence normalization, transfer accounting and SHA-256
manifest are included. SG normalization classifies evidence; it does not
independently establish correctness. Its one-seed timing warnings are retained.

Verify identities, all recorded probes, preserved failure, timing arithmetic
and eight planted receipt corruptions without running a GPU job:

```bash
python3 -B verify_release.py
```

CPU layout checks require NumPy:

```bash
python3 gemm/qualify_rattle_batched_gemm.py --output /tmp/gemm-cpu-new.json
```

On an authorized idle sm75 GPU, after resource coordination, use fresh outputs
and an existing suitable Python/PyTorch environment:

```bash
python3 gemm/qualify_rattle_batched_gemm.py --gpu --driver-source gemm/train_direct_sass.py --cubins gemm/inputs --output /tmp/gemm-gpu-new.json
python3 gemm/verify_gemm_timing_shapes.py --base-report /tmp/gemm-gpu-new.json --driver-source gemm/train_direct_sass.py --cubins gemm/inputs --output /tmp/gemm-timed-shapes-new.json
python3 paired/rattle_paired_state_audit.py --source-dir paired/original --input-dir paired/inputs --output-dir /tmp/paired-state-new --deadline-seconds 600
```

No new rental, lifecycle, driver/package change or large dataset/model transfer.
All three GPU leases were released; final observation:0% GPU,1MiB,no compute
process. `transfer_receipt.json` accounts for exact explicit SCP payload and
estimated charge, excluding unmeasured protocol/control traffic and billing
rounding. It is not a provider invoice.
