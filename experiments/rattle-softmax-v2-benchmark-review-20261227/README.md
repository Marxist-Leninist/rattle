# Reviewed V2 FP32 softmax benchmark

27 December 2026 · NVIDIA GeForce GTX 1650 · sm_75

This is an independent measurement and qualification addendum to the [published Rattle V2 kernels](https://github.com/Marxist-Leninist/rattle/tree/5e7ba9965e8eea106cb0a4ed68adba21c72d48f7/experiments/rattle-gpu-fp32-softmax-v2-20261227). The twelve existing cubins were copied and checked against their exact metadata hashes. No kernel code, dispatch decision, launch geometry, numerical oracle or mutation selection was changed.

**Result: all 11 qualification gates passed. The combined CUDA-Graph timing index is Rattle V2 153.4116 versus PyTorch 100.** This index is the equally weighted geometric mean of nine per-shape ratios, including the N=8192 regression.

## What the review changes

The review copy checks every timed CUDA launch return code; records seven raw samples for each of 74 timing series; retains unrounded medians, median absolute deviations, minima and maxima; binds the exact harness and input hashes; adds N=63 and N=65 boundary cases; and writes an explicit aggregate passed/failed result. An uncaught failure preserves a failed receipt in a fresh output directory.

The timing descriptions now distinguish CUDA-event timeline measurements from CUDA Graph replay. They do not call either measurement wall-clock time or claim literally zero overhead. Eager measurements retain an allocation asymmetry: Rattle writes preallocated outputs while the PyTorch operators allocate outputs. The graph measurements exclude capture/allocation time and amortize replay overhead over 50 captured calls. Measurements retain the declared fixed order rather than using a randomized or alternating order.

The original harness, exact review copy, patch and static review receipt are included. Static AST comparisons show the dispatch, launch helpers, FP64 reference and silicon mutation logic stayed unchanged. No new accuracy threshold or performance acceptance threshold was introduced.

## One combined ranking

| Rank | Implementation | Combined index |
|---:|---|---:|
| 1 | Rattle V2 | 153.4116 |
| 2 | PyTorch | 100.0000 |

For each shape, add that implementation's separately timed forward and backward medians. Divide the PyTorch sum by the Rattle sum. The index is `100 * exp(mean(log(per_shape_ratio)))`, giving each of the nine shapes equal weight. These sums are **not timings of a chained forward/backward training step**. Both backward benchmarks receive the same PyTorch-generated probability tensor and gradient.

| Batch B | Row width N | Rattle F+B median sum, µs | PyTorch F+B median sum, µs | PyTorch/Rattle ratio |
|---:|---:|---:|---:|---:|
| 4,096 | 32 | 15.9821 | 29.2909 | 1.8327× |
| 4,096 | 64 | 38.6310 | 61.7677 | 1.5989× |
| 4,096 | 128 | 74.0083 | 119.0112 | 1.6081× |
| 4,096 | 256 | 147.6435 | 235.4349 | 1.5946× |
| 2,048 | 512 | 147.1418 | 235.7286 | 1.6021× |
| 1,024 | 1,024 | 148.9171 | 236.2970 | 1.5868× |
| 512 | 2,048 | 147.6582 | 237.3702 | 1.6076× |
| 256 | 4,096 | 147.5226 | 239.1597 | 1.6212× |
| 128 | 8,192 | 258.1837 | 244.1056 | 0.9455× |

The small-row V2 design uses sixteen rows per 128-thread block at N=32, and eight rows per block at N=64. N=32 forward is 4.5850 µs versus 8.2330 µs; backward is 11.3971 µs versus 21.0579 µs. At N=64 the forward result is essentially level (16.0154 versus 16.1792 µs), while backward improves to 22.6157 versus 45.5885 µs. Most of the benefit at N=64 through N=4096 comes from backward. At N=8192 the fallback's combined sum is approximately 5.77% longer than PyTorch's. That loss remains in the index.

## Qualification evidence

- 6,639 rows and 3,763,936 elements checked across 21 row widths: 1, 4, 7, 8, 16, 28, 31, 32, 33, 63, 64, 65, 128, 255, 256, 257, 512, 1024, 2048, 4096 and 8192.
- All six dispatch regimes exercised; zero output-canary corruption and zero violations of the existing backward error bound in these tests.
- All six deliberate SASS mutations were detected on the physical GPU.
- Forward and backward each repeated bit-for-bit in 128/128 trials for each of six representative regimes. This is a finite repeatability check, not a universal determinism theorem.
- All-masked rows returned exact zero; causal upper triangles returned exact zero; the four-byte-aligned fallback case was also checked.
- Maximum forward absolute difference from the FP64 reference was `2.5403172521087924e-7`. Maximum normalized backward difference was `1.669614715844307e-7`. For each non-all-masked row in the noncausal sweep, this divides the maximum absolute dX difference by `G = max(1, max(abs(incoming_gradient_on_unmasked_positions)))`, then takes the maximum over rows and widths. It is not an absolute backward error or a relative error against dX. Causal comparisons are recorded separately.
- All 74 timing series retain seven raw samples: 72 implementation/direction/mode/shape series and two device-copy reference series.

The existing backward bound check includes a `1e-5 * G` numerical tolerance. These finite checks do not prove that inequality for every possible input.

The complete result is in `step4c_gpu_softmax_v2_review_report.json`; the independently recomputed checks and timing index are in `independent_review.json`.

## Exact artifacts and scope

| Artifact | SHA-256 |
|---|---|
| Reviewed harness | `2b171d163dcb92539709ff160265da8df07eb39f4c54678a3d5ecdcb88e6a219` |
| Original harness | `8d4b239433d11cf399686e5f12c1dc9222c8af0ad90b17c555c3fdc8c9e29223` |
| Metadata | `3979440ce55f3b3fb7a5f9eea33f94849f83eb90e402cd4d792db28347c3b000` |
| Physical result | `ae78bd6c2e93259e09f1a8ff668b1469ec1c00c98133d3ba5c4f1f2db4b1a8eb` |

The environment was PyTorch 2.14.1+cu132, CUDA 13.2, GTX 1650, compute capability 7.5. The completed run used an existing GPU under a nonpreempting SG lease; the lease was released after observing 0% utilization, 1 MiB used and no compute process. No new rental was created.

This run loaded pre-emitted cubins. It did **not** execute or rebuild the native emitter library, invoke `ptxas`/`nvcc`, or rerun the V2 source proof. The `proved_so_sha256` value is provenance supplied by pinned metadata, not evidence that the library ran in this review. The emitted SASS and ELF scaffold identities are separately recorded in that metadata.

Physical qualification, `nvdisasm` instruction checks and hashes do not establish universal correctness of the CUDA driver, ELF loader, GPU decoder or SFU silicon. The source/model proof remains scoped to the original release. No new dependency-closure or whole-executable axiom-free claim is made here.

The separately published [checked host launch adapter](https://github.com/Marxist-Leninist/rattle/tree/05d114989530b3cf7437c521e0eb28d110774be5/experiments/rattle-softmax-launch-boundary-20261227) has its own source and machine-level evidence and physical V1 integration. Its shipped registry contains V1 kernels; this V2 benchmark does not establish V2 integration into that registry.

This is one GPU/environment and one fixed-order benchmark session. Seven samples expose within-session variation, not variation across hardware, driver versions, thermal histories, power policies or model workloads. The combined index is not an end-to-end LLM speedup or a training-quality comparison.

## Reproduce

First check the complete saved artifact set offline:

```sh
python3 verify_release.py
```

On a suitable NVIDIA sm_75 system with a working CUDA driver, PyTorch, NumPy and `/usr/local/cuda/bin/nvdisasm`, run the exact reviewed harness. Choose a new output directory; it must not already exist. Python assertions must remain enabled.

```sh
python3 qualify_softmax_v2_review.py --input-dir inputs --output-dir /tmp/rattle-v2-review-new-run
```

The saved receipt is the result of the original review session. Reproduction generates a separate receipt; hardware timings may differ. `RELEASE.json` binds every shipped file except itself, and `verify_release.py` checks that manifest and recomputes the timing summary from the saved raw samples.
