# Rattle V2 softmax in end-to-end attention training

This is a **hybrid** experiment. The exact pinned Rattle-emitted sm_75 cubins perform attention softmax forward and backward. PyTorch performs projections, matrix multiplication, normalization, GELU, cross-entropy, other derivatives, and AdamW. The comparison is with the same eager attention network using `torch.softmax`.

The local authoring check passed **92/92 CPU host/mock-driver tests**. Those checks do not execute PyTorch, the CUDA driver, kernels, or training. The physical run produces a separate `hybrid_training_report.json`; no learning or speed result is claimed before that receipt exists.

## Frozen experiment

The three cases have batch32, width32, four attention heads, and sequence lengths32,64,128. Each uses seeds101,202,303. Every case/seed trains three freshly initialized models for192 AdamW updates: PyTorch true labels, hybrid true labels, and PyTorch shuffled training labels. All arms share exact initial weights, inputs, batch-index schedule, optimizer settings, and true held-out labels. The shuffled control changes only the training-label association.

Inputs are locally generated marked-token retrieval examples. Each sequence contains random four-class value tokens; one non-query token is marked. The target is its class. Token0 is a query token, with no direct target feature. Distractor values and small independent noise vary across examples. Training has2048 examples and held-out evaluation has512 independently generated examples. Class labels are exactly balanced; chance accuracy is25%. Nothing is downloaded.

The classifier contains a10-to32 embedding, LayerNorm, bias-free Q/K/V projection, four-head self-attention, residual output projection, a32-to64-to32 GELU feedforward block, final normalization, and a four-class query-token classifier. Dropout and TF32 are disabled. AdamW uses learning rate0.003, betas(0.9,0.999), epsilon1e-8, weight decay0.01, foreach enabled, and fused disabled. The protocol is written to the output directory before importing PyTorch or initializing CUDA.

## Predeclared correctness and learning gates

Every case/seed must satisfy all applicable gates; there is no speed winner threshold.

| Check | Threshold |
|---|---|
| Initial logits | `abs(error) <= 3e-5 + 3e-4 * abs(reference)` |
| Initial loss | Absolute difference <=3e-5 |
| Initial input and every parameter gradient | `abs(error) <= 5e-6 + 3e-3 * abs(reference)` |
| Parameters after one matched AdamW update | `abs(error) <= 5e-5 + 5e-4 * abs(reference)` |
| Q and K gradient norms in the initial parity run | Both >1e-10 in each arm |
| Both true-label arms, final held-out accuracy | >=80% |
| Both true-label arms, final held-out loss | <=50% of that arm's initial held-out loss |
| Maximum held-out accuracy difference at steps0,48,96,144,192 | <=3 percentage points |
| Maximum held-out loss difference at those checkpoints | <=0.08 |
| Mean absolute paired training-loss difference over all192 updates | <=0.03 |
| Shuffled-label control, final true-held-out accuracy | <=40% |
| Each true-label arm's accuracy advantage over control | >=30 percentage points |
| Parameter update L2 norm in each true-label arm | >1e-6 |

All training losses and held-out losses must be finite. Parameter and gradient finiteness is checked after every16-step block. Every optimizer must complete192 updates. Each hybrid training run must issue exactly192 backward cubin launches. Actual Q/K gradient norms are retained after each block as additional evidence. Final per-parameter and per-gradient differences are retained as diagnostics; their individual `passed` fields reuse initial-parity tolerances but do not constitute additional final-trajectory gates.

Before network training, eight small checks cover widths1,31,32,33,63,64,65,128 with17 rows on a nondefault PyTorch stream, including transposed upstream gradients. These compare forward probabilities and input gradients against PyTorch. They do not constitute an exhaustive SFU or input-domain proof.

## Full-step timing and the one combined index

For every update, synchronize CUDA, start `perf_counter`, select the GPU-resident batch, clear gradients, run the complete forward pass, compute cross-entropy, backpropagate, perform AdamW, synchronize CUDA, then stop the timer. The ending synchronization is included. The initial synchronization excludes previously queued work. Loss scalar extraction, evaluation, diagnostics, state hashing, and checkpoint saving happen outside this interval. Evaluation wall time is retained separately; the report also records total harness wall time.

Both true-label arms alternate first/second position in16-update blocks. The initial ordering alternates across case/seed pairs. The shuffled control runs third in each block. All192 raw times and losses per arm are retained; the first16 updates are the declared timing warmup and remain part of the training history. No other observations are removed. The primary ratio for each case/seed is:

`median(PyTorch full-step milliseconds, updates17..192) / median(hybrid full-step milliseconds, updates17..192)`

The three seed ratios are combined geometrically within each shape. The three shape ratios receive equal weight:

`hybrid_index = 100 * exp(mean(log(shape_geomean_ratio)))`

PyTorch's reference index is100. Larger is faster. A ranking and hybrid index are emitted **only if all nine case/seed runs, the stream checks, and cleanup succeed**. Otherwise the hybrid index is null and the ranking is empty. Ungated per-run diagnostic ratios remain available for debugging; they are not a qualified ranking. Each arm reports median, mean, MAD, minimum, maximum, nearest-rank p95, and maximum/median, all derived from retained raw samples.

## Pinned artifacts and the CUDA boundary

Metadata SHA256: `3979440ce55f3b3fb7a5f9eea33f94849f83eb90e402cd4d792db28347c3b000`.

The metadata pins all12 existing cubin hashes and each SASS section hash. The adapter verifies those before module loading, records them in the receipt, and never rebuilds or modifies kernels. The native emitter-library identity `7f4f4507d11dd53229247c7f2a63a4baecfadff2f91430da31fc477bc8896f97` is provenance supplied by this metadata; the physical experiment does not execute that library.

The adapter declares exact CUDA ctypes signatures. It checks the current context/device, sm_75, reported registers/shared/local memory, block capacity, and parameter offsets/sizes when `cuFuncGetParamInfo` is present. Every launch validates FP32 contiguous tensors, current live storage bounds, driver allocation bounds, pointer context, output non-overlap, and the current PyTorch stream/context. Kernel arguments retain64-bit pointers. Every CUDA return code is checked. `record_stream` preserves allocator lifetimes; ordinary cross-stream producer/consumer dependencies remain the caller's responsibility. The experiment explicitly establishes those dependencies in its side-stream check. Modules are synchronized before unload. Cleanup failures invalidate the receipt and ranking.

Autograd saves the actual Rattle forward probabilities for the Rattle backward VJP. It does not replace them with PyTorch probabilities. The wrapper explicitly supports first-order differentiation only. This Python V2 integration is not covered by the separate V1 host-contract formal proof.

## Running

Dependencies: Python3, PyTorch with CUDA, a supported NVIDIA driver exposing `libcuda.so.1`, NumPy for tensor-byte hashes, and the pinned input directory. `nvidia-smi` snapshots are optional; failures are recorded. No `nvcc`, `ptxas`, `nvdisasm`, or network access is needed at run time.

Run only after the coordinating operator has secured the GPU lease. The script performs no lease changes and does not stop any resident service.

```bash
/opt/conda/bin/python3 hybrid/train_attention_hybrid.py \
  --input-dir inputs \
  --output-dir results_hybrid \
  --deadline-seconds 300
```

The output directory must be fresh and separate from inputs. Deadline checks occur between timing blocks; an in-progress driver operation is not forcibly interrupted. A partial/error receipt is retained on execution or cleanup errors. A process killed outside Python can leave the last checkpointed receipt marked `running`, which is not a passed result.

CPU-only checks and protocol inspection:

```bash
python3 hybrid/train_attention_hybrid.py --describe
python3 hybrid/test_host_adapter.py --input-dir inputs --receipt host_tests.json
```

## Interpretation limits

This experiment tests whether the Rattle softmax forward/backward can participate in genuine matched end-to-end learning, and measures the current complete hybrid integration. It is not all-Rattle training, a large language model experiment, or a claim about fastest available PyTorch implementations. The baseline uses explicit eager attention rather than fused scaled-dot-product attention or `torch.compile`. The ctypes and validation overhead is included in the hybrid timing. One session on a shared physical GPU does not establish cross-run confidence, and unrelated GPU activity may affect both arms.

Primary API references used in this integration:

- [PyTorch custom autograd](https://docs.pytorch.org/docs/2.16/notes/extending.html)
- [PyTorch tensor stream lifetime tracking](https://docs.pytorch.org/docs/2.16/generated/torch.Tensor.record_stream.html)
- [PyTorch reproducibility](https://docs.pytorch.org/docs/2.16/notes/randomness.html)
- [PyTorch AdamW](https://docs.pytorch.org/docs/2.16/generated/torch.optim.AdamW.html)
- [NVIDIA execution control and parameter ABI](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__EXEC.html)
- [NVIDIA stream management](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__STREAM.html)
