# Rattle GPU end-to-end training: measured results

27 December 2026 · NVIDIA GeForce GTX 1660 SUPER · FP32

**The existing Rattle-emitted GPU machine code completed an entire numerical training loop for small affine models:** forward pass, GPU loss, weight gradients and SGD updates. All nine declared shape/seed combinations learned, agreed with PyTorch within the fixed tolerances, and produced reloadable model checkpoints. The combined full-step speed index was **Rattle 276.73, manual-gradient PyTorch 244.85, standard PyTorch autograd 100**.

This establishes a working numerical path for models with **64, 128 or 256 trainable weights**, including bias coefficients. Python still orchestrates launches, and the gradient formulas are written manually. It is not a general automatic-differentiation system or evidence that a complete LLM can already train entirely through Rattle.

The larger attention integration also performed real learning, using Rattle softmax inside PyTorch. Its 512-update run reached 100% held-out accuracy in both true-label arms for every case, but **one learning-curve agreement gate still failed**. Its qualification remains failed and its aggregate speed index remains null. Those outcomes are preserved alongside the successful direct-SASS test.

![Complete-step training results and qualification outcomes](figures/training_results.png)

## 1. Complete direct-SASS numerical training

The [physical receipt](pure/results/direct_sass_training.json), [independent review](pure/independent_result_review.json) and [declared protocol](pure/PROTOCOL.md) contain the complete evidence.

The model is a four-output affine regression layer. Its final input column is fixed to one, representing bias without a separate operator. The three full-batch shapes are `(B,D,O) = (64,16,4), (128,32,4), (256,64,4)`, where D includes that bias column. Each uses seeds 101, 202 and 303, nonzero matched starting weights, a fixed noisy linear teacher, and independently generated held-out examples. Every implementation performs 192 SGD updates with learning rate 0.4, no momentum and no weight decay.

All numerical operations in the Rattle arm use three pinned, already emitted cubins:

| Operation | GPU implementation |
|---|---|
| Forward prediction | Mode12 sequential FP32 fused-multiply-add matrix-vector kernel, once per output |
| Mean-squared-error loss | Mode3 squared differences, followed by two mode12 GPU reductions |
| Output gradient | Mode0 scaled vector combination |
| Weight gradient | Mode12 multiplication by the input transpose |
| SGD update | Mode0 into the alternate device-resident weight buffer |

NumPy prepares fixed inputs, input transposes and starting weights before training. It also provides independent references and artifact serialization. It does not calculate gradients or update weights for the Rattle training arm. The loss reduction stays on the GPU, and learned weights stay device-resident throughout timed steps. The two-stage reduction keeps mode12's reduction length within its existing K≤1024 launch envelope.

### One combined performance ranking

| Rank | Implementation | Combined full-step index |
|---:|---|---:|
| 1 | **Rattle direct SASS** | **276.7283** |
| 2 | PyTorch, explicit analytical gradients | **244.8517** |
| 3 | PyTorch autograd plus `torch.optim.SGD` | **100.0000** |

For each shape, divide the standard PyTorch step time by the candidate step time. The index is 100 times the geometric mean of those three ratios, with equal weight per shape. A higher index is faster. No shape was removed because of its timing result.

| Batch B | Input D | Weights | Rattle step | PyTorch manual step | PyTorch autograd step |
|---:|---:|---:|---:|---:|---:|
| 64 | 16 | 64 | **0.110952 ms** | 0.151588 ms | 0.372500 ms |
| 128 | 32 | 128 | **0.122073 ms** | 0.151403 ms | 0.373057 ms |
| 256 | 64 | 256 | 0.179557 ms | **0.152970 ms** | 0.370864 ms |

Rattle is 3.3573×, 3.0560× and 2.0654× faster than the standard eager autograd comparator in these cases. The manual-gradient control substantially reduces that gap. It **wins the largest shape**: Rattle takes about 17.38% longer there. This control prevents attributing the complete advantage over autograd to GPU machine-code efficiency alone.

Timing covers synchronized host wall-clock time for the complete repeated step: forward, GPU loss reduction, backward and SGD. Seven blocks contain ten steps per arm, with rotating/reversed arm order. Each block receives five warm-up steps and a reset to common initial weights. All **630 timed steps** are retained. The table uses the median of block-average step times.

Data generation/upload, initial transpose preparation, module loading, resets, evaluation and checkpoint work are outside timing for all arms. Rattle reuses preallocated buffers; the PyTorch comparators execute ordinary eager tensor operations, and the standard comparator constructs an autograd graph. No CUDA Graph capture, `torch.compile` or fused optimizer is used in this comparison.

### Learning, numerical checks and saved models

All nine case/seed combinations passed the declared initial prediction, loss, gradient and one-update parameter comparisons. Their worst recorded absolute differences were **3.58e-7, 2.38e-7, 1.19e-7 and 5.96e-8**, respectively. The threshold was 2e-5 plus 5e-4 times the reference magnitude. A separate finite-difference reference check also passed.

After training, the largest Rattle/PyTorch parameter difference was **5.96e-8**. Every arm reduced held-out loss below one tenth of its initial value; the worst observed final/initial ratio was **0.000517835**. Independent FP64 evaluation of the saved weights reproduced the recorded held-out loss with a maximum difference of **3.39e-10**.

The [nine checkpoint files](pure/results/direct_sass_training_models/) contain actual learned weights for all three arms, architecture, seed and training metadata. Their byte hashes, regenerated input hashes and learned-weight hashes were verified. GPU held-out predictions were bitwise identical after saving and reloading the Rattle weights.

An intentionally reversed SGD update provides a negative control: after eight steps, training loss increased from **1.18838 to 125.63428**, a 105.72× increase. Guard canaries remained intact. The complete accounting matches **2,060 update steps**, 148 additional forward/loss evaluations and **27,816 kernel launches**: 4,120 mode0, 2,208 mode3 and 21,488 mode12. Cleanup completed successfully.

The independent review exactly recomputed the timing statistics and indices. It replayed saved checkpoints on CPU, but did not rerun GPU execution. Raw first-step GPU arrays were not retained; their parity summaries were checked for consistency with the recorded gates.

## 2. Attention training with Rattle softmax

This is a separate **hybrid** experiment with **8,996 trainable parameters**. Rattle V2 performs attention softmax forward and backward. PyTorch performs projections, matrix multiplications, normalization, GELU, cross-entropy, other derivatives and AdamW. The custom backward receives the actual Rattle forward probabilities.

The classifier has width 32, four attention heads, a residual attention block, a 32→64→32 feedforward block and a four-class query-token output. Batch size is 32; sequence lengths are 32, 64 and 128; seeds are 101, 202 and 303. Each case uses 2,048 marked-token retrieval training examples and 512 separate, balanced held-out examples. Chance accuracy is 25%.

PyTorch and hybrid true-label arms share exact starting weights, inputs, batch schedules and AdamW settings: learning rate 0.003, betas 0.9/0.999, epsilon 1e-8, weight decay 0.01, foreach enabled and fused disabled. A third arm shuffles training labels while retaining true held-out labels. Dropout and TF32 are disabled.

### Both qualification outcomes remain visible

| Experiment | Learning outcome | Qualification |
|---|---|---|
| Original 192 updates | Eight case/seed pairs reached 100%; sequence128/seed101 reached 50% in both true-label arms | **Failed; index null** |
| Declared 512-update extension | All nine pairs reached 100% in both true-label arms | **Failed one curve-agreement gate; index null** |

The original [192-update receipt](hybrid/results192/hybrid_training_report.json) passed numerical parity, finite-state, custom-backward and matched-curve checks. At sequence128/seed101, both true-label arms remained at 50% accuracy while the shuffled control reached 25%. This failed the required learning and control-advantage gates. The [independent 192-update review](hybrid/review_192_02.json) confirmed that failure with no inconsistencies.

The follow-up increased **every case, seed and arm** to 512 updates from the same initial states. Architecture, data, optimizer, tolerances and control requirements remained unchanged. It was explicitly registered after observing the shared learning shortfall; it was not a selectively retried seed or a relaxed threshold.

In the [512-update receipt](hybrid/results512/hybrid_training_report.json), all true-label arms learned the task. Sequence128/seed101 nevertheless had mean absolute paired training-loss difference **0.0367486289**, exceeding the fixed **0.03** limit. Its final held-out losses were close—0.00180273 for PyTorch and 0.00180837 for hybrid—and both accuracies were 100%, but that does not erase the earlier trajectory difference. The aggregate hybrid index is therefore **null**, with an empty ranking.

The finalized [independent extension review](hybrid/review_512_01.json) performed **46,876 consistency checks** with zero inconsistencies. It preserved the failed qualification. All **5,184 training-loss scalars** in the first 192 updates across the 27 arms exactly matched the original run. A separate 219-check CPU validation linked data, initialization and schedule-prefix hashes. These checks establish reproducibility of the recorded extension; they do not convert its remaining failed gate into a pass.

### Hybrid timings are diagnostic only

The following values are the median of the three seed medians after the declared 16-update warm-up in the 512-update run:

| Sequence length | PyTorch full step | Hybrid full step |
|---:|---:|---:|
| 32 | **3.316063 ms** | 3.554436 ms |
| 64 | **3.325575 ms** | 3.561109 ms |
| 128 | **3.347096 ms** | 3.584023 ms |

The hybrid was slower in every seed; diagnostic PyTorch/hybrid speed ratios ranged from 0.93294 to 0.96141. No qualified combined score is reported. Faster isolated softmax kernels did not produce faster complete attention steps in this integration.

These timings include GPU batch selection, gradient clearing, the complete forward/loss/backward pass, AdamW, ending synchronization, allocations and the ctypes validation/launch adapter. Evaluation, diagnostics, loss extraction and serialization are excluded and recorded separately. Arms alternate order in 16-update blocks. The eager attention baseline uses explicit softmax, not fused SDPA or compilation.

## 3. Environment, provenance and limits

The physical runs used the existing **GTX 1660 SUPER, sm_75**, driver **615.71.09**, **PyTorch 2.9.1+cu128**, CUDA runtime **12.8**, Python **3.11.14** and NumPy **2.3.4**. No new GPU rental was created. A separate chat service remained resident; snapshots and coordinated leases do not prove absence of all external interference. These are finite sessions, not cross-device confidence estimates.

The direct-SASS harness hash is `5508627718287f619278b205c9714e4e2de978ef1f4ace8465f74751047d2895`. Its [input provenance](pure/inputs/PROVENANCE.md) identifies the original Rattle source, model-level proof and exact cubin bytes. The physical training receipt hash is `759bbc5955e636d087e0a9972b04859ab9d37e73f31eec795890a2c23f1400af`.

The hybrid [input metadata](inputs/rattle_emitted_v2_meta.json) pins twelve V2 cubins and their SASS identities; its SHA-256 is `3979440ce55f3b3fb7a5f9eea33f94849f83eb90e402cd4d792db28347c3b000`. Neither experiment rebuilds or executes the native emitter library or invokes ptxas during training. Emitter-library identities in metadata are provenance, not evidence of execution in these runs.

The successful affine result establishes complete numerical training for that declared model. It does not establish arbitrary graph differentiation, every optimizer, transformer-wide operator coverage or large-model memory management. The attention experiment exercises a larger network but remains hybrid and has a failed qualification. Neither provides a whole-training theorem for Python orchestration, the CUDA driver, GPU decoder or physical hardware. Existing source/model proofs and these new empirical composition checks retain separate scopes.

## 4. Reproduce from the release root

Use a compatible sm_75 GPU, the pinned files and the recorded Python/CUDA dependencies. All output locations must be fresh. Initial module/data setup is outside the measured step intervals. First verify the saved release:

```sh
python3 verify_release.py
```

Reproduce the complete direct-SASS experiment and checkpoints:

```sh
python3 pure/train_direct_sass.py \
  --cubins pure/inputs \
  --output rerun-pure/direct_sass_training.json
```

Reproduce the original hybrid qualification and its separately named extension:

```sh
python3 hybrid/train_attention_hybrid.py \
  --input-dir inputs --output-dir rerun-hybrid192 --deadline-seconds 300

python3 hybrid/train_attention_hybrid_extended.py \
  --input-dir inputs --output-dir rerun-hybrid512 --deadline-seconds 300
```

The frozen [direct-SASS protocol](pure/PROTOCOL.md), [hybrid protocol](hybrid/README.md) and [extension registration](hybrid/EXTENSION_512.md) specify the gates and timing boundaries. Reproduction creates new evidence; it does not replace the preserved successful and failed receipts in this release.
