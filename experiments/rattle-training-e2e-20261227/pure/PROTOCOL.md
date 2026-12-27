# Direct-SASS end-to-end training qualification

This experiment asks whether a complete, small trainable model can run its numerical forward pass, loss, backward pass and weight updates using the existing Rattle-emitted GPU machine code. It is a functional integration and performance test, not a new formal theorem or an arbitrary-model training framework.

## Fixed model and data

The model is one affine linear layer with four outputs. Bias is represented by a final input feature fixed to one. There are three declared full-batch shapes `(B, D including bias, outputs)`: `(64,16,4)`, `(128,32,4)` and `(256,64,4)`. Each is run with seeds 101, 202 and 303.

A fixed local generator creates independent training and held-out examples from a linear teacher, with Gaussian observation noise of standard deviation 0.02. Held-out data contain twice as many examples as the training batch. Starting weights are nonzero and identical across implementations. No model or dataset download is used.

The objective is mean squared error over all batch/output entries. All arms use 192 full-batch SGD updates with learning rate 0.4, no momentum and no weight decay. There is no mixed precision or TF32. Learning curves record step zero and each 32-step boundary.

## Implementations

| Arm | Forward | Loss | Backward | Update |
|---|---|---|---|---|
| Rattle direct SASS | Existing mode12 FP32 matrix-vector kernel, one launch per output | Mode3 squared difference, followed by two mode12 GPU reductions | Mode0 output gradient; mode12 multiplication by pre-staged input transpose | Mode0 AXPBY into the other device weight buffer |
| PyTorch autograd | FP32 matrix multiplication | MSE expression | Autograd | `torch.optim.SGD`, eager |
| PyTorch manual | FP32 matrix multiplication | Same MSE expression | Explicit analytical GPU tensor expressions | GPU in-place scaled gradient addition, eager |

The Rattle arm uses no PyTorch numerical operator. NumPy creates fixed inputs, input transposes and initial weights before training; it is also used for independent reference checks and saving artifacts. CUDA driver calls allocate, upload, launch and download. Rattle's gradients and weights stay on the device during training steps. Host calculation of launch indices and scalar learning-rate factors is ordinary launch orchestration.

For class-major predictions `P[O,B]`, the exact objective is `mean((P-Y)^2)`. Its output derivative is `2/(B*O) * (P-Y)`; the weight derivative is that matrix multiplied by `X[B,D]`. Loss reduction first sums each output's terms over B, then sums those output totals. Thus mode12 K is at most 512 even for held-out data, within the existing K≤1024 launch envelope.

## Qualification gates declared before GPU execution

All gates are in `TOLERANCES` in the harness, which is hashed into the physical receipt. They include:

- Initial prediction, loss, gradient and one-update parameter parity against both PyTorch arms: absolute tolerance 2e-5 plus relative tolerance 5e-4.
- Five central finite-difference reference entries, epsilon 1e-5, maximum absolute error 1e-7.
- Final held-out loss below one tenth of its initial value for all three arms and all nine case/seed combinations, with nontrivial weight movement.
- Final Rattle/PyTorch maximum parameter difference at most 2e-4 and matched final held-out losses under the separately declared tolerance.
- An eight-step intentionally reversed SGD update must worsen loss by more than a factor of two. This is an integration control, not a modified-cubin proof test.
- Finite results, intact allocation canaries, exact input hashes, and bitwise identical held-out predictions after saving and reloading each learned Rattle model.

The saved `.npz` checkpoints contain the small trained weights for every arm, architecture and seed metadata. They are actual learned-model artifacts rather than benchmark-only outputs.

## Full-step timing and ranking

Time is synchronized host wall-clock elapsed time for a complete training step: forward, GPU loss reduction, backward and SGD. Rattle's private stream and PyTorch's device are synchronized before the step returns. Data generation/upload, transpose preparation, module loading, checkpoint/evaluation work and initial-state resets are outside timing for every arm.

Each declared shape uses seven timing blocks with ten synchronized steps per arm, with rotating and reversed arm order. Every per-step time is saved. Five warm-up steps precede each block, followed by a reset to common initial weights. The median of block-average step times is the per-case statistic. CUDA Graph capture is not used.

Rattle reuses preallocated device buffers. PyTorch's eager arms allocate intermediate tensors and, for the standard arm, construct an autograd graph. The manual PyTorch control helps identify the effect of removing autograd bookkeeping; the experiment still compares these concrete implementations, not a universal backend optimum.

After every correctness gate passes, the combined index for each arm is `100 * geometric_mean(PyTorch_autograd_step_time / arm_step_time)`, with equal weight across the three declared shapes. Higher is faster. No minimum speed is a correctness gate; a slower Rattle result will remain in the report.

## Scope limits

This uses three exact existing cubins (mode0, mode3 and mode12), without rebuilding the emitter or invoking ptxas. Their original source and machine-model proof provenance is separate from this training composition. No claim is made that this harness, CUDA driver, proprietary physical GPU or complete executable has a whole-training theorem. These modes do not use GPU SFU instructions.

A successful result establishes complete numerical training for this affine model and finite workload. It does not establish support for all transformer operations, arbitrary autograd graphs, all optimizers or large-model memory management. The separately prepared attention experiment tests a more complex model using Rattle softmax inside PyTorch and has different attribution.

## Run

On the selected sm_75 GPU with the existing NumPy/PyTorch runtime:

```sh
python train_direct_sass.py --cubins inputs --output results/direct_sass_training.json
```

The output path and its associated `_models` directory must be fresh. Exceptions preserve a failed result receipt. No GPU run is performed by the CPU design check.
