# FP32 Huber gradients in native Turing SASS

This experiment extends the 13-mode Rattle emitter with a separate entry point,
`rattle_emit_sm75_huber_grad`. It emits a 2,984-byte CUDA ELF directly. The
existing v3 entry point keeps its original range of 0 through 12.

For each prediction `z` and target `x`, the new kernel computes
`min(max(z - x, -delta), delta)`, the derivative of the unreduced Huber loss
with respect to the prediction. This combines subtraction and both clamps in
one launch. The three floating-point instructions preserve subnormals. The
caller supplies a positive, finite FP32 delta, finite predictions and targets,
and three separate contiguous FP32 buffers. There is no reduction or scaling
by batch size.

## Launch

Load the emitted image with the CUDA driver, resolve `rgpu_tensor_f32`, and
pass `(out_ptr, target_ptr, prediction_ptr, -delta, +delta, n)`. The pointers are
64-bit device addresses, the next two arguments are FP32 and the last is a
32-bit unsigned count. Use a one-dimensional grid, 128 threads per block and
`ceil(n / 128)` blocks for `1 <= n <= 2^31 - 1`. Skip an empty batch.
The live test demonstrates allocation, launch, synchronisation and readback.

## Reproduce

Use the sibling `rattle-gpu-full-isa-zero-axiom-elf-20261225` experiment
from fork commit `73cc210410241a149c566c9ee19438c51b4326e3`. If this checkout
omits it, pass its directory to `build.py` via `--base`. The build copies the
source to a fresh output directory, checks the three patched source hashes and
applies `huber.patch` there. The original experiment stays unchanged.

Use Linux x86-64 with FMA, Python 3, GNU patch, cc and the original Rattle
toolchain. Set these environment variables to absolute paths.

| Variable | Required value |
| --- | --- |
| RATTLE | Rattle compiler with shared-image verdict support |
| RATTLE_CORE | Built core_fma directory for the baseline emitter, with core.rti, core.rtc, core.rto, core.theorem and core.contracts |
| RATTLE_LOGIC | Checked logic directory with vchk_fresh and verdict.hashes |
| RATTLE_PROFILE | Compiler profile JSON containing the logic name and directory pairs |
| RATTLE_HOST | Rattle Linux host logic source directory |

The compiler reserves a large virtual address range for -O3. This run used a
12 GiB address-space limit. The GPU test additionally requires NumPy,
cuobjdump and a CUDA driver for a compute-capability 7.5 card.

```sh
python3 build.py checked --negative
python3 emit.py checked
python3 live.py checked/huber.cubin
```

## Evidence and limits

- The Rattle theorem, typing and both -O3 --no-fallback verdicts completed.
  The standalone ELF ran its self-check with no .axioms file. The separate
  shared-object verdict emitted an assumptions file. The linker, shared-image
  runtime and driver remain trusted.
- The added AnTT theorem follows one in-range thread from the modelled
  prologue through the store and exit, including the FP32 subtraction and
  clamps. The baseline prologue guards out-of-range threads. Changing the
  subtraction into addition in the emitter caused the theorem check to fail
  at the Huber instruction witness.
- The emitter test checks the 13 original image hashes, three rejected mode
  numbers, output-buffer guards and the four changed bits relative to mode 8.
  The hardware test independently checks disassembly, numerical output and
  both sides of the output buffer, including padding from partial blocks.
- The abstract instruction model omits some hardware details, including
  flush-to-zero modifiers. The test checks those modifiers separately against
  disassembly and exercises subnormals. Results cover the recorded inputs and
  device only. No throughput or model-quality claim is made.

On a GeForce GTX 1650 the final image completed 75 launches across 15 vector
lengths and five deltas. All 380,055 FP32 values matched NumPy bit for bit,
including inputs at and around both breakpoints and subnormal cases. All
10,665 guard words were unchanged. The build, emitted bytes and hardware
receipts are in `results/`.
