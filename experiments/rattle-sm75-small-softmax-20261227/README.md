# Short-row FP32 softmax for Turing GPUs

On a GTX 1660 SUPER, the 4,096 × 32 **separate forward and backward** calls fell from 76.98 to **12.26 µs** per pair. PyTorch took 17.36 µs. The new joint kernel took 9.34 µs when the upstream gradient was available at launch.

The six images use a 256-thread block for eight independent rows. The width-32 path uses one element per lane and skips causal masking arithmetic. A general path covers widths 1–64 including repeated causal prefixes. Both support negative infinity masks. Fully masked rows return zero probabilities and gradients. Larger widths stay on their existing paths. This is a standalone experiment and does not switch a live trainer.

## Which path to use

Use separate forward and backward calls for ordinary training. The joint kernel writes both probabilities and input gradients when the caller already has the incoming gradient. A later layer typically computes that gradient after forward, so joint speed does not predict general training speed.

| Rank | Path | Total µs across eight widths | Combined index | Speed vs original |
| ---: | --- | ---: | ---: | ---: |
| 1 | Joint, gradient ready | 78.28 | 100.00 | 7.64× |
| 2 | New separate calls | 101.70 | 76.97 | 5.88× |
| 3 | PyTorch ATen separate calls | 154.68 | 50.60 | 3.86× |
| 4 | Original Rattle separate calls | 597.82 | 13.09 | 1.00× |

Each path must pass the numerical comparison. The index is 100 times the fastest total divided by that path's total. The workload runs each listed width once with 4,096 rows apiece. The pair is timed directly, so individual medians need not sum to its time.

| Width | New forward | ATen forward | New backward | ATen backward | New pair | ATen pair | Original pair | Joint |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5.27 | 5.17 | 4.09 | 11.34 | 9.29 | 17.41 | 66.73 | 6.80 |
| 7 | 5.28 | 5.36 | 4.12 | 11.30 | 9.34 | 17.44 | 66.80 | 6.81 |
| 16 | 5.30 | 5.28 | 4.09 | 11.22 | 9.31 | 17.38 | 66.90 | 6.81 |
| 31 | 5.32 | 5.22 | 4.74 | 11.45 | 12.62 | 17.59 | 77.94 | 9.51 |
| 32 | 4.71 | 5.24 | 5.37 | 11.23 | 12.26 | 17.36 | 76.98 | 9.34 |
| 33 | 5.58 | 5.37 | 6.04 | 11.66 | 13.34 | 17.56 | 78.43 | 10.15 |
| 48 | 6.58 | 5.96 | 9.10 | 16.56 | 15.05 | 21.09 | 82.15 | 12.65 |
| 64 | 9.13 | 8.32 | 12.91 | 22.81 | 20.48 | 28.86 | 81.90 | 16.21 |

Times are in microseconds on one GeForce GTX 1660 SUPER, PyTorch 2.9.1+cu128, CUDA driver API version 13040. At width 32 the original forward and backward calls took 40.36 and 29.96 µs respectively. New forward alone was slower than ATen at six of eight widths. The separate pair beat both controls at all eight widths.

[Complete trials, device readback and numerical checks](gtx1660s.json) · [Initial exploratory run](gtx1660s_first.json)

All paths used preallocated contiguous FP32 tensors, the same device, current stream and CUDA event timing. The controls used the pinned original cubins and ATen out variants. We observed a clock transition in the initial run. The reported benchmark warms the GPU before each pass, varies shape order with seeds 101, 202 and 303, interleaves paths in shuffled order for 13 trials of 80 calls each, then takes the median of three per-pass medians. A call of a pair submits both operations. Inputs for timing are finite random logits with no causal mask. Timing includes stream idle time between enqueues. It excludes allocations, image loading, binding, numerical preflight and host synchronisation after the stop event. This is a kernel benchmark. A second GPU, driver or application requires separate measurement.

## Verification and scope

- **Numerics.** Both paths passed 512 cases covering all 64 widths, 31,552 rows and 1,025,440 elements per path. Largest absolute differences against the FP64 reference were 2.18e−7 or less for probabilities and 2.61e−7 or less for gradients. No guard regions changed. Cases include partial blocks, masked rows, very large finite logits, causal prefixes, and seven invalid input tests. These are sampled comparisons.
- **Rattle.** [The emitter](small.rt) passed the seven-stage [build](build_receipt.json) with O3 and no fallback. The [contract](conditional_export.txt) proves the source-level lengths for six selectors and safe writes under the caller's buffer obligations. The compiler explicitly excludes the native executable from the theorem. Two canary patterns, four invalid selectors and [independent byte comparisons](emit.json) checked all 392 emitted slots against assembler references.
- **Container and driver.** [ELF checks](ELF.md) cover six new images and the two original controls. Sixteen Z3 address properties passed. All 24 faulty address models produced counterexamples. The loader validates the same immutable bytes that it hands to CUDA and checks the parameter offsets and sizes, register count, target architecture and shared memory returned by the driver. A separate [v1 host integration test](gtx1660s_launch.json) exercised 32 launches and rejected five invalid configurations with a companion Rattle launch wrapper. That receipt concerns the original kernels only.
- **Instructions.** [Warp checks](WARP.md) cover grid arithmetic, masks, 12 reduction chains and selected operands. [MUFU checks](mufu.json) compare 42 EX2 and RCP operand records with NVIDIA disassembly. All 4,410 mutations of bits 0–104 of those slots were detected. The additional Z3 theorem checks the chosen packing and extraction model. Neither decoder covers all SASS instructions or the hardware scheduler. NVIDIA's disassembler disabled dataflow analysis for old-format cubins. Raw field and register checks are independent of that feature.
- **Special functions.** [The sweeps](SFU.md) compared 1,125,515,265 EX2 inputs and 100,663,297 reciprocal inputs to independent CPU references. The largest distances were two steps for EX2 and one for approximate reciprocal. The corrected v1 probe now selects the maximum relative error separately from the maximum distance in rounded FP32 steps. The results describe the measured card. The NVIDIA driver, decoder circuits and special-function implementation remain empirical dependencies.

## Reproduce

Keep the sibling [original experiment](../rattle-gpu-fp32-softmax-20261226/) beside this directory. From this directory, run the following with Python 3.11+, NumPy, z3-solver and a C compiler supporting unsigned 128-bit integers. The recorded solver was Z3 5.5.0.

```sh
python -B -O replay.py --full --nvdisasm nvdisasm
```

Omit the disassembler option to skip the NVIDIA operand cross-checks and the MUFU comparison. The replay uses temporary files, reconstructs the eight cubins from source literals and checks solver outcomes, negative controls, numerical reporting and timing arithmetic. The full option includes the every-byte mutations and EX2 reference digest. No GPU is needed for this step.

The checked native build needs a compatible Rattle compiler, core artefacts, profile and logic inputs, as in the original experiment. Set `RATTLE_GPU_COMPILER`, `RATTLE_GPU_CORE`, `RATTLE_GPU_PROFILE`, `RATTLE_GPU_HOST_LOGIC`, `RATTLE_GPU_CHECKED_LOGIC` and `RATTLE_GPU_LOGIC_HASHES`. Run `python build_small.py` then `python emit.py`. These commands create the checked library and six images in `out`. To regenerate the source tables from PTX independently, use `make_kernels.py` with pyelftools and ptxas 12.9.86 in a separate checkout. Inspect any difference before changing the pinned profiles.

On a matching sm_75 device with PyTorch and a driver exposing cuFuncGetParamInfo, run the following. The exact probe used CUDA 13.2.86 ptxas. Its SHA-256 must match. The benchmark itself needs no assembler and can use `python rebuild_inputs.py` without the probe option.

```sh
python rebuild_inputs.py --probe-ptxas /usr/local/cuda/bin/ptxas
python bench.py legacy
python rcp_sweep.py legacy/sfu_probe.cubin
python exp2_sweep.py --probe legacy/sfu_probe.cubin
```

Keep tensors, storage, stream and context valid and unchanged until completion. A prepared submission is bound to its original addresses and stream. Rebind and check any changed inputs. The launch helper is for trusted PyTorch tensors, with gradients bounded by 2²⁰. It rejects NaN and positive infinity logits on binding. The original v1 benchmark harness directly invoked CUDA and did not enforce the classifier in its timed loop.

[NVIDIA CUDA Driver API](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__EXEC.html) · [CUDA binary utilities](https://docs.nvidia.com/cuda/cuda-binary-utilities/)
