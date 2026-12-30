# Rattle on Jetson Orin

Run these commands from a checkout root with Python 3.10 or newer. The default check is offline and CPU only. A standalone copy of this directory also works.

```sh
J=rattle/examples/jetson/jetson.py
python3 -B "$J" check
python3 -B "$J" check --peer ../raf
python3 -B "$J" check --require-backend --from-source --rattle /path/to/rattle --emit-ptx /path/to/emit_ptx --std /path/to/std
python3 -B "$J" check --prove --antt /path/to/antt --lib /path/to/antt/lib
python3 -B "$J" build --ptxas /usr/local/cuda/bin/ptxas --out /tmp/jetson.cubin
python3 -B "$J" device --ptxas /usr/local/cuda/bin/ptxas
```

* `check` compares SHA-256 digests, tests the inverse row permutation and checks transition guards. A peer must share the same manifest and package. The check also covers the common PTX emitter sources wherever the native PTX backend exists. Text digests normalize CRLF to LF. Review manifest changes together with their sources.
* `--from-source` needs an x86-64 Rattle host compiler, matching core artifacts and a rebuilt `emit_ptx`. It regenerates the two kernels in `src/lib.rt` and requires the same PTX. An installed compiler predating the packed conversion will refuse this input. Older hosts without kernel MIR support can consume the checked-in PTX or use a compatible external compiler.
* `--prove` runs AnTT and eight negative controls. The proofs cover integer bounds, disjoint pairs, the cyclic row mapping, a strict threshold and the admission predicate. Floating-point execution, PTX lowering and the host runtime remain outside the proofs.
* `build` assembles the pinned PTX with NVIDIA ptxas. `device` assembles it in a temporary directory and uses the CUDA driver and PyTorch to compare exact FP32 and BF16 bits, check guard regions and time two implementations. Run it on an SM 8.7 board with the local workload's resource limits respected. The command does not change clocks or power settings.

## Compiler API

The library adapter preserves each host's existing assertion policy. RAF refuses kernels that may panic. Rattle emits a device trap for a user abort. No switch in the command line changes this policy.

Use `emit_ptx --print target-list` to discover the supported architectures. The default remains sm_70. Select `--target sm_87` for Orin. The shared library call is `ptx::compile_for(name, crates, limits, pool, target)`. The older positional `compile` entry points remain available to existing callers in their respective trees.

`rattle_gpu_pack_bf16x2_f32(low, high) -> u32` rounds each f32 to BF16 with round-to-nearest-even. Bits 0–15 hold the first value. Sm_70 and sm_75 refuse this operation. A wider float or a differently typed parameter is an error. The PTX destination is a b32 register. See the size and alignment requirements in the two kernel safety contracts.

## Pretraining

`row_order.MixRows(source, start, end)` takes an indexed source whose `fetch(step)` returns a tensor shaped [accumulation, batch, sequence plus label] and source counters. Accumulation times batch must equal 16. Within each complete 16-step window, output step j, position i takes row (i+j) modulo 16 from input step i. The last partial window stays in order. Counters report the last prefetched source step. A checkpoint must bind the activation step, row policy and source identity. Apply or reverse a change only at a completed window and optimizer boundary. This changes the gradient sequence and can reduce batch-to-batch variance. Measure held-out quality separately.

`scale_qk_64x1024` operates on one query or key projection at a time. In the symmetric attention case, given finite per-head maxima of scaled, unmasked logits and a positive threshold, the scale is the square root of the threshold divided by the larger of the peak and threshold. Derive a single set of scales for both projections. Apply to the FP32 masters after the optimizer, then use the BF16 output for the next forward pass. Reject nonfinite scores before the update. An identity scale leaves the weights unchanged. This is an optional primitive for the attention guard in [Kimi K2, section 2.1](https://arxiv.org/html/2507.20534v1), independent of optimizer choice. The command never modifies a running trainer.
