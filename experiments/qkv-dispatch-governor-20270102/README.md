# Proof-gated packed QKV training dispatch (experimental)

The source is a bounded integer machine model of a transformer QKV backward
operator. Joining the three independent GEMMs for weight gradients and the
three input-gradient GEMMs into two GEMMs preserves their real-arithmetic
matrix equations. It does **not** establish bit-identical GPU accumulation.

For p operator invocations the separate path uses 6p GEMMs and 3p
Rattle weight casts; joined uses 2p GEMMs and p casts. A packed FP32 gradient
for t tokens of width 3072 has 12288t bytes. This models only the explicit
tensor; allocator overhead, workspace, other activations and live device
availability must be measured separately.

Candidate dispatch admits the joined path only if:
* the layout and numerical/quality checks are independently qualified;
* at least five matched repetitions have been measured;
* measured peak allocation is within the supplied budget;
* candidate latency is at most 99% of the incumbent latency.

Inputs are positive bounded integer nanoseconds and bounded MiB/repetition
counts. No live trainer mutation, no automatic kernel launch, and no
unreviewed code mutation. A rejected candidate falls back to the incumbent.
A measured ranking is specific to the device, precision, shape and workload.

## Evidence
Rattle Preview 4: theorem and typing accepted, no-fallback native verdict
accepted and native program exited 42. Three deliberately incorrect variants
(removing the repeat, budget or timing margin) were rejected by the theorem
checker. Host oracle exercises edge cases independently.

## Upstream building blocks
* Rattle Foundation #177: dynamically loaded cuBLAS (trusted FFI).
* Rattle Foundation #1104: stream capture and replay.
* Rattle Foundation #1079 and #1073: aligned vectorized PTX and warp/FP16 intrinsics.
* Open Rattle `stack/gpu/src/blas.rt`: native dialect wrapper with bounded GEMM shape;
  driver and cuBLAS remain trusted, not proved.
* Strata: checked native launch request and input limits. Design inspiration only.

These components are not copied into this experiment or claimed to be qualified
on the target GPU. The next step is a same-data same-device repeated benchmark
and a checkpoint-integrity check before enabling any faster candidate.
