# Rattle softmax launch boundary

Six native Rattle integer contracts, an independent check of their compiled x86-64 bodies, and a checked CUDA host adapter for the pinned **V1 sm_75 forward/backward softmax kernels**.

This release closes concrete host-side gaps: an accepted shape must fit the kernels' 32-bit element indexing; every row must be covered by the canonical grid; pointers and extents must be aligned, large enough and non-overflowing; output storage must not overlap an input; and the exact cubin, SASS text and non-text scaffold must match the approved registry. It does not establish a theorem about the NVIDIA driver or physical GPU.

## Results

All results below use the same native shared library, SHA-256 `eda56fef28aadc73cb6289a4f6053d3ff2274b26eb430643103c45f7d2e2d858`.

| Evidence | Result | Receipt |
|---|---:|---|
| Rattle bodies, O3 object, imports, link, theorem, typing and verdict | 7/7 stages passed | [build receipt](build-04/build_receipt.json) |
| Actual native C-ABI calls versus an independent arbitrary-precision oracle | 22,893/22,893 | [native receipt](native_receipt.json) |
| Host launch composition and malformed descriptors | 240/240 cases; 1,189 native calls | [composition receipt](composition_final.json) |
| CUDA binding with real ctypes callbacks and a mock driver | 61/61 cases; 121 native calls; 1,019 mock CUDA calls | [mock-driver receipt](cuda_mock_final.json) |
| Actual ELF scalar-body equivalence over all 64-bit argument words | 6/6 UNSAT; 358 instruction bytes; 111 instructions | [machine receipt](machine-tv-05.json) |
| One-byte machine mutations | 6/6 SAT counterexamples, all replayed with differing native returns | [machine queries and disassembly](machine-tv-05/) |
| Semantically wrong Rattle source variants with unchanged contracts | 4/4 rejected at the theorem stage after successful compilation | [reviewed negative controls](proof_mutants_reviewed.json) |
| New wrapper on a physical GTX 1650 | 16/16 cases; 32 launches; 5/5 invalid launches rejected | [physical receipt](physical-integration-02.json) |

The three runtime suites make **24,203 actual Rattle calls** in total. Their case counts are different units and are not added to the 24,203 figure. The six machine-mutation replays are reported separately. The mock driver suite makes **zero real CUDA calls**.

The native build requested `-O3 --no-fallback` for both object and verdict stages and did not use `--unproved`. Existing checked core artifacts were reused, not rebuilt. The build's full conditional verdict is preserved in [the axioms/scope output](build-04/rattle_softmax_launch_proved.so.axioms).

## What is checked

| Export | Accepted domain and exact result |
|---|---|
| `rattle_launch_elements` | `0 <= B <= 2^31-1`, `1 <= N <= 4096`, `B*N <= 2^32-1`; returns `B*N`, otherwise `-1` |
| `rattle_launch_grid` | Same row bound, rows per CTA either 1 or 8; returns exact ceiling division, including zero rows |
| `rattle_launch_span_end` | Nonnegative signed-64 descriptors, required size within capacity, non-overflowing allocation end, 4- or 16-byte alignment; returns the required end |
| `rattle_launch_disjoint` | Overflow-safe half-open spans; returns 1 if disjoint, 0 if overlapping, and -1 for an invalid descriptor; empty spans are disjoint |
| `rattle_launch_vector4` | Row width divisible by four and base address divisible by 16, with checked descriptor ranges |
| `rattle_launch_small_row` | Exact `8*block + warp` for an active row, otherwise -1; tail warps never acquire an out-of-range row |

Each source contract covers successful and rejected inputs. The machine checker separately lifts the actual emitted scalar instructions, models register widths and flags, and rejects unsupported instructions, undefined flag reads, invalid control flow or possible division traps. Its interval proof uses five exhaustive classes plus an explicit coverage proof; splitting the query resolved an older Z3 timeout without changing the equivalence claim.

The shipped [registry](kernel_registry.json) contains **only the V1 one-row-per-256-thread-CTA kernels**. Eight-row and vector4 objects in the composition tests are labeled host-plan fixtures; they are not qualified V2 kernels. A V2 release needs its own exact registry, geometry and physical qualification.

## CUDA adapter behavior

`checked_launch.py` validates the immutable image and constructs an exact ABI parameter plan. `cuda_checked_runtime.py` then checks the current device/context, driver-reported kernel resources, parameter offsets and sizes when the driver exposes `cuFuncGetParamInfo`, actual allocation extents and each pointer's context. It retains the owner objects and argument storage until synchronization and exposes explicit close operations.

Preparing a zero-row batch uses no buffers and submits no kernel. A backward launch takes its mask from the probability tensor and rejects a separate causal parameter. Read-only inputs may overlap one another, but output cannot overlap either input.

The host does not read all tensor values. NaNs, infinities, the SFU numerical domain and kernel error bounds are separate numerical preconditions. The pinned hashes identify known code; they do not prove an arbitrary ELF file valid. The structural ELF/.nv.info audit and SFU investigation are separate coordinated workstreams.

## Reproduce the CPU qualification

Run from this directory on x86-64 Linux. Python 3, `objdump` and `libz3.so.4` are required for the checks below. The published library is the exact tested artifact; inspect [the manifest](RELEASE.json) and run its integrity checker first.

```bash
python3 verify_release.py

python3 test_native_contracts.py \
  --library build-04/rattle_softmax_launch_proved.so \
  --receipt replay-native.json

python3 test_launch_plans.py \
  --library build-04/rattle_softmax_launch_proved.so \
  --receipt build-04/build_receipt.json \
  --fixtures-dir fixtures --output replay-composition.json

python3 test_cuda_checked_runtime.py \
  --library build-04/rattle_softmax_launch_proved.so \
  --receipt build-04/build_receipt.json \
  --fixtures-dir fixtures --output replay-mock-driver.json

python3 verify_machine_contracts.py \
  --library build-04/rattle_softmax_launch_proved.so \
  --receipt replay-machine.json --artifacts replay-machine \
  --solver-timeout-ms 10000

python3 review_proof_mutants.py \
  --mutants mutants --builds proof-negative \
  --receipt replay-negative-review.json
```

Output paths must be fresh. The final machine run used Z3 4.8.12.0. Runtime and solver timing depend on the host; a timeout remains an incomplete check, not a pass.

To rebuild from Rattle source, set the following environment variables to an already prepared matching toolchain: `RATTLE_GPU_COMPILER`, `RATTLE_GPU_CORE`, `RATTLE_GPU_PROFILE`, `RATTLE_GPU_HOST_LOGIC`, `RATTLE_GPU_CHECKED_LOGIC`, and `RATTLE_GPU_LOGIC_HASHES`. Then run `python3 build_launch_guard.py --output-dir replay-build`. Exact original compiler/core/profile hashes and command arguments are in the build receipt. The defaults are the original GETH locations, not portable installation instructions. This package does not silently download or rebuild the full compiler/core. The O3 backend reserves a sparse virtual address region; the build uses a 12 GiB address-space limit and one thread, with actual child peak RSS recorded separately.

To rerun source negative controls with that toolchain, run `python3 check_proof_mutants.py --mutants mutants --output-dir replay-source-mutants`. The preserved original run's first diagnostic classifier did not recognize the compiler's wording; the independent final review checks all four complete stderr logs, source hashes, successful compilation stages and the exact failed return contracts. No proof was weakened to obtain the final result.

## Physical integration gate

`qualify_cuda_integration.py` ran successfully in an owned sm_75 GPU window on the physical GTX 1650. It used the exact two V1 cubins and passed 16 cases/32 launches, all-masked rows, causal masks, tail batches, output canaries, five invalid launches and an empty batch against a float64 reference. Maximum absolute errors were `1.6363e-7` for forward and `1.5119e-7` for backward; all canaries remained intact. These sampled numerical results do not establish a universal hardware theorem.

The driver reported the expected 20/27 registers and 64/32 shared bytes, zero local memory, architecture 75, and matching parameter layouts for both kernels. The environment used PyTorch `2.14.1+cu132`, CUDA 13.2 and driver `595.91.07`. The initial attempt with system Python failed before any GPU launch because it lacked Torch; [that setup receipt](physical-integration-01.json) is preserved. The successful run used the already installed `/venv/main/bin/python`, without an install or new rental. The [session receipt](physical-session.json) records artifact identity and the released GPU lease. Initialization, submission, synchronization and cleanup errors are preserved by the harness.

```bash
python3 qualify_cuda_integration.py \
  --library build-04/rattle_softmax_launch_proved.so \
  --receipt build-04/build_receipt.json \
  --fixtures-dir fixtures --output physical-integration.json
```

The successful physical receipt binds the exact native library, registry and harness hashes. No new GPU rental is initiated by any script in this package.

## Limits and review

The source/MIR contracts and the scalar-body machine comparison are distinct claims. Export thunks and adapters are bound and inspected, while their runtime stack behavior is outside the symbolic proof. The handwritten decoder/lifter, extraction code, Z3, x86 model and actual CPU remain trusted components. There is no theorem for the complete linked image, Python/ctypes, CUDA driver, GPU decoder or SFU silicon.

Strong owner references prevent ordinary Python collection; they cannot establish that an arbitrary supplied owner owns a pointer or prevent manual deallocation, resizing, cross-thread mutation or concurrent module close. Storage, streams and context must remain stable until completion.

Read [PROOF_SCOPE.md](PROOF_SCOPE.md) for exact proof boundaries and [REVIEW.md](REVIEW.md) for the independent host-side review. The package adds no whole-model speed claim and no percentage-of-correctness claim. The small-N GPU optimization is measured in its separate V2 experiment.

Primary API reference: [NVIDIA CUDA Driver API — execution control](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__EXEC.html).
