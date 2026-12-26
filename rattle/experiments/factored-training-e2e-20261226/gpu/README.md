# Native sm_75 SwiGLU in Rattle — qualified 26 December 2026

This extension adds a fused FP32 gated SiLU (SwiGLU) activation to the existing Rattle native NVIDIA sm_75 emitter. Rattle emits the GPU machine-code bytes directly into a 2,984-byte ELF cubin. The candidate build uses no CUDA source, PTX, ptxas, NVRTC, rustc, or PyTorch implementation of the candidate kernel. PyTorch supplies device allocation, independent references, and timing in the physical test.

The final artifact passed the Rattle theorem, typing and shared-library verdict stages, independent byte checks, three proof-negative controls, and physical execution on an existing NVIDIA GeForce GTX 1650. The 13 existing native kernels remain byte-for-byte unchanged. This is an activation-kernel extension and qualification, not an end-to-end training result.

## Result and combined ranking

All three compared implementations passed the numerical eligibility checks on the same inputs. The single combined performance index below uses the geometric mean of median device times across four equally weighted sizes. The fastest implementation scores 100; each other score is `100 × fastest_geomean_time / candidate_geomean_time`.

| Rank | Implementation | Combined index |
|---:|---|---:|
| 1 | Rattle native fused SwiGLU | **100.0000** |
| 2 | PyTorch eager SiLU followed by multiplication | **53.9687** |
| 3 | Existing Rattle three-kernel composition | **30.1667** |

| Elements | Native fused Rattle (µs) | Existing Rattle composition (µs) | PyTorch eager (µs) |
|---:|---:|---:|---:|
| 4,096 | 1.4480 | 4.1060 | 3.1680 |
| 65,536 | 3.6605 | 17.1185 | 6.8555 |
| 262,144 | 22.6070 | 67.5440 | 37.9295 |
| 1,048,576 | 85.9520 | 261.9550 | 147.3800 |

The geometric-mean speedup is approximately **3.315× over the existing Rattle composition** and **1.853× over PyTorch eager**. These measurements cover one GPU and FP32 activations. The PyTorch arm is eager `silu(x) * gate`, not a fused compiled CUDA baseline. They do not establish general compiler superiority or training speedup.

Timing used CUDA graphs containing 16 activations, four graph replays per trial, and seven trials per arm/size. Reported times are median device event time per activation. Arm order rotates across sizes. Graph capture removes Python dispatch gaps. Raw trial times and separately measured host-plus-device times are retained in `out/gpu_results.json`.

## Exact qualified artifacts

| Artifact | SHA-256 |
|---|---|
| `rattle_gpu_swiglu.rt` | `a0af45c9d042e782c83e16880c7853225a64a8b3b006243a5797c881c3e4b72d` |
| `SwiGLUSm75.antt` | `f75793d05e47ff77706707f6c9c9c0b86592fcb5f2b11dd971eae6d7adf24ddf` |
| `out/rattle_gpu_swiglu_proved.so` | `154055a59e35e0ccac31b24df910ccbc63d3f1e54156df00b320152944489c36` |
| `out/swiglu_sm75.cubin` | `71ea1ddbe75a0188c35e076e8449efca0b2b499dd8b058fb86023004c8c74c62` |
| Rattle compiler used | `e3139e4e16e06c7e297405d232fd7d6b14137e4082320cf549ba79e213cd67ae` |

`SHA256SUMS` binds every retained package file except the manifest itself. `retention_receipt.json` checks that the saved source, shared library, emitted cubin, and physically loaded cubin are the qualified artifacts. No superseded candidate is included.

## Implementation and API

The new export is separate from the established mode API:

```c
uint64_t rattle_emit_sm75_swiglu_cubin(uint8_t out[2984]);
```

The caller must provide 2,984 valid writable bytes. The export returns 2,984. The old `rattle_emit_sm75_cubin_v3(mode, out)` continues to accept modes 0–12; mode 13 remains rejected. All 13 original cubin hashes are recorded in the build receipt.

The emitted kernel symbol remains `rgpu_tensor_f32`. Its parameter ABI is `(out*, x*, gate*, a:f32, b:f32, n:u32)`. One thread handles one element. With `a = float32(-log2(e)) = -1.4426950216293335` and `b = 1`, its arithmetic composition is:

```text
t0 = mul_fp32(x, a)
t1 = MUFU.EX2(t0)
t2 = add_fp32(t1, b)
t3 = MUFU.RCP(t2)
t4 = mul_fp32(x, gate)
out = mul_fp32(t4, t3)
```

The implemented result approximates `gate × x / (1 + exp(-x))` with the stated FP32 rounding order and physical SFU approximations. Its register schedule preserves the denominator in R0 while MUFU.RCP reads it, writes the independent `x × gate` product to R8, and combines R8 with the reciprocal in R9. Explicit scoreboarding controls protect the dependent operations.

The supplied physical wrapper requires contiguous CUDA FP32 tensors, matching input shapes, and sufficient output capacity. It invokes the inherited checked launch predicate for nonzero dimensions, warp-aligned block sizes, grid coverage, aligned nonzero addresses, and nonoverflowing address spans. Raw external callers still own buffer allocation sizes, lifetimes, and race freedom. The wrapper rejects devices whose capability is not sm_75; there is no fallback.

## Proof scope and independent byte binding

`SwiGLUSm75.antt` supplies `SwiGLUFullSpec body_swiglu`:

- The in-bounds theorem runs the full modeled program for 20 steps. For `tid < n`, it proves halted execution, one modeled output write, no modeled out-of-bounds fault, the correct output index, and the exact FP32/SFU composition above.
- The out-of-bounds theorem is instantiated for the new full program. For `tid >= n`, it proves halted execution, no write, and no modeled out-of-bounds fault.
- Both statements quantify over the inherited parametric `SfuSpec`. They do **not** prove that real silicon implements exact exponential, exact reciprocal, or a real-valued sigmoid error bound.

`put_verified_swiglu` requires the supplied instruction words to satisfy `SwiGLUFullSpec`. Its postcondition currently proves the resulting output position/length. It is not a formal byte-array-content postcondition. `verify_encoding.py` independently checks the final emitted instruction words against the AnTT word list, the store/exit sequence, ELF metadata, and preserved prologue/suffix. The byte binding is therefore explicitly retained as a separate executable check.

The Rattle theorem and verdict do not prove the CUDA driver, allocation API, launch machinery, hardware ISA fidelity, physical instruction scheduling, or measured timing. The verdict's own `out/rattle_gpu_swiglu_proved.so.axioms` records that it establishes MIR contracts subject to its assumptions and trusts the backend, linking, libc, and other code in the host image; it does not supply a theorem of the final native executable. The model also does not describe every hardware FTZ edge. The denominator addition is `.FTZ`; the tested SwiGLU denominator is at least one in the qualified finite range. Physical tests are necessary even when the modeled instruction semantics prove successfully.

The final build used `bodies`, `object -O3 --no-fallback`, `imports --library`, a shared image, `theorem`, `typing`, and `verdict -O3 --no-fallback`. Each returned zero. No `--unproved`, fallback path, new global axiom, or replacement candidate implementation was introduced. The exact commands and timings are in `out/build_receipt.json`; theorem/typing artifacts and build diagnostics are retained privately.

## Physical qualification and negative controls

The final device run took place on **26 December 2026 at 08:59:50 UTC**, using a GTX 1650 (sm_75), PyTorch `2.14.1+cu132`, and CUDA `13.2`, on an existing machine. No new GPU was rented. The resource lease was released after the device was checked idle.

The correctness suite passed **52 cases and 221,923 values**. Random tests used seeds 417, 991, and 20261226 with 16 sizes from 1 through 65,537, including warp/block boundaries and uneven tails. Those launches deliberately included an extra block and used leading/trailing output canaries. Four additional cases exercised fixed finite inputs from −80 to +80 with gates −3, 0, 1, and 3. This is sampled qualification, not exhaustive coverage of all finite inputs.

Against the FP64 reference, the largest observed absolute error was **1.9830712062685052e-05** and the largest observed relative error was **1.7087899073334514e-06**. Random cases required `atol=3e-7, rtol=8e-6`; the fixed extreme cases used `atol=3e-7, rtol=1e-5`. These tolerances were not widened to pass the final candidate.

All random outputs were numerically equal to the existing three-kernel Rattle composition. One signed-zero bit difference was recorded; this is not a universal bit-exact claim. The new kernel was bitwise deterministic across 128 repeated launches of the fixed input case.

The suite also checked ten invalid launch conditions, each rejected. A harmless wrong-gate arithmetic cubin mutant was executed and detected by the numerical checks. Separately, three source-level mutants—EX2 replaced with LG2, RCP with RSQ, and the gate operand with x—were each rejected during theorem construction without producing a theorem artifact. Their actual diagnostics are retained under `evidence/mutants/`.

Special-value behavior was observed and recorded separately:

| Input x, gate=1 | Observed output |
|---|---|
| NaN | NaN |
| +Inf | +Inf |
| −Inf | NaN |
| −1000 | −0.0 |
| +1000 | +1000.0 |

NaN/Inf and arbitrary large-magnitude input correctness are not qualified by the finite-domain comparison. The output record reports these observations without claiming a general special-value theorem.

## Reproduction and dependency pins

The compiler source is pinned to owner fork commit **`8320c3e803ed242f4a8eadffd26fbbf10d64704d`** in `https://github.com/Marxist-Leninist/rattle`. That checkout was clean. The shared-library-verdict compiler changes and their prerequisites are documented at that commit in `experiments/rattle-cdylib-verdict-20261225/README.md`. The previous native emitter is under `experiments/rattle-gpu-full-isa-zero-axiom-elf-20261225/`.

The final package includes the exact extended source, AnTT specifications/proofs, build/check scripts, unchanged minimal core source and compiled interfaces, a logic-only profile, the verdict hash list, and a dependency manifest containing the compiler/source pins and 3,134 checked-logic file hashes. The checked logic and compiler are existing prerequisites, not reconstructed by this experiment. Retained binaries permit inspection without recompiling; rebuilding elsewhere requires provisioning the pinned Rattle/AnTT toolchain and remapping the profile's logic-source paths.

One reusable, hash-verified copy of the exact compiler, core, checked logic, all 41 logic-source directories, host logic, and baseline cubins is retained at **`/opt/sg-private/rattle-verified-toolchain-20261226`** on GETH. It contains 4,973 files and 309,458,174 bytes before manifests. Its `retention_receipt.json` SHA-256 is `c981f8f67c5260e1357d885c13fb1c65627751fa34fcba2b38a2fd95efe25699`; its `SHA256SUMS` SHA-256 is `a786a3448838e7c2995b8b5325793fed41adfdf1add9f5b3eda54a67f58cbef1`. `repro/toolchain_retention.json` binds this shared snapshot without duplicating the large tree inside the compact publication bundle. The snapshot includes a remapped logic profile and `gpu-build-env.sh`; its build prerequisites no longer rely on temporary directories.

`build_swiglu.py` accepts these environment overrides: `RATTLE_GPU_COMPILER`, `RATTLE_GPU_BASELINE`, `RATTLE_GPU_CORE`, `RATTLE_GPU_PROFILE`, `RATTLE_GPU_HOST_LOGIC`, `RATTLE_GPU_CHECKED_LOGIC`, and `RATTLE_GPU_LOGIC_HASHES`. The baseline directory must contain the original 13 cubins under `out/cubins/`; their final copies and hashes are also retained here. The checked-logic directory must match `repro/dependency_manifest.json`.

On the retained GETH environment, copy the package to an isolated working directory before rebuilding so the qualified evidence stays immutable. Then run:

```bash
. /opt/sg-private/rattle-verified-toolchain-20261226/gpu-build-env.sh
python3 build_swiglu.py
python3 verify_encoding.py
python3 proof_mutants.py
```

The build defaults refer to the exact existing GETH prerequisites. A fresh location can instead set `RATTLE_GPU_CORE` to this package's `repro/core_fma` and `RATTLE_GPU_PROFILE`/`RATTLE_GPU_LOGIC_HASHES` to its retained copies, with other paths provisioned explicitly. The proof-negative script uses the freshly generated build receipt, so rebuild first after relocation.

For a separately authorized sm_75 device test, stage `verify_gpu.py`, `out/rattle_gpu_swiglu_proved.so`, and `out/build_receipt.json` in one directory, with the two latter files directly beside the harness. Run `python3 verify_gpu.py`. It verifies the source-generated cubin and shared-library hashes before loading and writes its results and disassembly into a new `out/` subdirectory. Device allocation/timing needs the pinned Torch/CUDA environment; `nvdisasm` is used only to inspect the emitted cubin after execution.

`public_allowlist.txt` selects the UTF-8 sources and receipts suitable for the public fork. The complete retained package additionally contains the proved image, cubins, theorem/typing objects, and build intermediates. Publication is handled by the parent work order as an additive commit to `experiments/factored-training-e2e-20261226` in the public and private owner forks.
