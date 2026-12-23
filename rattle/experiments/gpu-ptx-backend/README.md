# Rattle GPU PTX Backend Prototype (`rattle/experiments/gpu-ptx-backend`)

A first vertical slice of a **Rattle-native GPU PTX compiler backend**, written in Rattle, compiled natively by the Rattle compiler, paired with formally verified AnTT kernel-geometry/bounds invariants, and verified live on physical NVIDIA silicon (Windows RTX 2060, `sm_75`, CUDA Driver 13.0).

## What is proved vs. tested (honest boundary)

| Layer | Status | Evidence |
|---|---|---|
| `src/verify.rt` + `proofs/Lib.antt` | **Formally proved (`rattle theorem` + `rattle typing`)** | 5 `#[total]` `#![dialect(Rattle)]` functions (`grid_blocks`, `global_tid_in_bounds`, `shared_byte_offset`, `warp_shfl_delta_valid`, `tile_shared_bytes`) checked against pinned core contracts; deliberate mutant rejected (`rc=1`). |
| `src/lib.rt` + `src/main.rt` (`rattle-ptx-emit`) | **Compiled natively by Rattle (`--unproved --baseline`)** | Structured Rattle GPU IR + PTX 7.5+ emitter supporting `.global`/`.shared`/`.local`/`.const`, `tid`/`ctaid`/`ntid`, `fma.rn.f32`, `bar.sync`, `shfl.sync.down.b32`, `atom.global.add.u32`, predicated branches, and loops. |
| Emitted PTX (`kernels_sm75.ptx`) | **Hardware-tested via CUDA Driver API (unproved PTX semantics)** | JIT-loaded via `cuModuleLoadDataEx` and verified bit-exact / IEEE-exact against CPU reference on Windows `nvcuda.dll` (RTX 2060 `sm_75`, driver 13.030). Compatible with Linux `libcuda.so.1`. |

No formal AnTT model of PTX, NVIDIA's ptxas/driver JIT, or GPU hardware exists yet; the AnTT proof covers the Rattle arithmetic/bounds/warp-stride helpers in `src/verify.rt`, not PTX lowering or device execution.

## Kernels emitted by `rattle-ptx-emit`

1. `saxpy_fma` — 1D grid-indexed `y[i] = fma.rn.f32(alpha, x[i], y[i])` with bounds guard (`n=4099`, `grid=33x128`, bit-exact binary32 FMA `max_err=0.0`).
2. `block_warp_reduce_sum_u32` — Multi-block reduction using 5-stage `shfl.sync.down.b32` intra-warp reduction, `.shared` cross-warp exchange, convergent `bar.sync 0`, and `atom.global.add.u32` (`n=10003`, `grid=79x128`, exact sum `497343159`).
3. `matmul_tiled_f32` — 16×16 `.shared`-memory tiled GEMM with two `bar.sync 0` barriers per K-tile and `fma.rn.f32` (`37x41x53` non-multiple dimensions, `max_err=0.0`).

## Reproducing

```sh
# 1. Prove src/verify.rt with Rattle theorem + typing (and verify mutant rejection)
python3 prove.py

# 2. Compile the Rattle-native PTX emitter and generate PTX for sm_75 (or sm_70/sm_80/sm_86/sm_89/sm_90)
bash build.sh out/rattle-ptx-emit
./out/rattle-ptx-emit sm_75 > out/kernels_sm75.ptx

# 3. Execute emitted PTX on any NVIDIA GPU (Windows nvcuda.dll or Linux libcuda.so.1; no nvcc required)
python3 run_cuda.py out/kernels_sm75.ptx
```

## Verified digests (2026-12-22)

| Artifact | SHA-256 |
|---|---|
| `src/verify.rt` | `a187cccbb20ea9ad46bb314c9609b0162b2899b6ee2b3e8061f9cb37bacc0fe3` |
| `proofs/Lib.antt` | `43f3d7c589500e58bf01e9d2353eab6c044a94ee799bfd5544b8b2b00c302230` |
| `verify.theorem` | `d86dc2b4bc24f3de99345fd4164812c1badc61c3b331265477a036d441be5e3b` |
| `verify.typing` | `c5a5efcacdc4826e31ac8fbbebe3e265fd57ca072a07b3b024efa1acec13f4c5` |
| `out/rattle-ptx-emit` (Linux x86-64 baseline) | `8c19219a37ca6098a0e92bd540ff3d967957ef22dc12198a3edd9961f5bc50c8` |
| `out/kernels_sm75.ptx` | `5803745d8ee1cb2fef9e823e03d556976dee0b77749d7f1be281229aac443608` |

## Next milestones toward full Rattle-to-GPU compilation

1. **Rattle MIR -> GPU IR lowering pass** consuming `rattle/compiler/mir` (`bodies` / `MirFile`) for `#[gpu_kernel]` functions.
2. **CUDA-expressive intrinsics crate (`gpu_core`)** exposing thread/block/warp intrinsics, shared-memory tiles, barriers, tensor-core `mma.sync`, and atomics in Rattle source.
3. **SPIR-V emitter** alongside PTX (or lowering via Rust-written open-source bases such as ZLUDA / Mesa NAK) for cross-vendor AMD/Intel/Vulkan GPUs.
4. **Formal PTX-subset semantics in AnTT** extending `experiments/gpu-barrier-model` to connect Rattle MIR contracts to emitted PTX.
