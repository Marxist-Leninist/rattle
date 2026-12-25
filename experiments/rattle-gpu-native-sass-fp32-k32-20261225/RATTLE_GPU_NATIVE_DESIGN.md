# Native Rattle GPU Compiler & ML Runtime Design (`rattle/compiler/backend/gpu/`)

**Target Repository:** `Marxist-Leninist/rattle-private` (with public clean-room mirror on `Marxist-Leninist/rattle`)
**Grounded in:** `rattle/compiler/backend/` (`dev` / `O3` / `baseline` MIR-to-x86-64 architecture), `rattle/experiments/gpu-sass-sm75/unified_verdict` (`rattle theorem -> typing -> verdict`), and `experiments/open-ml-monorepo-qualified-20261225`.

---

## 1. Architectural Goal: Collapse the 4-Tier GPU Trust Boundary to 1

Today's GPU ML workflows split Rattle across unproved seams:

| Tier | Architecture | External Unproved GPU Stages | Status |
|---|---|---:|---|
| 0 | Split Rust-dialect PTX emitter (`--unproved`) + `ptxas` + Python/PyTorch | 3+ | Legacy (`gpu-ptx-backend`) |
| 1 | Unified `verdict` PTX emitter + `ptxas` + CUDA driver | 2 | Intermediate |
| 2 | Split Rust-dialect SASS + Python `pack_cubin.py` + CUDA driver | 3 | Legacy (`gpu-sass-sm75`) |
| **3** | **Native `rattle verdict` Direct SASS + ELF64 `.cubin` + Open Driver** | **1** (driver/silicon) | **Prototype proved today (`native_sass_fp32`, 4 parallel FP32 kernels)** |

The native Rattle GPU backend extends `rattle/compiler/backend/` with a **first-class `gpu/` target sibling to `x86/`**, reusing Rattle's exact MIR, AnTT proof engine, and `rattle verdict` compilation pipeline — eliminating Python, PyTorch, `ptxas`, and proprietary compiler toolchains from the verified path.

---

## 2. Proposed Compiler Module Tree (`rattle/compiler/backend/gpu/`)

Mirrors `rattle/compiler/backend/x86/` directly:

```text
rattle/compiler/backend/
  x86/                         # Existing host x86-64 ISA, assembler, ELF64 linker
  gpu/                         # NEW: Native GPU compiler backend (sibling to x86/)
    ir/                        # Typed SSA GpuIr (Grid/Block/Warp/Lane, Global/Shared/Reg spaces)
      ops.rt                   # Core ops: S2R, ImadWide, Ldg/Stg, Lds/Sts, Fma/Fadd/Fmul/Fmnmx, BarSync, Shfl
      mask.rt                  # Formally proved attention/stencil index predicates (e.g. 2T causal mask)
      proofs/GpuIr.antt        # AnTT semantics: thread-index bounds, zero OOB, race-free barrier discipline
    verify/                    # Static proof obligations discharged by `rattle theorem`
      bounds.rt                # Parallel 1D/2D/tiled grid coverage, alignment, no u64 wraparound
      shared_mem.rt            # Shared-memory bank/stride bounds & bar.sync convergence
      numerical.rt             # FP32/BF16 finiteness, EDM denominator positivity, softmax stability
    lower/
      sm75_sass/               # Direct Turing sm_75 128-bit SASS encoder + ELF64 .cubin emitter (NO ptxas)
      sm86_sass/               # Direct Ampere sm_86 128-bit SASS encoder (RTX 3060 / A2000)
      ptx_fallback/            # Verified multi-SM PTX emitter (sm_75, sm_86, sm_89, sm_90) for complex fused kernels
    cubin/                     # Proved ELF64 CUDA container builder (.nv.info, .nv.constant0, 128B-aligned .text)
    runtime/                   # Zero-PyTorch native host launch & memory runtime
      cuda_driver.rt           # Thin FFI to libcuda.so.1 (cuModuleLoadData, cuMemAlloc, cuLaunchKernel)
      open_driver.rt           # Clean-room adapter target for LibreCUDA / Linux Nouveau / Nova IOCTLs
      tensor_arena.rt          # Deterministic bump/slab VRAM allocator (zero fragmentation, O(1) DiffusionBlocks arena)
```

---

## 3. Core Design Pillars

### Pillar A — Single-Source `#![dialect(Rattle)]` Kernels (`#[gpu_kernel]`)
Instead of string-templating PTX or maintaining parallel proof files, a single `#![dialect(Rattle)]` crate carries:
1. **The kernel body** in typed `GpuIr` (or a restricted subset of Rattle MIR annotated `#[gpu_kernel(arch = "sm_75", threads = 256)]`).
2. **The formal contracts** (`requires` / `ensures` checked by `rattle theorem` + `rattle typing`):
   - **Grid & Pointer Safety:** `blocks > 0`, `threads % 32 == 0`, `n <= blocks * threads`, 4-byte aligned non-null device pointers, `ptr + n * sizeof(T) <= u64::MAX`.
   - **Algorithmic Correctness Guards:** e.g., `can_attend_2t(T, q, k)` proving zero target leakage in DiffusionBlocks' `2T × 2T` causal mask, and `p_pass_breakeven(K, p, m)` proving exact FLOP/VRAM bounds.
   - **Container & ISA Bitfield Integrity:** non-colliding 128-bit SASS bitfield packing (`imm_word`, `const_word`, `fadd_neg_word`, `top_word`), 128-byte aligned `.text`, exact `EIATTR_EXIT_INSTR_OFFSETS`, exact `total_cubin_bytes`.
3. **Verdict Compilation (`rattle verdict`):** Compiles directly from `.theorem` MIR with **zero `--unproved`**, pinning the exact trusted FFI axioms in `.elf.axioms`.

### Pillar B — Dual Lowering: Direct SASS First, Proved PTX for Complex Kernels
- **Direct SASS/ELF64 `.cubin` (Tier 3, zero `ptxas`):**
  - Already demonstrated today in `native_sass_fp32` for **4 multi-thread parallel FP32 tensor kernels** (`rgpu_axpby_f32`, `rgpu_mul_add_f32`, `rgpu_relu_axpby_f32`, `rgpu_sqdiff_f32`), 100% byte-identical (`11,936 / 11,936` bytes) to `ptxas --gpu-name=sm_75 -O3`.
  - **Next SASS ISA milestones (in priority order):**
    1. **Looping + Accumulator SASS (`BRA` backward edges + `ISETP.LT`):** unlocks direct-SASS `RMSNorm`, `Softmax`, and `AdamW` without `ptxas`.
    2. **Shared Memory + Barrier SASS (`LDS`, `STS`, `BAR.SYNC`):** unlocks direct-SASS `16×16` tiled FP32 GEMM (`367+ GFLOP/s` on GTX 1660 SUPER) and Flash-style fused causal attention.
    3. **Warp Shuffle (`SHFL.SYNC.BFLY`) + `HMMA`/`IMMA` Tensor Cores (`sm_75` / `sm_86`):** unlocks native Tensor Core FP16/BF16 matmul and warp-level reductions.
    4. **Ampere `sm_86` Table:** reuse the identical `GpuIr` + `cubin` proofs, swapping only opcode/control-word tables for RTX 3060 / A2000.
- **Verified PTX Emitter (Tier 1, fallback while SASS ISA expands):**
  - Lowers the exact same proved `GpuIr` to PTX for `16×16` tiled GEMM (`fwd`, `dX`, `dW`), fused RoPE/Attention, and fused `AdamW`, keeping bit-exact parity against PyTorch CUDA FP32.

### Pillar C — Zero-PyTorch Native ML Execution Engine (`tensor_arena.rt`)
To run full LLM / DiffusionBlocks training with **zero Python & zero PyTorch**:
1. **Static Tape Autograd (`TapeOp`):** Fixed-capacity forward/backward operator graph compiled in Rattle:
   - `Gemm` (`fwd`, `dX`, `dW`) → Rattle `sm_75` tiled kernel.
   - `Axpby / Residual / EDM Blend / Euler Step / AdaLN / SqDiff` → **verdict direct-SASS `.cubin`**.
   - `CausalAttn2T` (with Rattle-proved `can_attend_2t` mask), `RmsNorm`, `Rope`, `CrossEntropy`, `AdamW`.
2. **Block-Local Arena Allocation:** Pre-allocates a single contiguous VRAM slab per active DiffusionBlock (`O(1)` activation memory proved independent of recurrence depth `K`), resetting the bump offset in `O(1)` at every step with zero `cudaMalloc` churn.
3. **Open-Driver Portability Path:** Abstract the 6 driver primitives (`ctx_init`, `mem_alloc`, `memcpy_h2d`, `memcpy_d2h`, `load_cubin`, `launch_grid`) behind one minimal Rattle trait so the host runtime can target:
   - **Today:** `libcuda.so.1` / `nvcuda.dll` (immediate hardware execution on GTX 1660 SUPER, RTX 2060S, RTX 2080 Ti, GTX 1650, MSI RTX 2060).
   - **Next (Open Stack):** **LibreCUDA** command-queue submission and **Linux Nova / Nouveau** DRM IOCTLs (leveraging `experiments/open-ml-monorepo-qualified-20261225`), replacing even NVIDIA's closed userspace driver over time.

---

## 4. Phased Delivery Roadmap

| Phase | Deliverable | Proof Scope | Hardware Gate |
|---|---|---|---|
| **Phase 1 (Done Today)** | `native_sass_fp32` (`rattle verdict` direct `sm_75` parallel FP32 SASS: 4 kernels + parallel grid guard) + `dblock_causal_proof` (`2T` causal mask + `p`-pass break-even) | `rattle theorem` + `typing` + `verdict`, 8/8 mutants rejected, 4/4 `ptxas` byte-exact | Physical GTX 1660 SUPER (`0.00e+00` diff on 1M FP32 elements + live inside `K=16` training) |
| **Phase 2 (Next)** | Direct-SASS loop + `BAR.SYNC` + `LDS`/`STS` (`AdamW`, `RMSNorm`, `16×16` tiled GEMM in `rattle verdict`) + native C/Rattle host runner (zero Python/PyTorch) | Proved loop termination, shared-mem bounds, barrier convergence | GTX 1660 SUPER (`sm_75`) & RTX 2060S full byte-LM training without PyTorch |
| **Phase 3** | Multi-SM lowering (`sm_86` Ampere + `HMMA` Tensor Cores) + `rattle build --target=gpu-sm75` CLI integration inside `rattle/compiler/backend/gpu/` | Unified MIR-to-`GpuIr` refinement theorem | Physical Turing + Ampere fleet |
| **Phase 4** | Open-driver backend (LibreCUDA / Linux Nova DRM IOCTLs) wired to `tensor_arena.rt` | Memory-safety & command-ring bounds | Bare-metal Linux NVIDIA GPU without proprietary CUDA toolkit |
