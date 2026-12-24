# Rattle Transformer Space/I/O Complexity Proofs & Fused Training Kernels (CPU AVX2+FMA & Turing `sm_75` GPU)

Built directly for Scott's live 906B Transformer architecture (`agillm_lor.py` + `faa364_windows.py`: `RMSNorm`, MoE `ReLU^2 -> RMSNorm`, `QK-Norm + RoPE`, and hybrid RAM/disk segmented activation checkpointing).

---

## 1. Formal Space, I/O & Machine-Step Proofs (`TransformerSpaceIO.antt` + `main.rt`)

Verified end-to-end via `rattle theorem` -> `rattle typing` -> `rattle verdict` (native `bench.elf` exits `42`), with **4/4 negative mutants rejected** (`rc=1`):

- **`TransformerSpaceIO.antt`** (unbounded `Nat` + `RattleAssembly.Machine`):
  - `unfused-aux-space-not-big-o-fused`: proves `ReLU^2 -> RMSNorm` saved auxiliary activation space drops from `3*FF*N` (`Theta(N*FF)`) to `N` (`Theta(N)` -- `O(1)` per row).
  - `naive-ckpt-space-not-big-o-segmented`: proves `faa364_windows.py` segmented checkpointing (`L = k*k, S = k`) drops space from `Theta(L)` (`k^2`) to `Theta(sqrt(L))` (`3k`) with linear `2*k^2` forward compute.
  - `fused-io-exact-ratio`, `fused-io-strict-saving`, `fused-io-less-than-half-unfused`: proves DRAM/HBM traffic drops from `10*N*FF` to `4*N*FF` (`2.5x` reduction).
  - `fused-accum-is-least-steps` & `fused-accum-halves-steps`: `RattleAssembly.Machine` `LeastSteps 2` optimality.
- **`main.rt`** (`#[total]`): `checkpoint_budget_exact`, `relu2_rmsnorm_io_bytes`, `qknorm_rope_io_bytes`, `relu2_gate_zero` (checked on exact 906B Step #10,322 byte counts).
- **4/4 mutants rejected:** `mutant_ckpt_spill.rt`, `mutant_io_bytes.rt`, `mutant_relu2_gate.rt`, `TransformerSpaceIOBad.antt`.

---

## 2. CPU Fused Transformer Training Kernels (`tf_kernels.rt`: `core::simd::f32x8` + FMA + `simd_swizzle!`)

Measured on `geth` (Skylake Xeon, forward + backward medians, `max_abs_err <= 3.43e-5` vs `torch.autograd`):

| Kernel & Shape | Rattle `f32x8`+FMA | `gcc -O3` | `gcc -O3 -march=native` | `gcc -O3 -march=native -ffast-math` | PyTorch 1t | PyTorch 16t |
|---|---:|---:|---:|---:|---:|---:|
| `RMSNorm [256, 8192]` | **5.78 ms** | 10.91 ms (1.89x) | 10.78 ms (1.86x) | 5.72 ms (0.99x) | 86.27 ms (14.9x) | 91.64 ms (15.9x) |
| `ReLU^2 -> RMSNorm [256, 32768]` | **22.09 ms** | 245.28 ms (11.1x) | 41.96 ms (1.90x) | 22.66 ms (**1.03x**) | 730.84 ms (33.1x) | 251.05 ms (11.4x) |
| `QK-Norm + RoPE [64, 512, 128]` | **10.30 ms** | 15.70 ms (1.52x) | 15.14 ms (1.47x) | 9.65 ms (0.94x) | 227.15 ms (22.0x) | 209.67 ms (20.4x) |

### Exact Retired x86-64 Instructions (`ptrace(PTRACE_SINGLESTEP)`, overhead subtracted)

| Kernel & Shape | Rattle `f32x8`+FMA | `gcc -O3` | `gcc -O3 -march=native` | `gcc -ffast-math` |
|---|---:|---:|---:|---:|
| `RMSNorm [4, 256]` | **4,084** | 15,275 (3.74x) | 8,246 (2.02x) | 4,584 (**1.12x**) |
| `ReLU^2 -> RMSNorm [4, 256]` | **6,009** | 52,963 (8.81x) | 9,770 (1.63x) | 5,600 (0.93x) |
| `QK-Norm + RoPE [2, 8, 128]` | **16,292** | 31,324 (1.92x) | 17,412 (1.07x) | 11,813 (0.73x) |

---

## 3. Real Turing `sm_75` GPU Execution (`emit_tf_ptx.rt` -> `tf_kernels_sm75.ptx` on GTX 1660 SUPER)

Rattle natively emits `tf_kernels_sm75.ptx` (14,532 B), assembled by `ptxas -arch=sm_75 -O3 -v` with **0 bytes spill** (20-38 registers, 8-32 B smem) and executed via CUDA Driver API (`libcuda.so.1`) at real 906B shapes (`torch.cuda.Event` 21-iter medians):

| 906B Kernel & Shape | Rattle `sm_75` | PyTorch CUDA 2.9.1 | Speedup | Peak Extra VRAM (Rattle vs PyTorch) | Max Abs Err |
|---|---:|---:|---:|---:|---:|
| `ReLU^2 -> RMSNorm [512, 32768]` | **1.987 ms** | 10.065 ms | **5.07x** | **128.13 vs 512.12 MiB (-384.0 MiB)** | `4.96e-5` |
| `QK-Norm + RoPE [64, 2048, 128]` | **1.593 ms** | 15.535 ms | **9.75x** | **128.50 vs 385.00 MiB (-256.5 MiB)** | `1.43e-6` |

---

## 4. End-to-End Multi-Step 906B-Block AdamW Transformer Training Parity

- **Turing GTX 1660 SUPER (20 steps, `D=1024, H=8, hd=128, FF=4096, L=2, B=2, T=512`, full model with GEMMs + SDPA + CE + AdamW):**
  - **`1,252.39 ms` vs `1,407.77 ms` (`1.124x` end-to-end speedup)**, **`236.24 vs 317.36 MiB` peak extra VRAM (`-81.12 MiB` / `-25.6%`)**, max loss diff `4.77e-7`, final weight rel L2 `9.16e-8`.
- **`geth` CPU (12 steps, `D=512, H=4, hd=128, FF=2048, L=2, B=2, T=128`, 1 thread):**
  - **`3,019.52 ms` vs `3,989.93 ms` (`1.321x` end-to-end speedup)**, max loss diff `9.54e-7`, final weight rel L2 `9.26e-8`.

## Honest Proof Boundary

`main.rt` and `TransformerSpaceIO.antt` are fully verified via `rattle theorem` + `rattle typing` + `rattle verdict` (`bench.elf` exits `42`), rejecting 4/4 mutants. The C-ABI shared libraries (`tf_kernels.so`, `emit_tf_ptx.so`) use `rattle link --unproved` against prebuilt `core.rto` and are qualified by runtime parity, `ptrace` instruction counts, `ptxas` assembly, CUDA Event timing, peak VRAM measurement, and multi-step training parity.

## Reproduce

```bash
./build.sh
python3 verify_parity.py
```
