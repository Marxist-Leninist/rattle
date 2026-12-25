# Open-ML/GPU Monorepo Qualification & Core Neural/PTX Kernels (2026-12-25)

Branched cleanly from `experiments/open-ml-monorepo-20261225` (preserving all 14 pinned upstream gitlinks in `third_party/open_stack/` and `.gitmodules`; `main` and `experiments/open-ml-monorepo-20261225` untouched).

## 1. Qualified Rank-4 Broadcast Kernel (`open-tensor/`)
- **Native Rattle `-O3 --no-fallback`:** `broadcast.rt` compiled cleanly (`0.41 s`, `37.5 MiB` peak RSS).
- **PyTorch 2.10 Reference Oracle (`qualify.py`):** **204/204** forward + backward test cases passed (`4,385,834` FP32 words, `459` bit-exact tensors, `max_abs = 0.01324` on the 1,048,576-element reduction within `rtol=3e-5`) and **5/5** malformed-geometry controls rejected without mutating output.
- **Formal Rattle Proofs (`Bounds.rt`):** Fixed AnTT disjunction syntax (`(adim ≡ 1) ⊎ (adim ≡ dim)`); `rattle theorem` (`exit=0`) and `rattle typing` (`exit=0`) passed for `offset_axis`, `packed32`, `row32`, and **2/2** negative mutants (`mutation-axis.rt`, `mutation-index.rt`) were semantically rejected (`exit=1`).

## 2. Core Neural Ops & Native Rattle `sm_75` PTX GPU Emitter (`core-nn/`)
- **Formal Geometry & GPU Grid Proofs (`CoreNNBounds.rt`):** 5 `#[total]` contracts (`gemm_idx`, `gemm_tile_elem`, `xent_target_idx`, `gpu_grid_blocks`, `gpu_global_tid`) passed `rattle theorem` + `rattle typing` (`exit=0`); **4/4** targeted negative mutants rejected (`exit=1`).
- **Pure-Rattle `-O3 --no-fallback` CPU Neural Suite (`core_nn.rt`, zero C/libm fallback):** All 8 ops verified against PyTorch 2.10 (`qualify_core_nn.json`):
  - `rattle_gemm_fwd` / `rattle_gemm_bwd` (SIMD `f32x4` FMA, 5 shapes): `max_abs = 1.53e-5`
  - `rattle_rmsnorm_fwd` / `rattle_rmsnorm_bwd` (4 shapes): `max_abs = 5.72e-6`
  - `rattle_softmax_fwd` / `rattle_softmax_bwd` (pure `#![no_std]` Cody-Waite `expf`, 4 shapes): `max_abs = 1.55e-6`
  - `rattle_xent_fwd_bwd` (pure `#![no_std]` `expf`/`lnf`, 3 shapes): `max_abs = 9.54e-7`
  - `rattle_adamw_step` (4,096 params, 5 steps vs `torch.optim.AdamW`): `max_abs = 4.77e-7`
  - **4/4** invalid-input controls rejected cleanly.
- **Pure-Rattle NVIDIA `sm_75` PTX Emitter (`ptx_emit.rt` → `rattle_openml_sm75.ptx`):** Assembled with `ptxas -arch=sm_75 -O3` (**0 bytes stack frame, 0 register spills across all 4 kernels**) and executed directly via NVIDIA Driver API (`libcuda.so.1`, zero cuBLAS/PyTorch kernels) on a physical **NVIDIA GeForce GTX 1660 SUPER** (`vast_qual_receipt.json`):
  - `rattle_gpu_broadcast_binop`: **16/16 bit-exact** (`max_abs = 0.0`), `221.35 µs` / 1M elems (**4.74B elem/s**)
  - `rattle_gpu_gemm_fwd`: 3 shapes, `max_abs = 4.20e-5`, `107.38 µs` at `256×256×256` (**312.5 GFLOP/s** direct global PTX)
  - `rattle_gpu_rmsnorm_fwd`: 3 shapes, `max_abs = 5.72e-6`, `294.58 µs` at `1024×768`
  - `rattle_gpu_adamw_step`: 1,048,576 params × 5 steps, `max_abs = 9.54e-7`, `101.07 µs` (**290.51 GB/s** effective VRAM bandwidth)

## 3. MicroGPT Blood vs Rattle Qualification (`microgpt/` + `vast_qual_receipt.json`)
- **Formal Index Bounds (`microgpt/Bounds.rt`):** Fixed spec operator spacing; all 5 `#[total]` functions (`prefix_start`, `interleave`, `packed_head`, `packed_fc`, `padded_vocab`) passed `rattle theorem` + `rattle typing` (`exit=0`) with **3/3** targeted negative mutants rejected (`exit=1`).
- **Paired Idle-CPU Benchmark (AMD Ryzen 5 5600, pinned core 2, 9 randomized-order rounds × 5,000,000 tokens = 135M tokens, 27/27 exact checksum `2536159402753584110`, 432/432 bit-exact logits):**
  - **Blood 0.0.22 (`--opt 3 --lto full`):** median `976.85 ms` → **5.12M tok/s** (IQR `5.09M–5.12M`)
  - **Rattle `-O3 --no-fallback`** (`ulimit -v 12 GiB`, actual peak RSS `92 MiB`): median `1,065.57 ms` → **4.69M tok/s** (IQR `4.68M–4.70M`, **91.7% of Blood**, **6.49× faster than Rattle default**)
  - **Rattle `default`:** median `6,918.02 ms` → **0.72M tok/s** (IQR `0.722M–0.723M`)
