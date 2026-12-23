# Rattle GPU PTX Backend + Loyal 6GB TQ1_0 / `explicit-post` Hadamard (`rattle/experiments/gpu-ptx-backend`)

Pure-Rattle GPU PTX 7.5+ backend and CPU reference implementation supporting **Loyal 6GB's rotated ternary `TQ1_0` weights** and **`explicit-post` normalized Sylvester Walsh-Hadamard sign rotation** (`W_f = W * H * D`, so `W * x = W_f * (D * (H * x))`), matching `LoyalAI/loyal-6gb` `llama-cpp-explicit-post.patch` (on `llama.cpp` commit `1f1e6cb26a478c772d8d1c1d456f62ecd1a3be6c`).

## What is proved vs. tested (honest boundary)

| Layer | Status | Evidence |
|---|---|---|
| `src/verify.rt` + `proofs/Lib.antt` | **Formally proved (`rattle theorem` + `rattle typing`)** | 16 `#[total]` `#![dialect(Rattle)]` functions (`grid_blocks`, `global_tid_in_bounds`, `shared_byte_offset`, `warp_shfl_delta_valid`, `tile_shared_bytes`, `tq1_0_row_bytes`, `tq1_0_byte_offset`, `tq1_0_trit_index`, `tq1_0_pow3`, `tq1_0_trit_u8`, `tq1_0_lane_b1`, `tq1_0_lane_b3`, `tq1_0_lane_n3`, `hadamard_block_valid`, `fwht_pair_lo`, `sign_code_valid`) passed `RC=0` against pinned core contracts; 6/6 deliberate negative mutants rejected (`rc=1`). |
| `src/cpu.rt` | **Pure-Rattle CPU reference (verified exact)** | Compiled natively by Rattle (`--unproved --baseline`); `./out/rattle-ptx-emit --cpu-test` passed: `tq1_0_roundtrip=256/256`, `lane_equiv=256/256`, `dq_max_err=0`, `hadamard_err=0`, `fwht_inv_err=0`, `mmv=[-1, 0.5]`. |
| `src/lib.rt` + `src/main.rt` (`rattle-ptx-emit`) | **Compiled natively by Rattle (`--unproved --baseline`)** | Structured Rattle GPU IR + PTX 7.5+ emitter targeting `sm_75` (RTX 2060) and newer architectures. |
| Emitted PTX (`kernels_sm75.ptx`) | **3 prior kernels hardware-tested on RTX 2060; 3 new kernels emitted & PTX-audited** | Original 3 kernels (`saxpy_fma`, `block_warp_reduce_sum_u32`, `matmul_tiled_f32`) verified bit-exact on RTX 2060 `sm_75`. New 3 kernels (`dequantize_block_tq1_0`, `mul_mat_vec_tq1_0_f32`, `hadamard_explicit_post_f32`) are emitted cleanly (460 lines PTX 7.5+ for `sm_75`); run `python3 run_cuda.py out/kernels_sm75.ptx` on an NVIDIA host to JIT-test them on silicon. |

No formal AnTT model of PTX, NVIDIA's `ptxas`/driver JIT, or GPU hardware exists yet; the AnTT proof covers the Rattle arithmetic/bounds/warp-lane/Hadamard invariants in `src/verify.rt`, not PTX lowering or device execution.

## Kernels emitted by `rattle-ptx-emit`

1. `saxpy_fma` — 1D grid-indexed `y[i] = fma.rn.f32(alpha, x[i], y[i])` with bounds guard.
2. `block_warp_reduce_sum_u32` — Multi-block reduction using 5-stage `shfl.sync.down.b32`, `.shared`, `bar.sync 0`, `atom.global.add.u32`.
3. `matmul_tiled_f32` — 16×16 `.shared`-memory tiled GEMM with `bar.sync 0` and `fma.rn.f32`.
4. `dequantize_block_tq1_0` — 256-thread/block `TQ1_0` unpacker (`qs[0..47]` + `qh[0..3]` + `cvt.f32.f16` scale at byte 52).
5. `mul_mat_vec_tq1_0_f32` — Warp-coalesced mat-vec (4 warps/block, 8 elements/lane matching patch `mul_mat_vec_tq1_0<1,1>`, 5-stage `shfl.sync.bfly.b32` reduction).
6. `hadamard_explicit_post_f32` — Power-of-two normalized Sylvester Walsh-Hadamard transform `H * x` in `.shared` memory with `bar.sync 0` per butterfly stage, followed by elementwise sign multiplication `D * (H * x)`.

## Reproducing

```sh
# 1. Prove src/verify.rt with Rattle theorem + typing (and verify all 6 mutants rejected)
python3 prove.py

# 2. Compile the Rattle-native PTX emitter + pure-Rattle CPU reference
bash build.sh out/rattle-ptx-emit

# 3. Run the pure-Rattle CPU exactness verification suite
./out/rattle-ptx-emit --cpu-test

# 4. Generate PTX 7.5+ for sm_75 (RTX 2060)
./out/rattle-ptx-emit sm_75 > out/kernels_sm75.ptx
```

## Verified digests (2026-12-23)

| Artifact | SHA-256 |
|---|---|
| `src/verify.rt` | `b612b40056d8c39bff6d06b0450290879d8787f6b6e2aa66c9c9f88a592f0547` |
| `src/lib.rt` | `b57c278c9ebca57a0d9f38e64cf1d486446e116736cd13129041843a1de5c9bb` |
| `src/cpu.rt` | `501e354618d8d8e15e22ac73b676b50bd3198c349e1f8a8a2b73ac8678f4a556` |
| `src/main.rt` | `ddf4b3c9eef09d2f915d4c2a272deacfba509e4d30d2b3c08c03c3fb8d62dcff` |
| `proofs/Lib.antt` | `43f3d7c589500e58bf01e9d2353eab6c044a94ee799bfd5544b8b2b00c302230` |
| `verify.theorem` | `6e1f66038cfa69222c30e2f0f1b11fd9819520f90c08a25ac972b8fbd18e9e26` |
| `verify.typing` | `45c54626b217e29117b7c7275a32a043eb327fee49cfe2cccbd7ec20d4454a60` |
| `prove.py` | `30f9245e924f56e4a8e72017598a3e2459b5236236291615a1ef3266b9391788` |
| `out/rattle-ptx-emit` | `67759b2d91063bf3a27acf9a48e661a14426f3113b9f6379d11cc1845ee3d657` |
| `out/kernels_sm75.ptx` | `e5d2263940d7ec855b5275272dcb48cf7811dc370381abd9992e47f44ad8ac87` |
