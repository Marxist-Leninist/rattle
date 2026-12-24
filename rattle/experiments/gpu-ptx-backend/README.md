# Rattle GPU PTX Backend + Loyal 6GB TQ1_0 / `explicit-post` Hadamard (`rattle/experiments/gpu-ptx-backend`)

Pure-Rattle GPU PTX 7.5+ backend and CPU reference implementation supporting **Loyal 6GB's rotated ternary `TQ1_0` weights** and **`explicit-post` normalized Sylvester Walsh-Hadamard sign rotation** (`W_f = W * H * D`, so `W * x = W_f * (D * (H * x))`), matching `LoyalAI/loyal-6gb` `llama-cpp-explicit-post.patch` (on `llama.cpp` commit `1f1e6cb26a478c772d8d1c1d456f62ecd1a3be6c`).

## What is proved vs. tested (honest boundary)

| Layer | Status | Evidence |
|---|---|---|
| `src/verify.rt` + `proofs/Lib.antt` | **Formally proved (`rattle theorem` + `rattle typing`)** | 17 `#[total]` `#![dialect(Rattle)]` functions (`grid_blocks`, `global_tid_in_bounds`, `shared_byte_offset`, `warp_shfl_delta_valid`, `tile_shared_bytes`, `tq1_0_row_bytes`, `tq1_0_byte_offset`, `tq1_0_trit_index`, `tq1_0_pow3`, `tq1_0_trit_u8`, `tq1_0_lane_b1`, `tq1_0_lane_b3`, `tq1_0_lane_n3`, `hadamard_block_valid`, `gpu_hadamard_width_valid`, `fwht_pair_lo`, `sign_code_valid`) passed `RC=0` against pinned core contracts; 8/8 deliberate negative mutants rejected (`rc=1`). |
| `src/cpu.rt` | **Pure-Rattle CPU reference (verified exact)** | Compiled natively by Rattle (`--unproved --baseline`); `./out/rattle-ptx-emit --cpu-test` passed: `tq1_0_roundtrip=256/256`, `lane_equiv=256/256`, `dq_max_err=0`, `hadamard_err=0`, `fwht_inv_err=0`, `mmv=[-1, 0.5]`. |
| `src/lib.rt` + `src/main.rt` (`rattle-ptx-emit`) | **Compiled natively by Rattle (`--unproved --baseline`)** | Structured Rattle GPU IR + PTX 7.5+ emitter targeting `sm_75` (RTX 2060) and newer architectures. |
| Emitted PTX (`kernels_sm75.ptx`) | **3 prior kernels hardware-tested on RTX 2060; 3 new kernels emitted & PTX-audited** | Original 3 kernels (`saxpy_fma`, `block_warp_reduce_sum_u32`, `matmul_tiled_f32`) verified bit-exact on RTX 2060 `sm_75`. New 3 kernels (`dequantize_block_tq1_0`, `mul_mat_vec_tq1_0_f32`, `hadamard_explicit_post_f32`) are emitted cleanly (PTX 7.5+ for `sm_75`); run `python3 run_cuda.py out/kernels_sm75.ptx` on an NVIDIA host to JIT-test them on silicon. |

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
# 1. Prove src/verify.rt with Rattle theorem + typing (and verify all 8 mutants rejected)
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
| `src/verify.rt` | `0225fd474de432522f8bd4ea669a3ad21e0d1f6e0b117000c0ad1873c018732b` |
| `src/lib.rt` | `51def4f4865f8d5aadcb9708437963e8c1326ec2a7ce59ca8e8c2439fe9515e2` |
| `src/cpu.rt` | `9ac82a21136f1a791e760039b5e69acb1e6c42ed3c109fd36afe39871d1a7150` |
| `src/main.rt` | `ddf4b3c9eef09d2f915d4c2a272deacfba509e4d30d2b3c08c03c3fb8d62dcff` |
| `proofs/Lib.antt` | `43f3d7c589500e58bf01e9d2353eab6c044a94ee799bfd5544b8b2b00c302230` |
| `verify.theorem` | `d9bf6070321ecabaea2499cec68aa515596832ea4b04b624cc3afc1bba3d8045` |
| `verify.typing` | `21a0990f4651423a1f9d6f4daf58c0c3e04c0f1470f0ffee4d7d28b366133fbb` |
| `prove.py` | `6850b8630865033a593289f2647e3f357e3132c67cde92453c54115b63a10f02` |
| `out/rattle-ptx-emit` | `3c00d7c2c0c44c43159ca7914adf1519a3546ca4b533134ea06c961dd087e5e4` |
| `out/kernels_sm75.ptx` | `1236a7dab1fb2e3404017c1e6c51fce9a584a44f7cd586f9e54f42a3643c9644` |

## Exact Hadamard launch-width gate

Previously the CPU validator accepted even non-powers such as 6, although the
FWHT loop assumes power-of-two widths at every stage. The revised CPU predicate
proves acceptance for each power of two up to 65,536 and rejection in every gap
(and zero or above the bound). The separate GPU predicate admits exactly nine
widths (1 through 256). Shape checks reject unequal activation, sign and output
lengths before writes. The emitted PTX uniformly exits invalid widths before
accessing buffers or reaching barriers. Callers must still reject invalid
inputs, since the kernel does not return an error flag.

Native theorem + typing passed; all eight contract mutants rejected, including
6 on CPU and 512 on GPU. The native CPU reference checked 65,539 width inputs
per predicate against a bitwise oracle and retained the original TQ1_0 and FWHT
tests. The emitted PTX static checker verifies its nine allowed widths, 3,586
lane/stage partner checks, and three structural negative controls:

```sh
python3 check_hadamard_guard.py out/kernels_sm75.ptx
```

The exact guarded Hadamard kernel was subsequently JIT-compiled and executed
on a physical RTX 2060 (sm_75, CUDA Driver API version integer 13030) on
2026-12-23. All nine valid widths 1 through 256 passed 1,022 exact output
values across two rows. Invalid widths 0, 3, 6, 12, 255, 257 and 512 left
7,168 output sentinels exactly untouched. The independent dense Walsh parity
oracle used exact quarter-integer inputs with binary32 normalization. No
checkpoint was loaded. This is physical execution evidence for the Hadamard
kernel only, not a formal PTX execution proof or an end-to-end model benchmark.

```sh
# Windows, NVIDIA driver and Python only, exact pinned emitted module
python test_guard_gpu.py out/kernels_sm75.ptx
```

The TQ1_0 dequantize and matvec kernels still require their own hardware tests.

## Dyadic CUDA kernel and multilingual host ABI

See [DYADIC.md](DYADIC.md) for the sm75 dyadic causal mixer, actual physical GPU evidence, and C/C++/Rust/Python CUDA Driver API interoperability.
