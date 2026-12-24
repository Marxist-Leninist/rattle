# Single-Source Unified Code + Math Proof Rattle GPU PTX Compiler (`sm_75`)

Branch: `experiments/gpu-ptx-unified-codeproof-sm75-20261224`

## Why This Exists

Earlier `gpu-ptx-backend` releases separated the **executable PTX emitter** (unproved `#![dialect(Rust)]` files compiled with `rattle build --unproved`) from the **formal mathematical proof** (disconnected `#![dialect(Rattle)]` `*_verify.rt` mirror files). Under that split architecture, modifying a kernel stride, block count, or guard in the emitter did **not** break the proof.

This package eliminates that split for all four production 567,040-parameter weighted dyadic + AdamW CUDA kernels (`sm_75`):

- **One single `#![dialect(Rattle)]` source file** ([`src/main.rt`](src/main.rt)) contains **both** the formal `#[total]` mathematical proofs (kernel geometry, strict causality, same-batch/same-channel isolation, reverse-gather inverse duality, race-free 1,024-thread tap-weight injectivity, exact 567,040 = 2,215 × 256 AdamW CTA cover, and RoPE Q/K/V isolation + algebraic inverse rotation) **and** the actual `sm_75` PTX code generator.
- Every numeric immediate emitted into every PTX instruction (`2097153`, `32768`, `8192`, `256`, `128`, `127`, `4`, `tap_delay(k)`, `delay_elem_stride(d)`, `tap_weight_offset(k)`, `bwd_guard_limit(d)`, `1024`, `567040`, `2215`, `10001`) is produced at runtime by calling the proved `#[total]` functions directly.
- The native Linux executable (`unified_gpu_ptx.elf`) is compiled **directly from the proved `.theorem` MIR via `rattle verdict`** — **zero `--unproved` build step** and **zero separate Rust emitter copy**.

## Verified End-to-End Chain

1. **Formal Proof & Verdict Compilation** (`scripts/prove_and_emit_verdict.sh`):
   - `rattle contracts -> theorem -> typing` on minimal `src/core.rt`: **PASS**
   - `rattle theorem -> typing -> verdict` on `src/main.rt` (compiled in 30 s, zero `--unproved`): **PASS**
   - Single audited foreign axiom recorded verbatim in `unified_gpu_ptx.elf.axioms`: `unified_gpu_ptx::putchar` (`fn(u32) -> u32`).
2. **Byte-for-Byte PTX & `sm_75` Cubin Identity** (executing `./unified_gpu_ptx.elf` → `ptxas -v --gpu-name=sm_75`):

| Kernel | Verdict `.ptx` Bytes | Verdict `.ptx` SHA-256 | `ptxas sm_75` `.cubin` SHA-256 | Spill | Byte-Identical to Prod |
|---|---:|---|---|---:|---|
| `dyadic_weighted_fwd_sm75` | 4,218 | `7deda3a3a6a8e205...` | `2dc797482b74e7ca...` | 0 B | **YES (exact)** |
| `dyadic_weighted_bwd_sm75` | 8,324 | `9f5665260bd2e0a0...` | `ac07b0e6db6d69c5...` | 0 B | **YES (exact)** |
| `dyadic_tap_grad_sm75` | 2,385 | `bb0a4683bb89801f...` | `f7b69f5889439371...` | 0 B | **YES (exact)** |
| `adamw_weighted_sm75` | 4,086 | `0e0727802b0a99f0...` | `1ae636c11acf1f10...` | 0 B | **YES (exact)** |

3. **Fail-Closed Single-Source Coupling (7/7 Mutants Rejected Live)**:
   Mutating any emitting function inside `src/main.rt` directly causes `rattle theorem` to exit `1`, emit zero `.theorem` file, and prevent `rattle verdict` from producing an executable:
   - `m1_delay_stride`: `{ d * width_channels() }` → `{ (d - 1) * width_channels() }` (**REJECTED**, `delay_elem_stride`)
   - `m2_tap_offset`: `{ k * width_channels() }` → `{ k * (width_channels() + 1) }` (**REJECTED**, `tap_weight_offset`)
   - `m3_bwd_guard`: `{ seq_len() - d }` → `{ seq_len() + 1 - d }` (**REJECTED**, `bwd_guard_limit`)
   - `m4_adamw_blocks`: `{ n / cta_threads() }` → `{ n / cta_threads() - 1 }` (**REJECTED**, `adamw_grid_blocks`)
   - `m5_max_n_excl`: `{ max_batch() * batch_stride() + 1 }` → `{ max_batch() * batch_stride() }` (**REJECTED**, `max_n_excl`)
   - `m6_tap_delay_table`: `else { 128 }` → `else { 256 }` (**REJECTED**, `tap_delay`)
   - `m7_rope_inv_sign`: `3 * yp - 4 * xp` → `3 * yp + 4 * xp` (**REJECTED**, `rope_inv_y_345`)

4. **Physical RTX 2060 Hardware Parity** (`receipts/rtx2060_verdict_parity_receipt.json`):
   The four freshly verdict-emitted `.cubin` files were staged to an isolated directory on the MSI GP65 (NVIDIA GeForce RTX 2060 6 GiB, `sm_75`), SHA-256 verified on Windows, and executed directly by `weighted-bench-msi.exe --verify-parity` (peak VRAM 329 MiB, max 52 °C):

| Mode | Pass | `|Δ BPB|` (CPU vs RTX 2060) | `grad relL2` | `param relL2` | Verdict Rattle Launches (fwd/bwd/tg/adam) |
|---|---|---:|---:|---:|---|
| `dyadic` | **PASS** | `3.97e-8` | `2.79e-7` | `5.22e-7` | `4 / 4 / 4 / 1` |
| `rope_transformer` | **PASS** | `6.54e-8` | `2.50e-7` | `1.33e-6` | `0 / 0 / 0 / 1` |
| `rope_hybrid_ddad` (#1) | **PASS** | `2.77e-8` | `2.79e-7` | `1.15e-6` | `3 / 3 / 3 / 1` |
| `rope_hybrid_dada` | **PASS** | `4.03e-8` | `2.68e-7` | `5.59e-7` | `2 / 2 / 2 / 1` |

## Honest Scope & Trusted Boundary

- **Formally proved by Rattle (`theorem` + `typing` + `verdict`):** All `#[total]` contracts and termination invariants inside `src/core.rt` and `src/main.rt`, including that `main()` terminates with `result == 0`, calls only proved arithmetic/index/offset generators, and preserves all memory-bound, causality, non-aliasing, and algebraic invariants on the MIR of the exact binary that emits the PTX.
- **Explicitly unproved / trusted external boundary:**
  1. Single libc FFI axiom listed in `unified_gpu_ptx.elf.axioms`: `putchar(u32) -> u32`.
  2. The Rattle compiler backend, x86-64 system linker, and host libc.
  3. NVIDIA `ptxas --gpu-name=sm_75`, CUDA driver, and physical RTX 2060 hardware.
  4. The surrounding CUDA C++ neural graph (`neural_rope.cu`) and PTX opcode semantics (e.g., string-level spelling of PTX mnemonics is verified by byte-exact SHA-256 parity and physical RTX 2060 execution rather than a formal PTX ISA denotational semantics).
