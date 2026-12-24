# Single-Source Unified Code + Math Proof Direct `sm_75` SASS & ELF64 CUDA `.cubin` Compiler

Branch: `experiments/gpu-sass-unified-codeproof-sm75-20261224`

## What This Eliminates

Previously, the direct `sm_75` SASS experiment (`experiments/gpu-sass-sm75-20261224`) had **three** unproved seams:
1. `src/main.rt` was an unproved `#![dialect(Rust)]` binary built with `rattle build --unproved`.
2. `src/encoding.rt` was a disconnected `#![dialect(Rattle)]` proof file.
3. `pack_cubin.py` was an unproved 119-line Python script wrapping SASS words into a 2,472-byte CUDA ELF64 `.cubin`.

This package collapses **all three** into **ONE single `#![dialect(Rattle)]` source file** ([`src/main.rt`](src/main.rt)), compiled directly from its proved `.theorem` MIR via **`rattle theorem -> typing -> verdict`** (**zero `--unproved`**, **zero PTX**, **zero `ptxas`**, **zero Python ELF packer**), and expands the verified direct `sm_75` ISA from 2 scalar kernels to **5** (`store_u32`, `add_u32`, `xor_u32`, `and_u32`, `mul_u32`) plus the built-in proved launch guard (`mode == 99`).

## Formally Proved Invariants Inside `src/main.rt`

- **Turing `sm_75` 128-bit SASS encoding:** `imm_word` (`MOV`, `IADD3`, `LOP3.LUT`, `IMAD`), `const_word`, `top_word`, `lop3_top_body` (proving 8-bit `LOP3.LUT` truth tables `0x3c` = XOR and `0xc0` = AND occupy bits `[8..15]` cleanly without colliding with surrounding fields), `insn_offset`, `trailing_branch_target`, and `launch_allowed`.
- **Complete 2,472-byte CUDA ELF64 `.cubin` layout:** every section offset, alignment padding (`pad_len`), non-overlap between `.nv.constant0` and `.text`, 128-byte alignment of `.text` (`1408 % 128 == 0`), `e_shoff = 1536`, `e_phoff = 2304`, and exact total size `2472 = 2304 + 3 * 56`.
- **GPU compilation boundary reduction theorem (`gpu_boundary_external_stages`):** explicitly compares the 4 compiler tiers (`split Rust PTX + ptxas`: 3; `verdict PTX + ptxas`: 2; `split Rust SASS + pack_cubin.py`: 3; **this `verdict` direct SASS+ELF64 compiler**: 1 external GPU driver stage).

## Verified Evidence

1. **Verdict compilation (25 s, zero `--unproved`):**
   - `rattle contracts -> theorem -> typing` on minimal `src/core.rt`: **PASS**
   - `rattle theorem -> typing -> verdict` on `src/main.rt`: **PASS**
   - Audited foreign axioms recorded verbatim in `unified_sass_cubin.elf.axioms`: `getchar() -> u32` and `putchar(u32) -> u32` only.

2. **301 / 301 Full 2,472-Byte Cubins Byte-for-Byte Identical to Independent `ptxas --gpu-name=sm_75` (744,072 exact bytes):**

| Kernel | `sm_75` ALU Instruction | Byte-Exact `ptxas` Oracle Cubins | Cubin Size | Archived `51d613ed` SHA-256 Match |
|---|---|---:|---:|---|
| `store_u32` | `MOV R0, imm` (`0x7802`) | **63 / 63** | 2,472 B | **EXACT** (`bbd9701e…`, `6dfddacd…`) |
| `add_u32` | `IADD3 R0, R0, imm, RZ` (`0x7810`) | **63 / 63** | 2,472 B | **EXACT** (`219239ef…`, `5768bc2d…`) |
| `xor_u32` | `LOP3.LUT R0, R0, imm, RZ, 0x3c` (`0x7812`) | **62 / 62** | 2,472 B | New verified ISA op |
| `and_u32` | `LOP3.LUT R0, R0, imm, RZ, 0xc0` (`0x7812`) | **62 / 62** | 2,472 B | New verified ISA op |
| `mul_u32` | `IMAD R0, R0, imm, RZ` (`0x7824`) | **51 / 51** | 2,472 B | New verified ISA op |
| **Total** | **5 direct `sm_75` kernels** | **301 / 301 (744,072 B)** | **2,472 B** | Plus 6/6 malformed guard & 5/5 bad-input rejections |

*(For `xor`/`and` at `0xffffffff` and `mul` at powers-of-two/`0xffffffff`, `ptxas -O3` emits peephole reductions; our direct SASS encodings remain semantically exact and are executed directly on the RTX 2060 below.)*

3. **Fail-Closed Single-Source Mutants (7 / 7 Rejected by `rattle theorem`, Blocking `rattle verdict`):**
   - `m1_imm_shift` (`imm_word`), `m2_const_addr` (`const_word`), `m3_top_ctrl` (`top_word`), `m4_lop3_lut` (`lop3_top_body`), `m5_text_align` (`text_section_off`), `m6_total_size` (`total_cubin_bytes`), `m7_launch_align` (`launch_allowed`).

4. **Physical RTX 2060 Hardware Execution (`receipts/rtx2060_sass_verdict_receipt.json`):**
   - Device: MSI GP65 **NVIDIA GeForce RTX 2060** (`sm_75`, CC `7.5`, max `52 °C`, `0.125 s` wall time).
   - **10 freshly verdict-emitted 2,472-byte `.cubin` binaries** (`store_u32`, `add_u32`, `xor_u32`, `and_u32`, `mul_u32` × `{0x12345678, 0xffffffff}`) loaded directly via `nvcuda.dll` (`cuModuleLoadData` + `cuLaunchKernel`, zero `ptxas`, zero Python packer).
   - **42 / 42 live GPU launches passed** across edge inputs `{0, 1, 0x12345678, 0x80000000, 0xffffffff}` with **84 / 84 guard sentinels (`0xa5a5a5a5`, `0x5a5a5a5a`) preserved intact**.

## Honest Scope & Trusted Boundary

- **Proved by Rattle (`theorem` + `typing` + `verdict`):** All `#[total]` SASS bitfield, ELF64 layout/alignment, launch-guard, and termination invariants directly on the MIR of the exact native ELF binary that emits the 2,472-byte `.cubin`.
- **Unproved / trusted external boundary:**
  1. Two libc stdio axioms recorded in `unified_sass_cubin.elf.axioms`: `getchar() -> u32` and `putchar(u32) -> u32`.
  2. Rattle compiler backend, x86-64 system linker, and host libc.
  3. NVIDIA CUDA driver (`nvcuda.dll`), RTX 2060 silicon, and experimental Turing `sm_75` SASS/ELF metadata semantics (qualified against the independent `ptxas` oracle and live RTX 2060 execution; this is a bounded 5-op scalar direct backend, not a general-purpose GPU compiler).
