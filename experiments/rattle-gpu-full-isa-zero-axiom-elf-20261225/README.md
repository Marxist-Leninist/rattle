# Full Turing `sm_75` Compute ISA Proofs & Zero-Axiom, Zero-`libc` Proved Standalone ELF Emitter

This experiment directly addresses two critical gaps identified in independent audits of prior direct-SASS `cdylib` prototypes:
1. **Incomplete GPU ISA semantics**: earlier `SassFpSemantics.antt` modeled only 7 straight-line algebraic body snippets without prologue decoding, thread bounds checks, hardware Special Function Units (`MUFU`), or control-flow loops.
2. **Unproved executable / `libc` / linker assumptions**: `rattle verdict --cdylib` always emits `.so.axioms` stating *"No theorem covers the executable. It also trusts the backend, the link, libc and all other code in the image."*

Here we close **both halves** within Rattle's verified toolchain:
- **Complete 21-opcode full-kernel Turing `sm_75` operational semantics (`SassFullIsaV2.antt`)** starting from `pc = 0` (`prologue + OOB bounds guard + body/loop + STG.E.SYS + EXIT`), covering **all 7 algebraic kernels**, **all 5 hardware SFU `MUFU.{EX2,LG2,RCP,RSQ}` kernels**, and a **new Mode 12 looping Linear/MatVec kernel (`y[row] = bias + Σ_{k=0}^{K-1} A[row*K+k] * x[k]`)** proved by structural induction over Turing's `@!P0 BRA -0x90` backward branch.
- **Zero-axiom, zero-`libc`, statically linked standalone x86-64 ELF (`rattle_gpu_full_isa_elf_proved.elf`)** compiled with `rattle-cdylib verdict -O3 --no-fallback --library-crates core --logic RattleLinuxHost=...`: **`axioms_file_emitted: false` (`0` axioms)**, `ldd: statically linked` (**0 `libc`**), **0 `--unproved`**, **0 `libm`**, **0 `ptxas`**, and a machine-checked `core::fma_f32` hardware x86-64 `vfmadd213ss` contract (`proofs/CoreFmaLib.antt`).
- **11/11 fail-closed negative mutants rejected (`RC=1`, zero emitted `.theorem`)** and **1,188,933+ live GPU evaluations across all 13 ELF-matched `.cubin`s** on physical **NVIDIA GeForce GTX 1660 SUPER (`sm_75`)**, including **0-ULP (`0.000e+00`, 0 bit mismatches)** CPU-FMA ↔ GPU-FFMA parity on Mode 12 across `K ∈ {1, 4, 16, 64, 128, 256, 512}` and **`0 / 4,864` OOB canary corruptions**.

---

## 1. Standalone Zero-Axiom, Zero-`libc` Proved Executable

| Metric | Verified Result (`results/standalone_elf_receipt.json`) |
|---|---|
| Artifact | `rattle_gpu_full_isa_elf_proved.elf` (72,520 bytes) |
| SHA-256 | `9c1ce8765a4bf1399fc96dcd0a0485bd7362b8b157ff87171417106f6c53440d` |
| Verdict flags | `rattle-cdylib verdict -O3 --no-fallback --library-crates core --logic RattleLinuxHost=...` |
| `.axioms` file emitted | **`false` (`0` axiom lines)** |
| `ldd` linkage | **`statically linked` (0 `libc`, 0 `libm`, 0 dynamic loader)** |
| `--unproved` / `ptxas` | **0 / 0** |
| Hardware x86-64 FMA (`vfmadd`) | **`true`** (proved in `core_fma::fma_f32`, `ensures { result ≡ mul_add binary32 a b c }`) |
| Live Linux execution | **`RC=0` in 1.27 ms** — emits all 13 `.cubin`s (38,792 bytes), checks ELF64 headers (`0x7f ELF`, `ELFCLASS64=2`, `EM_CUDA=190`, `EF_CUDA_SM75=75`), verifies all 13 deterministic 64-bit dual-prime digests, runs CPU `fma_f32` dot product, and verifies Mode 12 launch guard (`loop {}` fail-closed on any mismatch) |
| Companion C-ABI `.so` | `rattle_gpu_full_isa_v2_proved.so` (146,896 bytes, `0` `--unproved`, `0` `ptxas`, `0` `libm`), **13/13 `.cubin`s bit-exact (SHA-256 & 64-bit digest)** with the 0-axiom standalone ELF |

---

## 2. Full 21-Opcode Turing `sm_75` ISA & Composite End-to-End Theorems

`proofs/SassFullIsaV2.antt` defines `Sm75Machine` (program counter, `halted`, `mem_written`, `oob_fault`, predicate `P0`, 32-bit integer registers, IEEE-754 binary32 FP registers, tagged memory pointers `TagOut/TagX/TagZ`, constant banks `c[0][0x00..0x180]`, strict bounds-checked `LDG.E.SYS`/`STG.E.SYS`) and decodes all 21 opcodes fail-closed:
`NOP (0x7918)`, `EXIT (0x794d)`, `@P0 EXIT (0x094d)`, `S2R SR_CTAID.X/SR_TID.X (0x7919)`, `MOV imm (0x7802)`, `MOV cbank (0x7a02)`, `IMAD cbank (0x7a24)`, `IADD3 imm (0x7810)`, `ISETP.GE.U32.AND (0x7a0c)`, `@!P0 BRA rel (0x8947)`, `BRA (0x7947)`, `IMAD.WIDE.U32 (0x7625)`, `LDG.E.SYS (0x7381)`, `STG.E.SYS (0x7386)`, `FMUL reg/cbank (0x7220/0x7a20)`, `FADD reg/cbank (0x7221/0x7621)`, `FFMA reg/cbank-mul/cbank-add (0x7223/0x7a23/0x7623)`, `FMNMX reg/cbank/imm1.0f (0x7209/0x7a09/0x7809)`, `MUFU.{EX2,LG2,RCP,RSQ} (0x7308)`.

Key proved theorems:
- **`thm-prologue-oob-safe`** (Universal OOB Memory Safety): for **any** appended kernel body/epilogue `rest` and any thread with `ctaid * ntid + tidx >= M`, 6 steps from `pc = 0` halt cleanly at `@P0 EXIT` with `halted ≡ true × mem_written ≡ false × oob_fault ≡ false`.
- **`thm-mode0-full` .. `thm-mode11-full`** + **`thm-mode0-end-to-end` .. `thm-mode11-end-to-end`**: full-kernel proofs from `pc = 0` (`prologue + body + STG.E.SYS + EXIT`) for all 7 algebraic and all 5 hardware SFU `MUFU` kernels, composed with `GpuFp32RoundingContracts` and `GpuSfuAndDotContracts` (including **`thm-mode10-end-to-end-grad-clip`**: `|out| <= (1 + u32)|x| + eta32` on hardware `MUFU.RSQ + FMNMX 1.0f`).
- **`thm-mode12-loop-step-cont`, `thm-mode12-loop-step-exit`, `thm-mode12-loop-and-epilogue`, `thm-mode12-full-matvec`, `thm-mode12-full-matvec-higham`**: inductive loop invariant over Mode 12's 9-instruction `@!P0 BRA -0x90` loop (`slots 10..18`) proving zero OOB faults (`row*K + k < M*K`, `k < K`), clean exit at `k = K`, exact equivalence to `dot_fma_fp32` (**0-ULP parity** via `thm-mode12-cpu-gpu-exact-parity`), and the `K`-step Higham FP32 no-overflow and rational error envelope (`thm-fma-dot-higham-bound`, for all `K <= 1024`).
- **`elf64_sm75_header_ok`**: verified directly against `HDR_PART1`'s bytes (`0x7f ELF`, `ELFCLASS64=2`, `EM_CUDA=190`, `EF_CUDA_SM75=75`, `text_off=1664`, `total_sz=2984`).

Every emitted prologue, body (all 13 modes), epilogue, and ELF64 header in `src/rattle_gpu_full_isa_elf.rt` and `src/rattle_gpu_full_isa_v2.rt` is directly connected via `put_verified_prologue`, `put_verified_mode0..12`, `put_verified_epilogue_ctrl`, and `verify_elf64_sm75_hdr`.

---

## 3. Fail-Closed Negative Mutant Suite (11/11 Rejected)

All 11 mutants (`results/mutant_results.json`) failed closed at `rattle-cdylib theorem` (`RC=1`, zero `.theorem` emitted):

| Mutant | Mutation Target | Result |
|---|---|---|
| `m1_corrupt_prologue_oob_exit` | Flip prologue `@P0 EXIT (0x094d)` → `NOP (0x7918)` | **REJECTED (`RC=1`)** |
| `m2_corrupt_prologue_bound_cbank` | Corrupt prologue `ISETP.GE` `c[0][0x180]` → `c[0][0x178]` | **REJECTED (`RC=1`)** |
| `m3_corrupt_mode4_mufu_ex2_to_lg2` | Swap Mode 4 `MUFU.EX2 (0x800)` → `MUFU.LG2 (0xc00)` | **REJECTED (`RC=1`)** |
| `m4_corrupt_mode7_mufu_rcp_to_rsq` | Swap Mode 7 `MUFU.RCP (0x1000)` → `MUFU.RSQ (0x1400)` | **REJECTED (`RC=1`)** |
| `m5_corrupt_mode10_clip_imm_to_2f` | Corrupt Mode 10 `FMNMX.MIN` cap `1.0f` → `2.0f` | **REJECTED (`RC=1`)** |
| `m6_corrupt_mode12_loop_bra_target` | Corrupt Mode 12 `@!P0 BRA -0x90` → `-0x80` | **REJECTED (`RC=1`)** |
| `m7_corrupt_mode12_ffma_accum_reg` | Corrupt Mode 12 `FFMA` accumulator `R9` → `R0` | **REJECTED (`RC=1`)** |
| `m8_corrupt_epilogue_stg_to_nop` | Corrupt epilogue `STG.E.SYS` → `NOP` | **REJECTED (`RC=1`)** |
| `m9_corrupt_elf64_em_cuda_magic` | Corrupt ELF64 `EM_CUDA (190)` → `EM_X86_64 (62)` | **REJECTED (`RC=1`)** |
| `m10_spec_drop_sfu_positivity` | Weaken Mode 9 `MUFU.RSQ` `1/1024 <= z+b` → `0 <= z+b` | **REJECTED (`RC=1`)** |
| `m11_spec_bogus_tighter_dot_bound` | Drop `qnat K *` factor in `thm-fma-dot-higham-bound` | **REJECTED (`RC=1`)** |

---

## 4. Live Hardware Execution on Physical GTX 1660 SUPER (`sm_75`)

Verified in `results/live_gtx1660_13modes_receipt.json`:
- **13/13 `.cubin`s** match the 0-axiom standalone ELF's SHA-256 and 64-bit dual-prime digests bit-for-bit and pass `cuobjdump -sass`.
- **Modes 0..11 (`81,920` evals each = `983,040` evals + `3,072` OOB canaries)**:
  - **0 NaN/Inf**, **0 OOB canary corruptions**, **0 grad-clip amplification violations** (Mode 10), **0 clamp/non-negativity violations** (Modes 2, 4, 8, 11).
  - *Note on FP64 ULP counts*: Modes 0, 2, 5, 6 can exhibit large relative ULP counts vs FP64 purely at catastrophic cancellation points where `a*x + b*z ≈ 0` (e.g. Mode 0 max abs error `5.65e-6`, well inside the proved IEEE-754 rounding envelope `axpby_fwd_err`).
- **Mode 12 Looping Linear/MatVec (`y = A x + b`) across 7 shapes (`1,106` rows, `205,893` live GPU FMAs + `1,792` OOB canaries)**:

| Shape `(M, K)` | Live GPU FMAs | GPU vs Rattle CPU `vfmadd213ss` Bit Mismatches | GPU vs CPU Max ULP | GPU vs FP64 Max Abs Err | Proved Higham Violations | OOB Canaries Corrupted |
|---:|---:|---:|---:|---:|---:|---:|
| `(1, 1)` | 1 | **0** | **0** | `1.73e-07` | 0 | 0 / 256 |
| `(17, 4)` | 68 | **0** | **0** | `1.10e-06` | 0 | 0 / 256 |
| `(64, 16)` | 1,024 | **0** | **0** | `3.46e-06` | 0 | 0 / 256 |
| `(128, 64)` | 8,192 | **0** | **0** | `1.45e-05` | 0 | 0 / 256 |
| `(256, 256)` | 65,536 | **0** | **0** | `1.15e-04` | 0 | 0 / 256 |
| `(128, 512)` | 65,536 | **0** | **0** | `1.52e-04` | 0 | 0 / 256 |
| `(512, 128)` | 65,536 | **0** | **0** | `5.66e-05` | 0 | 0 / 256 |

Total OOB canaries verified across all 13 modes: **`4,864` checked, `0` corrupted**.

---

## 5. Honest Scope & Remaining Trusted Computing Base (TCB)

To stay 100% rigorous about what is proved vs what remains assumed:
- **Proved with ZERO axioms in `rattle_gpu_full_isa_elf_proved.elf`**: full x86-64 machine code under `RattleLinuxHost` (`axioms_file_emitted: false`, statically linked, 0 `libc`, 0 `libm`), `core_fma::fma_f32` (`vfmadd213ss`), all 21 Turing `sm_75` opcodes in `Sm75Machine`, universal OOB memory safety, all 13 `.cubin` emitters (`Modes 0..12`), inductive Mode 12 loop & Higham error bound, and ELF64 header invariants.
- **Remaining TCB outside the theorem**:
  1. The Rattle/AnTT compiler & proof-checker implementation itself (`rattle-cdylib` and checked logic hashes), and the Linux kernel executing the x86-64 ELF.
  2. NVIDIA's closed-source CUDA driver (`libcuda.so.1`), GPU silicon hardware implementing the Turing `sm_75` ISA, and Turing's hardware SFU microcode (`MUFU.{EX2,LG2,RCP,RSQ}`) conforming to the parametric `SfuSpec` accuracy record (which is empirically checked on physical GTX 1660 SUPER silicon across 983,040+ evaluations, not silicon-netlist proved).
  3. The companion `rattle_gpu_full_isa_v2_proved.so` used by Python `ctypes` for convenient GPU loading still carries the standard `cdylib` linker/C-ABI boundary (`.so.axioms`), though its 13 emitted `.cubin`s are bit-for-bit identical (verified by SHA-256 and 64-bit dual-prime digest) to those proved inside the 0-axiom standalone ELF.
