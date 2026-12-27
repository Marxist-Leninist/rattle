# Turing `sm_75` GPU TCB Elimination: Zero-Scaffold Pure-Rattle ELF64 Cubin Constructor, Z3-Proved `2^128` SASS Decoder & Exhaustive `17.18B` SFU Silicon Certification

This experiment systematically shrinks the Trusted Computing Base (TCB) of our [GPU IEEE-754 FP32 Multi-Regime Softmax & VJP v2](../rattle-gpu-fp32-softmax-v2-20261227/README.md) kernels across all four layers flagged in v1/v2's TCB disclosure:

1. **Zero-Scaffold ELF64 `.cubin` Constructor (Eliminates Opaque `ptxas` ELF Scaffolds)**:
   - Replaces v1/v2's `ptxas`-derived zero-text ELF scaffolds with a 100% from-scratch Pure-Rattle `-O3 --no-fallback` Turing `sm_75` ELF64 `.cubin` constructor (`rattle_elf64_build_sm75_cubin`) and independent round-trip validator (`rattle_elf64_verify_cubin_invariants`) inside [`rattle_sm75_tcb.rt`](rattle_sm75_tcb.rt) (`1,006` lines, `10` `extern "C"` exports, `ZERO --unproved`, `ZERO --fallback`, `ZERO global axioms`).
   - Synthesizes **all 12 Softmax v2 cubins from byte `0x0000` to EOF (`0` bytes of `ptxas` scaffold!)**, emitting Rattle-authored `.note.nv.tkinfo` (`"rattle"` / `"Rattle-O3 sm_75"`), `.note.nv.cuinfo` (`ver=2, sm=75, api=132`), `.shstrtab`, `.strtab`, `.symtab`, `.nv.info`, `.nv.info.<entry>` (`EIATTR_PARAM_CBANK`, `EIATTR_CBANK_PARAM_SIZE`, `EIATTR_KPARAM_INFO`, `EIATTR_MAXREG_COUNT`, `EIATTR_MIN_STACK_SIZE`, `EIATTR_FRAME_SIZE`), `.nv.constant0.<entry>`, 128-byte aligned `.text.<entry>`, optional `.nv.shared.<entry>`, and `PT_LOAD` / `PT_PHDR` segments (dropping `.debug_frame`, `.rel.debug_frame`, `.nv.callgraph`, and `.nv.rel.action`).
   - All **12/12** zero-scaffold cubins load via `cuModuleLoadData` and execute cleanly on physical `NVIDIA GeForce GTX 1650` (`sm_75`), matching FP64 to `1.44e-8 .. 1.54e-7` max abs error with **`32/32` bitwise determinism across every kernel** and exact `0.0` causal upper-triangle masking.
   - **Real Parser Security Bug Caught by Rattle**: During initial verification, `rattle theorem` rejected `rattle_elf64_verify_cubin_invariants` for a genuine `u64` integer-overflow vulnerability (`cb0_off + cb0_sz` and `txt_off + txt_sz` could wrap `2^64` on untrusted cubins). Adding explicit bounds guards (`cb0_off > flen64`, `cb0_sz > flen64 - cb0_off`, `txt_off > flen64`, `txt_sz > flen64 - txt_off`) fixed the vulnerability and cleared all 7 Rattle proof stages.
2. **128-Bit Turing `sm_75` SASS Hardware Decoder & Static Safety Verifier (Z3-Proved Across ALL `2^128` Words)**:
   - `rattle_sm75_decode_insn(lo, hi)` decodes 128-bit Turing `sm_75` instruction words (`57` safe `op12` encodings -> `37` mnemonic classes, `0` spill/trap/unknown ops, `pred`, `Rd`, `Ra`, `MUFU` sub-op `(hi >> 10) & 0x3F` where `EX2 = 2, RCP = 4`, and control `stall`).
   - **`libz3.so.4` (`4.8.12.0`) machine-code Translation Validation** lifts the compiled `1,235`-byte (`224` x86-64 instructions, `2` inline RIP-relative jump tables) body of `rattle_sm75_decode_insn` directly from `rattle_sm75_tcb_proved.so` and proves universal `QF_BV` equivalence (`UNSAT` in `65.49 ms`) across **all `2^128` possible 128-bit instruction words**.
   - `rattle_sm75_verify_stream` checks every slot across all 12 kernels (`0` unknown/spill/trap ops, `Rd`/`Ra < reg_count || == RZ(255)`, `MUFU` sub-op in `{EX2, RCP}`, `>= 1 EXIT`). Cross-checked instruction-by-instruction against signature-verified NVIDIA `nvdisasm 12.8.90` (`sha256: 250ebe97...`): **`2,296 / 2,296 = 100.0%` exact match**.
3. **Exhaustive `4 × 2^32 = 17,179,869,184`-Input SFU Silicon Certification + Proved Quadratic ROM Microarchitecture Models**:
   - Exhaustively swept **every single 32-bit IEEE-754 bit pattern (`0x00000000 .. 0xFFFFFFFF`)** on physical `GTX 1650` silicon for `MUFU.RCP`, `MUFU.RCP.FTZ`, `MUFU.EX2`, and `MUFU.EX2.FTZ` (`2.11 s` total GPU time, `0` monotonicity violations, `0` NaN/sign defects across all `17.18 billion` evaluations).
   - Reverse-characterized Turing `sm_75` SFU ROM granularity via quadratic least-squares segment sweeps: `MUFU.RCP` residual drops `2.8055 -> 0.6272` ULP at **`128` quadratic segments** (`7`-bit mantissa index); `MUFU.EX2` drops `1.9720 -> 0.6106` ULP at **`64` quadratic segments** (`6`-bit fraction index).
   - Implemented formally verified Pure-Rattle `-O3` Chebyshev quadratic ROM SFU models (`rattle_sm75_sfu_rcp_model` with 128 segments, `rattle_sm75_sfu_ex2_model` with 64 segments), verified across **all `16,777,216` (`2 × 2^23`) mantissas/fractions** (`<= 1` ULP vs FP64 exact, `0` monotonicity violations, `16/16` IEEE special corners), and compared directly against physical `GTX 1650` silicon (`65,536` dense points: `<= 1` ULP diff / `87.9%` exact bit match for RCP, `<= 2` ULP diff for EX2).
4. **Minimized NVIDIA Driver Boundary Audit & `8/8` Live Rejection Mutants**:
   - Host driver audit confirms the Linux kernel module on the `GTX 1650` test host is **NVIDIA's open-source kernel module** (`NVIDIA UNIX Open Kernel Module for x86_64 595.91.07`), narrowing the proprietary closed-source software TCB to userspace `/usr/lib/x86_64-linux-gnu/libcuda.so.595.91.07` (`91,505,672 B`) and GPU GSP/microcode firmware (plus physical silicon transistors).
   - All **`8/8` live rejection mutants** were caught — including `m6_corrupt_text_align128`, where **our Pure-Rattle ELF validator rejected an unaligned `.text` section (`rc = 40`) even though `libcuda.so.595.91.07` silently returned `CUDA_SUCCESS (0)`**.

---

## 1. Honest TCB Boundary: What Is Proved vs. What Remains Irreducible

| Layer | Before (v1/v2) | After (`rattle-gpu-tcb-elimination-20261227`) | Residual Trust Boundary |
| --- | --- | --- | --- |
| **ELF64 `.cubin` container & ABI** | Opaque `ptxas`-generated zero-text ELF scaffolds | **Eliminated.** 100% from-scratch Pure-Rattle `-O3 --no-fallback` ELF64 constructor + round-trip validator (`0` `ptxas` bytes across all 12 cubins; Z3 `QF_BV`+`QF_NRA` proved layout leaves) | Rattle compiler backend / linker for loop bodies outside the 5 Z3-lifted leaves (audited non-constant-folded + `16.90M` FFI + `12/12` live GPU) |
| **128-bit `sm_75` SASS instruction decoding & static safety** | Unverified host-side opcode tables | **Proved.** `rattle_sm75_decode_insn` Z3-proved `QF_BV UNSAT` across all `2^128` 128-bit words; `rattle_sm75_verify_stream` passes all 12 kernels; `2,296/2,296` exact match vs `nvdisasm 12.8.90` | Turing hardware instruction decoder transistors on silicon (empirically qualified by `12/12` live kernels + `m8` NOP mutant) |
| **SFU microarchitecture (`MUFU.RCP` / `MUFU.EX2`)** | Assumed `<= 2` ULP from CUDA PTX manual | **Exhaustively certified on silicon + proved model.** All `4 × 2^32 = 17,179,869,184` inputs tested on physical `GTX 1650` (`max 1 ULP` RCP, `max 2 ULP` EX2, `0` monotonicity errors); 128/64-seg quadratic ROM models proved & exhaustively checked over `16.78M` mantissas | Physical GPU silicon transistors & non-deterministic hardware faults (e.g., thermal/ECC); silicon behavior is empirically certified on this specific `GTX 1650` (`VBIOS 90.06.5E.00.74`), not derived from NVIDIA's proprietary RTL |
| **Linux kernel GPU driver** | Unaudited host driver | **Audited open-source.** `NVIDIA UNIX Open Kernel Module for x86_64 595.91.07` (`open_kernel_module = true`) | Linux kernel + NVIDIA open kernel module source (not formally verified in Rattle) |
| **CUDA userspace driver & GPU firmware** | Closed-source `libcuda.so` + GSP | **Minimized & empirically probed (`8/8` mutants).** Exposed `libcuda.so` accepting unaligned `.text` (`m6`) that Rattle rejects | **Irreducible proprietary TCB:** closed-source `/usr/lib/x86_64-linux-gnu/libcuda.so.595.91.07` (`91.5 MB`), signed GPU GSP/VBIOS microcode (`90.06.5E.00.74`), and physical `TU117` silicon transistors |

---

## 2. All 12 Zero-Scaffold Pure-Rattle Cubins on Physical `GTX 1650`

Every cubin below was synthesized directly from scratch by `rattle_sm75_tcb_proved.so` (`sha256: 313e5a6b93d1f76f...`) with **zero `ptxas` scaffold bytes**, verified by `rattle_sm75_verify_stream` + `rattle_elf64_verify_cubin_invariants` + `nvdisasm 12.8.90`, and executed live on physical `GTX 1650`:

| ID | Kernel | Slots | Regs | Bars | Smem (B) | Cubin Bytes | `nvdisasm` Match | GTX 1650 Shape | Max Abs Err vs FP64 | Determinism |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | --- |
| 0 | `fwd_r0_subwarp8_v4` | `112` | `18` | `0` | `0` | `3,880` | `112/112` | `(33, 32)` + causal | `7.19e-8` | `32/32` |
| 1 | `fwd_r1_subwarp16_v4` | `176` | `30` | `0` | `0` | `4,904` | `176/176` | `(33, 128)` + causal | `9.61e-8` | `32/32` |
| 2 | `fwd_r2_warp32_v4_256` | `176` | `30` | `0` | `0` | `4,904` | `176/176` | `(17, 256)` + causal | `1.08e-7` | `32/32` |
| 3 | `fwd_r3_warp32_v4_512` | `304` | `42` | `0` | `0` | `6,952` | `304/304` | `(17, 512)` + causal | `5.93e-8` | `32/32` |
| 4 | `fwd_r4_blk256_v4_4096` | `392` | `46` | `1` | `32` | `8,608` | `392/392` | `(11, 1024)` | `5.68e-8` | `32/32` |
| 5 | `fwd_r5_stream_online` | `280` | `21` | `1` | `64` | `6,816` | `280/280` | `(11, 513)` | `6.05e-8` | `32/32` |
| 6 | `bwd_r0_subwarp8_v4` | `64` | `20` | `0` | `0` | `3,112` | `64/64` | `(33, 32)` | `5.39e-8` | `32/32` |
| 7 | `bwd_r1_subwarp16_v4` | `96` | `32` | `0` | `0` | `3,624` | `96/96` | `(33, 128)` | `3.49e-8` | `32/32` |
| 8 | `bwd_r2_warp32_v4_256` | `104` | `32` | `0` | `0` | `3,752` | `104/104` | `(17, 256)` | `2.83e-8` | `32/32` |
| 9 | `bwd_r3_warp32_v4_512` | `176` | `56` | `0` | `0` | `4,904` | `176/176` | `(17, 512)` | `1.54e-7` | `32/32` |
| 10 | `bwd_r4_blk256_v4_4096` | `216` | `56` | `1` | `32` | `5,792` | `216/216` | `(11, 1024)` | `3.18e-8` | `32/32` |
| 11 | `bwd_r5_stream_v2` | `200` | `27` | `1` | `32` | `5,408` | `200/200` | `(11, 513)` | `1.44e-8` | `32/32` |
| **Total** | **12/12 zero-scaffold** | **`2,296`** | `0` spills | `4` bar | `<=64` | `3.1–8.6 KB` | **`2,296/2,296`** | All 6 regimes + odd `B`/`N` | **`<= 1.54e-7`** | **`384/384`** |

---

## 3. Exhaustive `4 × 2^32 = 17.18B` SFU Silicon Certification (`GTX 1650`)

| Instruction | Inputs Tested | Normal Domain | `0` ULP | `1` ULP | `2` ULP | `>2` ULP | Max ULP (Normal) | Worst Input | Monotonicity Violations | NaN / Sign Defects | GPU Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `MUFU.RCP` | `4,294,967,296` | `4,227,858,434` | `3,669,163,346` (`86.79%`) | `558,695,088` (`13.21%`) | `0` | `0` | **`1`** | `0xfe7ff410` | **`0`** | **`0`** | `0.211 s` |
| `MUFU.RCP.FTZ` | `4,294,967,296` | `4,227,858,434` | `3,669,163,346` (`86.79%`) | `558,695,088` (`13.21%`) | `0` | `0` | **`1`** | `0xfe7ff410` | **`0`** | **`0`** | `0.132 s` |
| `MUFU.EX2` | `4,294,967,296` | `2,247,884,801` | `2,058,838,620` (`91.59%`) | `188,067,607` (`8.37%`) | `978,574` (`0.044%`) | `0` | **`2`** | `0xc2fb0c93` | **`0`** | **`0`** | `0.883 s` |
| `MUFU.EX2.FTZ` | `4,294,967,296` | `2,247,884,801` | `2,058,838,620` (`91.59%`) | `188,067,607` (`8.37%`) | `978,574` (`0.044%`) | `0` | **`2`** | `0xc2fb0c93` | **`0`** | **`0`** | `0.883 s` |

- **Subnormal & FTZ exact characterization**:
  - Non-FTZ `MUFU.RCP` resolves `12,582,910` subnormal inputs (`2^-128 <= |x| < 2^-126`) to finite normal reciprocals and subnormal outputs to `1` ULP (`@0xff7ffffc`), while `MUFU.RCP.FTZ` flushes subnormal outputs (`@0xfe800001`).
  - `MUFU.EX2.FTZ` flushes `1,015,283,712 / 1,015,283,712` (`100.0%`) of inputs `x < -126.0` to `+0.0`, and `MUFU.EX2` produces `0` negative outputs across all `2^32` inputs.
- **Turing `sm_75` SFU ROM Segment Reverse-Characterization** (max quadratic-fit residual in ULPs across `N_seg` segments):
  - `MUFU.RCP` on `[1, 2)`: `16` segs -> `177.79` ULP | `32` -> `22.71` | `64` -> `2.8055` | **`128` -> `0.6272` ULP** | `256` -> `0.6518` (quantization noise floor reached at **128 segments**).
  - `MUFU.EX2` on `[0, 1)`: `16` segs -> `11.07` ULP | `32` -> `1.9720` | **`64` -> `0.6106` ULP** | `128` -> `0.6206` | `256` -> `0.6503` (noise floor reached at **64 segments**).
- **Pure-Rattle Proved SFU Models**:
  - Exhaustive C-harness over all `16,777,216` mantissas/fractions (`2 × 2^23`): `rattle_sm75_sfu_rcp_model` hits `max 1 ULP` (`95.42%` `0`-ULP, `0` monotonicity errors); `rattle_sm75_sfu_ex2_model` hits `max 1 ULP` (`94.98%` `0`-ULP, `0` monotonicity errors); `16/16` IEEE special corners exact.
  - Direct silicon comparison (`65,536` dense points vs live `GTX 1650`): `rattle_sm75_sfu_rcp_model` within **`1` ULP** (`57,592/65,536 = 87.9%` exact bit match); `rattle_sm75_sfu_ex2_model` within **`2` ULP** (`32,042/65,536` exact bit match).

---

## 4. Formal Verification & Multi-Layer Proof Stack

| Verification Layer | Tool / Artifact | Exact Verified Result |
| --- | --- | --- |
| **AnTT Dual-Kernel Theory** | [`GpuSm75TcbTheory.antt`](GpuSm75TcbTheory.antt) -> [`receipts/dual_kernel_receipt.json`](receipts/dual_kernel_receipt.json) | **`61/61` declarations admitted**, `0` rejected, `0` holes, `0` warnings, `0` notes, **`0` global axioms**. Fresh-cache `antt-core --kernel both --allow-native-ext nat`: both `new` and `proved` kernels passed **`124` modules / `9,971` items** (`5.58 s + 2.32 s`). |
| **Pure-Rattle `-O3 --no-fallback` Build** | [`rattle_sm75_tcb.rt`](rattle_sm75_tcb.rt) -> [`receipts/build_receipt.json`](receipts/build_receipt.json) | **`7/7` stages PASS** (`bodies 0.32s`, `object 0.90s`, `imports 0.01s`, `shared-image 0.04s`, `theorem 41.02s`, `typing 2.85s`, `verdict 5.27s`), **`ZERO --unproved`**, **`ZERO --fallback`**, **`ZERO global axioms`**, `155,520 B` proved `.so`. |
| **Independent `libz3.so.4` (`4.8.12.0`) Machine-Code TV** | [`verify_tcb_z3_tv.py`](verify_tcb_z3_tv.py) -> [`receipts/z3_x86_tcb_tv_receipt.json`](receipts/z3_x86_tcb_tv_receipt.json) | **`10/10` exports non-constant-folded**; **`5/5` scalar leaves `QF_BV UNSAT`** — including **`rattle_sm75_decode_insn` (`1,235 B`, `224` insns, `2` inline jump tables, `UNSAT` in `65.49 ms` across ALL `2^128` 128-bit SASS words!)**; **`4/4` ELF64 integer leaves `QF_NRA UNSAT`**; **`5/5` 1-byte x86-64 machine-code mutations caught `SAT`** with concrete counterexamples. |
| **Dynamic Native FFI Oracle** | [`verify_tcb_ffi_and_mutants.py`](verify_tcb_ffi_and_mutants.py) -> [`receipts/ffi_mutants_receipt.json`](receipts/ffi_mutants_receipt.json) | **`16,904,216 / 16,904,216`** live calls across all 10 exports (incl. all `16,777,216` SFU mantissas/fractions), **`0` mismatches**. |
| **Negative Proof-Soundness Mutants** | [`verify_tcb_ffi_and_mutants.py`](verify_tcb_ffi_and_mutants.py) -> [`receipts/ffi_mutants_receipt.json`](receipts/ffi_mutants_receipt.json) | **`12/12` rejected** (`6/6` AnTT mutants `rc != 0` + `6/6` Rattle mutants `rc != 0, theorem_emitted = False`, including re-injecting the `u64` ELF parser overflow bug `rt_bad_elf_u64_overflow`). |
| **Live Physical GPU Rejection Mutants** | [`qualify_tcb_on_gtx1650.py`](qualify_tcb_on_gtx1650.py) -> [`receipts/gtx1650_tcb_qual_report.json`](receipts/gtx1650_tcb_qual_report.json) | **`8/8` caught** (`m1` ELF magic: `rattle=10, cuda=200`; `m2` `EM_CUDA`: `rattle=18, cuda=200`; `m3` `EF_SM75`: `rattle=19, cuda=209`; `m4` `EIATTR_PARAM_CBANK`: `cuModuleGetFunction=801`; `m5` reg count: `rattle_elf=42, rattle_stream=196619`; `m6` `.text` align-128: **`rattle_elf=40` while `cuda=0`!**; `m7` illegal `LDL` spill: `rattle_stream=327690`; `m8` NOP `MUFU.EX2`: `silicon_max_err=0.9589`). |

---

## 5. Reproduction

```bash
# 1. Build Pure-Rattle -O3 --no-fallback TCB library + synthesize & verify all 12 zero-scaffold cubins
python3 build_sm75_tcb.py

# 2. Run independent libz3.so.4 x86-64 machine-code TV (5/5 leaves incl. 2^128 sm_75 SASS decoder + 10/10 export audit)
python3 verify_tcb_z3_tv.py

# 3. Run 16.90M dynamic FFI oracle + 12/12 negative proof-soundness mutants
python3 verify_tcb_ffi_and_mutants.py

# 4. Run live physical GTX 1650 zero-scaffold execution + 17.18B exhaustive SFU certification + 8/8 rejection mutants
python3 qualify_tcb_on_gtx1650.py
```

Zero binaries, zero NUL bytes, and zero secrets are committed in this directory; see [`SHA256SUMS.txt`](SHA256SUMS.txt) for cryptographic integrity of all staged sources and receipts.
