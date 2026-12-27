# NVIDIA Turing `sm_75` Hardware Execution Datapath & Microarchitecture Machine Model in Rattle

**Experiment directory:** `experiments/rattle-gpu-sm75-datapath-model-20261227`  
**Branch:** `experiments/rattle-gpu-sm75-datapath-model-20261227`  
**Targets:** `x86_64-linux` (Pure-Rattle `-O3 --no-fallback` proved `cdylib`) + physical `NVIDIA GeForce GTX 1650` (`TU117`, Compute Capability `7.5` / `sm_75`)  
**Complementary non-overlapping GPU scope:** Extends Rattle toward whole-GPU hardware verification by formalizing and silicon-qualifying the **per-SM execution datapath, IEEE-754 FPU, 32-bank shared-memory crossbar, and 6-barrier hardware scoreboard**, cleanly orthogonal to ELF64 cubin synthesis & `MUFU` SFU ROMs (`experiments/rattle-gpu-tcb-elimination-20261227`) and warp/SIMT/memory-model formalization.

---

## 1. Executive Summary

| Verification Layer | Artifact / Tool | Verified Result |
|---|---|---|
| **H1–H4 Formal Theory (AnTT Dual-Kernel)** | `GpuSm75DatapathTheory.antt` (`a1317cddf158...`) | **`69/69` declarations admitted**, `0` rejected, `0` holes, `0` warnings, `0` notes, **`0` global axioms**; fresh-cache `antt-core --kernel both` (`new` + `proved`) verified **`124` modules / `9,971` items** (`1.92 s`) |
| **Pure-Rattle `-O3 --no-fallback` Proved `cdylib`** | `rattle_sm75_datapath.rt` (`437` lines, `10` `extern "C"` exports) → `rattle_sm75_datapath_proved.so` (`134,496 B`, `fc58f63d3708...`) | **`7/7` stages PASS (`15.0 s`)**: `bodies`, `object -O3 --no-fallback`, `imports`, `shared-image`, `theorem` (`8.46 s`), `typing` (`2.17 s`), `verdict -O3 --no-fallback` (`3.98 s`); **`ZERO --unproved`, `ZERO --fallback`, `ZERO global axioms`** |
| **`libz3.so.4` (`4.8.12.0`) Machine-Code TV** | `verify_dp_z3_tv.py` lifting raw `.rattle.text` x86-64 bytes directly from `rattle_sm75_datapath_proved.so` | **`8/8` scalar leaves proved `UNSAT`** (`6` `QF_BV` + `2` `QF_UFBV`) + **`3/3` Native IEEE-754 `QF_FPBV` `UNSAT`** (incl. `2^32` `F2I.S32.TRUNC` vs `Z3_mk_fpa_to_sbv(RTZ)` across `35` machine-checked exhaustive obligations in `1.31 s`, `2^65` `FMNMX`, `2^32` `FTZ`) + **`1/1` `QF_NRA` `UNSAT`** + **`8/8` 1-byte x86-64 mutations caught `SAT`** + **`10/10` exports audited non-constant-folded** |
| **Dynamic Native FFI Oracle** | `verify_dp_ffi_and_mutants.py` against live `rattle_sm75_datapath_proved.so` | **`421,588 / 421,588` FFI calls, `0` mismatches** (`5.82 s`, covering all `256` `LOP3` LUTs × `256` triples = `65,536`, `50K` each for `SHF`/`IMAD_lo`/`IMAD_carry`/`FTZ`/`FMNMX`, `100K` `F2I`, `2,052` exhaustive `32×32` XOR-swizzle + involution, `2,000` smem crossbar patterns, `2,000` 6-barrier scoreboards) |
| **Negative Proof-Soundness Mutants** | `verify_dp_ffi_and_mutants.py` (`6` AnTT + `6` Rattle) | **`12 / 12` rejected** (`6/6` AnTT failed fresh `antt check`; `6/6` Rattle failed `rattle theorem` with `theorem_emitted = false`) |
| **Physical `GTX 1650` (`sm_75`) Silicon Qualification (`S1–S5`)** | `qualify_datapath_on_gtx1650.py` (`2.23 s` total GPU time, `$0.00` incremental spend) | **`S1`**: Exhaustive **`2^32 = 4,294,967,296`** `F2I.S32.TRUNC` + **`4,294,967,296`** `FTZ` (`8.59B` hardware evals, **`0` mismatches in `0.107 s`**) + `65,536/65,536` cross-check vs proved `.so`; **`S2`**: `256/256` dynamic `LOP3.LUT` (`16,384` evals), `4`-mode `SHF` (`8,320`), `IMAD.WIDE.U32` (`4,096`, `1,091` carry=1) → **`0` mismatches**; **`S3`**: `1,152` dynamic `FMNMX` pairs (`0` mismatches, Turing dual-NaN = `0x7fffffff`) + `FFMA.RN` single-rounding (`0xb2800000`) vs `FMUL+FADD` (`0x0`) + `RN/RZ/RM/RP` exact; **`S4`**: live `%clock` 32-bank crossbar ramp (`26.03` / `26.03` broadcast / `26.03` Rattle XOR-swizzle / `28.04` / `36.04` / `52.04` / `84.04` cyc/LDS = exact `+2.00` cyc/replay); **`S5`**: clean cubin `rc=0` → `0x12345679` vs stripped-barrier mutant caught by Rattle (`rc=393217`, slot `6` RAW) and **reproducing live stale-register corruption `0xdead0001` on physical `GTX 1650`** |

---

## 2. Proved Architecture Coverage (`H1–H4`)

### H1 — Integer & Bitwise Hardware ALU (`LOP3.LUT`, `SHF.L/R`, `IMAD.WIDE.U32`)
- **`LOP3.LUT` (`rattle_sm75_lop3_lut`)**: Exact branchless 32-lane 256-entry 3-input Boolean truth-table synthesizer. Proved in AnTT (`thm-lop3-imm8-bound`, `thm-lop3-zero/one/and/or/xor3/mux/maj3/complement`) and Z3 `QF_BV` across all `2^104` inputs (`331.68 ms`) plus algebraic identity suite (`73.05 ms`). Verified dynamically on `GTX 1650` across all `256/256` `imm8` values (`16,384` hardware evaluations, `0` mismatches).
- **`SHF.L/R` (`rattle_sm75_shf_funnel`)**: Exact 64→32 funnel shifter covering all 4 Turing hardware modes (`SHF.L.W`, `SHF.L.CLAMP`, `SHF.R.W`, `SHF.R.CLAMP`) without unsigned shift overflow. Proved in Z3 `QF_BV` (including lifted BMI2 `shlx`/`shrx`, `693.89 ms`) and verified on `GTX 1650` across shifts `0..64` × `32` corner/random pairs × `4` modes (`8,320` hardware evaluations, `0` mismatches).
- **`IMAD.WIDE.U32` (`rattle_sm75_imad_wide_lo`, `rattle_sm75_imad_wide_carry`)**: Exact 32×32+64→64 MAC + exact 65-bit carry-out bit. Proved in AnTT (`thm-imad-wide-exact-recon`, `thm-imad-wide-no-mul-overflow`, `thm-imad-wide-carry-iff`), Z3 `QF_UFBV` (lifting Rattle's `-O3` `ADD` carry-flag `setb`/`cmovb` codegen cleanly via `imul64_uf` congruence closure, `353.0 ms` / `27.41 ms`) + `QF_NRA` (`1.56 ms`), and verified on `GTX 1650` (`4,096` triples with `1,091` carry-out=1 wraparounds, `0` mismatches).

### H2 — IEEE-754 Binary32 Hardware FPU (`.FTZ`, `FMNMX`, `F2I.S32.TRUNC`, `FFMA`)
- **`.FTZ` (`rattle_sm75_ftz_fp32`)**: Hardware subnormal flush preserving sign bit (`±subnormal → ±0.0`, normals/zeros/infinities/NaNs unchanged). Proved idempotent in AnTT, proved across all `2^32` binary32 inputs in Z3 `QF_BV` (`13.19 ms`) + **Native IEEE-754 `QF_FPBV` (`6.46 ms`)**, and exhaustively certified across all `4,294,967,296` inputs via `mul.ftz.f32 x, 1.0f` on physical `GTX 1650` (`0` mismatches).
- **`FMNMX` (`rattle_sm75_fmnmx_fp32`)**: Turing `min.f32`/`max.f32` IEEE-754-2008 `minNum`/`maxNum` semantics (signed-magnitude total order key with `-0.0 < +0.0`, single-NaN returns non-NaN operand). Proved in AnTT, proved across all `2^65` input pairs in Z3 `QF_BV` (`121.08 ms`) + **Native IEEE-754 `QF_FPBV` (`544.96 ms`)**, and verified dynamically on `GTX 1650` across a `24 × 24 × 2 = 1,152`-case corner matrix (`0` mismatches; empirical hardware dual-NaN payload observed as `0x7fffffff`).
- **`F2I.S32.TRUNC` (`rattle_sm75_f2i_s32_sat`)**: Saturating binary32 → signed 32-bit integer truncation (`NaN → 0`, `|x| < 1 → 0`, `x ≥ +2^31 → INT32_MAX`, `x ≤ -2^31 → INT32_MIN`). Proved in Z3 `QF_BV` and against **Native IEEE-754 `Z3_mk_fpa_to_sbv(RTZ)` in `QF_FPBV`** across all `2^32` inputs via a machine-checked 35-obligation exhaustive exponent partition (`1.31 s`), and **exhaustively certified across all `4,294,967,296` inputs on physical `GTX 1650` in `0.107 s`** (`0` mismatches; `16,777,214` NaNs → `0`, `2,130,706,432` sub-unit → `0`, `813,694,977` pos-saturated, `813,694,977` neg-saturated, `520,093,696` in-range exact truncations; `65,536/65,536` live cross-check against `rattle_sm75_datapath_proved.so`).
- **`FFMA` vs `FMUL+FADD` (`OrderedField R` + `RattleFloats.Ieee` + Silicon)**: Proved single-rounding cancellation superiority & bounded finiteness in AnTT, and verified live on `GTX 1650` using `(1 + 2^-13) * (1 - 2^-13) + (-1.0)`: non-fused `mul.rn + add.rn` suffers 100% catastrophic cancellation (`0x00000000`) while `fma.rn` preserves exact `-2^-26` (`0xb2800000`), and all four hardware rounding modes (`RN/RZ/RM/RP`) match exact IEEE-754 behavior on both `+(1 + 2^-23)^2` and `-(1 + 2^-23)^2`.

### H3 — 32-Bank Shared-Memory Hardware Crossbar & XOR Bank-Swizzle
- **`rattle_sm75_smem_swizzle_xor`**: 5-bit XOR bank swizzle (`col ^ row` over `[0, 31]`). Proved to be an involution and a bijection in both rows and columns in AnTT (`thm-xor5-involution`, `thm-xor5-row-bijective`, `thm-xor5-col-bijective`) AND directly on compiled x86-64 machine code in Z3 `QF_BV` (`5.42 ms` + `7.23 ms`).
- **`rattle_sm75_smem_bank_conflicts`**: Exact 32-bank × 4-byte crossbar transaction counter with hardware broadcast deduplication.
- **Physical `GTX 1650` `%clock` Microbenchmark (`512` serial dependent `ld.shared.u32` loads per warp, median of `7` timed runs after `2` warmups):**

| Access Pattern | Rattle Model Prediction | GTX 1650 Median (`512` LDS) | Measured `cyc/LDS` | Hardware Observation |
|---|---:|---:|---:|---|
| `stride_1_conflict_free` | `1`-way | `13,328` cyc | `26.03` | Baseline 1-transaction shared-memory latency |
| `broadcast_all_lane0` | `1`-way | `13,328` cyc | `26.03` | Exact hardware broadcast deduplication (`+0.00` cyc) |
| `rattle_xor_swizzle_col7` | `1`-way | `13,328` cyc | `26.03` | Proved XOR swizzle eliminates 32-way column conflict (`+0.00` cyc) |
| `stride_2_2way` | `2`-way | `13,330` cyc | `26.04` | 2-way conflict absorbed inside 2-cycle replay window |
| `stride_4_4way` | `4`-way | `14,356` cyc | `28.04` | Replay serialization onset (`+2.01` cyc) |
| `stride_8_8way` | `8`-way | `18,452` cyc | `36.04` | Exact `+2.00` cyc/extra replay (`+8.00` cyc vs 4-way) |
| `stride_16_16way` | `16`-way | `26,644` cyc | `52.04` | Exact `+2.00` cyc/extra replay (`+16.00` cyc vs 8-way) |
| `stride_32_32way` | `32`-way | `43,028` cyc | `84.04` | Exact `+2.00` cyc/extra replay (`+32.00` cyc vs 16-way) |

### H4 — 6-Barrier Hardware Scoreboard (`B0..B5`) & Live Silicon RAW Hazard Injection
- **`rattle_sm75_verify_pipeline_hazards`**: Verifies RAW (`rc=1/2`), WAW (`rc=3`), and WAR (`rc=4`) hazards across Turing's 6 async scoreboard barriers (`B0..B5`) and 255 GPRs (`RZ=255` immune), tracking 17-bit packed control words (`stall[41..44]`, `yield[45]`, `wr_bar[46..48]`, `rd_bar[49..51]`, `wait_mask[52..57]` in `hi64`, bits `105..121` of the 128-bit Turing SASS word).
- **Live Silicon Hazard Injection (`S5` on physical `GTX 1650`)**:
  - Compiled `ldg_dep_test` with a live sentinel `mov.u32 %r0, 0xDEAD0000` followed by predicated `@%p0 ld.global.cg.u32 %r0, [%rd0]` (`slot 5`, `rd=R0`, `wr_bar=B5`) and consumer `add.u32 %r1, %r0, 1` (`slot 6`, waiting on `B5` via `hi` bit `57`).
  - **Clean cubin**: Rattle scoreboard returns `rc = 0`; physical `GTX 1650` outputs exact **`0x12345679`** (`0x12345678 + 1`).
  - **Mutated cubin** (cleared `wait_mask` bit `5` on `slot 6` + set `stall = 1` on slots `5..6`): Rattle scoreboard immediately catches the RAW hazard (`rc = 393217 = (6 << 16) | 1`, slot `6`, hazard code `1`), and executing the mutated cubin live on physical `GTX 1650` reads the stale pre-load sentinel before `LDG` returns from memory, corrupting output to **`0xdead0001`**!

---

## 3. `libz3.so.4` Machine-Code Translation Validation Summary (`8/8` Leaves)

| Compiled x86-64 Leaf (`.rattle.text`) | Size / Insns | Core TV (`UNSAT`) | Extra Universal Theorem (`UNSAT`) | 1-Byte x86-64 Mutation (`SAT`) |
|---|---:|---|---|---|
| `rattle_sm75_lop3_lut` | `292 B` / `84` | `QF_BV` (`331.68 ms`) | `QF_BV` AND/OR/XOR3/MUX/MAJ3 (`73.05 ms`) | `imm8` shift `7→6` (`34.64 ms`, `imm8=0x88`) |
| `rattle_sm75_shf_funnel` | `123 B` / `42` | `QF_BV` (`693.89 ms`) | `QF_BV` total all 4 modes | mode bound `3→2` (`79.03 ms`, `mode=3`) |
| `rattle_sm75_imad_wide_lo` | `31 B` / `11` | `QF_UFBV` (`353.00 ms`) | `QF_UFBV` total | `add→sub` (`32.54 ms`) |
| `rattle_sm75_imad_wide_carry` | `20 B` / `7` | `QF_UFBV` (`27.41 ms`) | **`QF_NRA`** `a*b < 2^64` (`1.56 ms`) | `setb→setae` (`8.73 ms`) |
| `rattle_sm75_ftz_fp32` | `69 B` / `19` | `QF_BV` (`13.19 ms`) | **Native `QF_FPBV`** `2^32` FTZ (`6.46 ms`) | `cmovl→cmovge` (`7.20 ms`, `bits=0x80002000`) |
| `rattle_sm75_fmnmx_fp32` | `258 B` / `59` | `QF_BV` (`121.08 ms`) | **Native `QF_FPBV`** `2^65` `minNum`/`maxNum` (`544.96 ms`) | `setge→setl` (`69.81 ms`) |
| `rattle_sm75_f2i_s32_sat` | `176 B` / `45` | `QF_BV` 35-case (`66.78 s`) | **Native `QF_FPBV`** 35-case `2^32` vs `fpa_to_sbv(RTZ)` (`1.31 s`) | threshold `158→157` (`183.68 ms`, `bits=0x4effffff`) |
| `rattle_sm75_smem_swizzle_xor` | `30 B` / `10` | `QF_BV` (`5.42 ms`) | `QF_BV` involution + row/col bijection (`7.23 ms`) | `xor→or` (`11.39 ms`, `row=30, col=16`) |

*Note:* The two loop-bearing exports (`rattle_sm75_smem_bank_conflicts` at `400 B` and `rattle_sm75_verify_pipeline_hazards` at `1,216 B`) are verified by Rattle `theorem` + `typing` + unconditional `verdict -O3 --no-fallback`, audited non-constant-folded in `.rattle.text`, validated dynamically across `4,000` randomized/adversarial FFI calls (`0` mismatches), and directly qualified against live `GTX 1650` `%clock` and RAW hazard injection.

---

## 4. Honest Boundary & What Remains Outside Proved Scope (H5)

We explicitly separate **machine-checked theorems** from **empirical silicon qualification** and **irreducible external hardware/driver TCB**:

1. **Formally proved (machine-checked, zero global axioms):**
   - `GpuSm75DatapathTheory.antt` (`69/69` decls in both AnTT kernels `new` + `proved`).
   - Pure-Rattle `-O3 --no-fallback` `rattle_sm75_datapath_proved.so` (`7/7` stages, `ZERO --unproved`).
   - Compiled x86-64 machine-code TV of `8/8` scalar hardware models in `libz3.so.4` (`QF_BV`, `QF_UFBV`, `QF_FPBV`, `QF_NRA`), including `35`-case exhaustive `2^32` `F2I.S32.TRUNC` equivalence to IEEE-754 `fp.to_sbv(RTZ)`.
2. **Empirically qualified on physical `NVIDIA GeForce GTX 1650` (`TU117`, `sm_75`), NOT RTL-proved:**
   - Exhaustive `2^32` `F2I.S32.TRUNC` + `2^32` `FTZ` (`8.59B` hardware evals), `256/256` `LOP3.LUT`, `4`-mode `SHF`, `IMAD.WIDE`, `1,152` `FMNMX` pairs, `FFMA` cancellation & 4 rounding modes, `%clock` 32-bank crossbar ramp, and live stripped-barrier RAW hazard injection.
3. **Irreducibly outside external proof without NVIDIA internal RTL & signed firmware:**
   - NVIDIA's proprietary Turing `TU117` Verilog/RTL netlists, transistor layouts, and silicon fabrication physics (ECC/SEU/thermal/voltage faults).
   - Closed-source `libcuda.so`, GPU System Processor (GSP) firmware/microcode, MMU/TLB hardware page-table walker, L1/L2 cache coherence FSMs, and SM warp-scheduler fairness/arbitration policies.
   - Multi-SM weak memory ordering (`PTX`/`sm_75` scoped release/acquire) and full `IMAD`/`FADD`/`DMMA`/`HMMA` tensor-core datapaths (orthogonal workstreams).

---

## 5. Reproducibility & Published Files

Every file in this directory is pure UTF-8 source or machine-generated JSON/text receipt (zero binaries, zero NUL bytes, zero secrets) with SHA-256 digests recorded in `SHA256SUMS.txt`:

- `GpuSm75DatapathTheory.antt` & `antt-project.json` — H1–H4 AnTT formal theory (`69/69` decls, dual-kernel verified).
- `rattle_sm75_datapath.rt`, `SpecLib.antt`, `Invariants.antt`, `Lib.antt`, `build_sm75_datapath.py` — Pure-Rattle `-O3 --no-fallback` build pipeline.
- `verify_dp_z3_tv.py` — Independent `libz3.so.4` x86-64 machine-code lifter & TV suite (`QF_BV`/`QF_UFBV`/`QF_FPBV`/`QF_NRA` + 1-byte mutations).
- `verify_dp_ffi_and_mutants.py` — `421,588`-call FFI oracle + `12/12` negative proof-soundness mutant harness.
- `qualify_datapath_on_gtx1650.py` — Physical `GTX 1650` (`sm_75`) `S1–S5` silicon qualification suite.
- `receipts/` — `dual_kernel_receipt.json`, `build_receipt.json`, `z3_x86_datapath_tv_receipt.json`, `leaf_disassembly.txt`, `ffi_mutants_receipt.json`, `gtx1650_datapath_qual_report.json`.
