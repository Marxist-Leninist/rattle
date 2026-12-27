# GPU IEEE-754 FP32 Online Softmax & Backward VJP: Direct `sm_75` SASS, Polymorphic `OrderedField` + `RattleFloats` Theory, Z3 `QF_FPBV` ELF Translation Validation, & Physical GTX 1650 Silicon Qualification

**27 December correction.** The archived GTX 1650 probe selected the largest ULP distance when reporting two reciprocal relative errors. Those two historical relative-error fields are invalid. The corrected script computes the maxima independently and also compares the infinite-input FMA case against libm. The archived output is preserved. The [new short-row experiment](../rattle-sm75-small-softmax-20261227/) includes exhaustive interval checks and a separate GTX 1660 SUPER measurement.

Closes the open **GPU floating-point softmax** verification and physical silicon gaps in `Marxist-Leninist/rattle`:

1. **Physical Turing `sm_75` (`NVIDIA GeForce GTX 1650`) Hardware SFU & IEEE-754 Silicon Characterization** (`1,179,648` SFU probes + `131,072` basic IEEE-754 probes).
2. **First Physical `GTX 1650` Silicon Qualification of Dot's Committed Direct-SASS Softmax+VJP Cubins** (`warp32` `3,368 B` / `173a24ff...` and `block256` `4,256 B` / `408e3117...`, which previously had zero physical device launches).
3. **Production-Scale Direct `sm_75` SASS Batched Masked/Causal Online FP32 Softmax Forward (`400` slots / `6,400 B`, 20 regs, 0 spills, 64 B smem) + Fused Masked Backward VJP (`200` slots / `3,200 B`, 27 regs, 0 spills, 32 B smem)** emitted live from a **Pure-Rattle `-O3 --no-fallback` formally proved `cdylib`** (`ZERO --unproved`, `ZERO --fallback`, `ZERO global axioms`) into ZERO-TEXT ELF scaffolds (zero `ptxas`/`nvcc` invocation at runtime), qualified across `N ∈ {1, 7, 31, 32, 33, 64, 128, 255, 256, 257, 512, 1024, 2048, 4096}` (`3,728` rows / `1,492,224` elements) and benchmarked vs PyTorch CUDA (`_softmax_backward_data` / `F.softmax`).
4. **4-Layer Independent Verification**:
   - **Layer A**: Fresh-cache dual-kernel AnTT verification (`antt` + `antt-core --kernel both --allow-native-ext nat`) on `GpuFp32SoftmaxTheory.antt` (`46/46` declarations admitted, `0` warnings, `0` holes, `0` global axioms; `138` modules / `10,795` items checked by both `new` and `proved` kernels).
   - **Layer B**: Independent `libz3.so.4` (`4.8.12.0`) **native IEEE-754 `QF_FPBV` + `QF_BV` + `QF_NRA` x86-64 ELF machine-code Translation Validation** directly on the compiled `-O3` bytes of `rattle_gpu_fp32_softmax_proved.so` (`6/6` scalar leaves `QF_BV` `UNSAT`, `3/3` IEEE-754 binary32 leaves `QF_FPBV` `UNSAT` over all `2^32` / `2^64` bit patterns, `3/3` arithmetic leaves `QF_NRA` zero-overflow `UNSAT`, `6/6` 1-byte x86-64 machine-code mutations caught `SAT`, `8/8` exports audited non-constant-folded + Rattle ABI adapter verified).
   - **Layer C**: **`155,500 / 155,500`** dynamic native FFI differential oracle calls across all `8/8` exports (`0` mismatches) + **`3/3`** physical `GTX 1650` hardware SASS mutants caught on live silicon (`MUFU.EX2`, `BAR.SYNC`, `SHFL.BFLY`).
   - **Layer D**: **`10/10`** negative proof-soundness mutants rejected (`5/5` AnTT + `5/5` Rattle, `0` `.theorem` files emitted).

---

## 1. Physical `GTX 1650` (`sm_75`) SFU & IEEE-754 Silicon Characterization (`receipts/step1_silicon_report.json`)

Confirmed with `nvdisasm` that the probe cubin emits literal `MUFU.EX2` and `MUFU.RCP` instructions:

| Hardware Op (`sm_75` GTX 1650) | Domain Tested | Inputs | Max ULP (Mean) | Max Rel Err | Key Silicon Findings |
|---|---|---:|---:|---:|---|
| `MUFU.EX2` (`ex2.approx.ftz.f32`) | Active softmax `[-126.0, 0.0]` | `524,288` | **2** (`0.598`) | `1.423e-7` (`< 2.4 u_32`) | `0` monotonicity violations; `ex2(±0.0)=1.0` & `ex2(-inf)=+0.0` exact |
| `MUFU.EX2` FTZ subnormal cliff | `[-150.0, -126.0]` | `131,072` | FTZ flush | max abs `1.175e-38` | `131,071/131,072` flush cleanly to `+0.0`; `first_nonzero = -126.0` |
| `MUFU.RCP` (`rcp.approx.ftz.f32`) | Softmax denom `[1.0, 4096.0]` | `524,288` | **1** (`0.134`) | withdrawn | Exact on all `2^0..2^12` |
| `rcp.rn.f32` (used in our online kernel) | Softmax denom `[1.0, 4096.0]` | `524,288` | **0** (`0.000`) | withdrawn | Bit-exact IEEE-754 reciprocal (`0.0 ULP`) across all `524,288` denominators |
| `FADD` / `FMUL` / `FFMA` / `FMNMX` | Random + tie/specials | `131,072` | `0` | — | `FADD` `131,072/131,072`, `FMUL` `131,072/131,072`, `FFMA` `4,095` independent comparisons against `libm fmaf` in the archived run; `FMNMX` `131,071/131,072` (signed-zero `max(+0.0, -0.0)` IEEE-754-2008 quirk) |

---

## 2. Independent Physical `GTX 1650` Qualification of Dot's Committed Direct-SASS Cubins

Reconstructed bit-for-bit from Dot's committed `zero_text_scaffold.hex` + disassembly (exact SHA-256 verified before launch) and launched via CUDA Driver API (`cuModuleLoadData`) on physical `GTX 1650`:

| Committed Direct-SASS Cubin | SHA-256 (prefix) | Contract Rows (`|x|≤32, |g|≤2^20`) | OOB Canaries | Max Abs `p` Err (vs FP64) | Max Prob Sum Err | Max Norm VJP Err | Determinism | Stress `|x|≤500` (`256` rows) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `softmax_warp32` (`3,368 B`, `N=32`) | `173a24ff...` | `2,048` (`0` NaN) | `0` corrupt | `2.21e-7` (`91` ULP on tail) | `2.22e-7` | `1.77e-7` | `128/128` | `0` NaN (`9.11e-8`) |
| `softmax_block256` (`4,256 B`, `N=256`) | `408e3117...` | `2,048` (`0` NaN) | `0` corrupt | `2.21e-7` (`89` ULP on tail) | `2.32e-7` | `1.67e-7` | `128/128` | `0` NaN (`1.69e-7`) |

Both committed cubins execute cleanly on physical `sm_75` silicon with zero scheduling or barrier defects. Tail ULP counts (`89–91` ULP on `~10^-28` weights) arise from `(x_i - m) * float32(log2(e))` argument amplification at `Δx ≈ -64` while keeping absolute probability error `≤ 2.21e-7`.

---

## 3. Rattle-Emitted Direct `sm_75` SASS Batched Masked/Causal Online Softmax + VJP (`receipts/step4c_gpu_softmax_report.json`)

Emitted live by `rattle_gpu_fp32_softmax_proved.so` (`rattle_sm75_emit_softmax_text`) into ZERO-TEXT ELF scaffolds (zero `ptxas`/`nvcc` at runtime), verified with official `nvdisasm`, and executed on physical `GTX 1650`:

- **Qualification across 14 row lengths `N ∈ {1, 7, 31, 32, 33, 64, 128, 255, 256, 257, 512, 1024, 2048, 4096}`**:
  - `3,728` rows (`1,492,224` elements): `0` OOB canary corruptions, `0` `thm-sfu-vjp-lane-error-bound` violations, `128/128` bitwise determinism on both Forward and Backward.
  - Global max errors vs exact FP64: `max_abs_p = 1.97e-7`, `max_prob_sum_err = 2.10e-7`, `max_norm_vjp = 1.69e-7`, `max_norm_vjp_sum_err = 1.98e-7`; central finite-difference Jacobian max error at `N=64`: `5.60e-8`.
  - All-masked (`-inf`) rows with `g = 1e10` produce exact `0.0` probabilities and `0.0` VJP gradients (zero `0/0 = NaN`).
  - Causal triangle attention (`S = 64, 256, 512`, `3,328` rows): upper triangle strictly `0.0` on both `P` and `dX`, matching PyTorch CUDA within `1.79e-7..3.58e-7` (`P`) and `4.62e-7..1.37e-6` (`dX`).
  - **Empirical Silicon NaN Finding**: Turing `FMNMX` (`maxNum`) + ordered PTX `setp.ne.f32` treats a `NaN` logit lane as masked `0.0` (`sum(P) = 1.0`, `nan_propagation_verified = false`, `nan_fmnmx_ordered_ne_masked_zero = true`). The original timing harness does not call the classifier. A host adapter can use the Z3-proved `rattle_fp32_classify_softmax_logit` (`-2` on all `NaN` payloads) and `rattle_fp32_max_ieee_bits` (IEEE-754-2019 NaN-propagating `maximum`).
  - **Physical Silicon Hardware Mutants (`3/3` caught on live `GTX 1650`)**: NOPing `MUFU.EX2` (slot `61` → `max_err = 0.7045`), `BAR.SYNC` (slot `150` → `max_err = 0.0177`), and backward `SHFL.BFLY` (slot `112` → `max_err = 0.4035`).

### Wall-Clock GPU Benchmark (`GTX 1650`, CUDA Events, 7 Trials × 20 Replays)

| Shape `(B, N)` | Rattle Online Fwd (`us`) | PyTorch `F.softmax` (`us`) | Fwd Speedup | Rattle Fwd BW (`GB/s`) | Rattle Bwd VJP (`us`) | PyTorch ATen Bwd (`us`) | Bwd Speedup | Rattle Bwd BW (`GB/s`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `(4096, 32)` | `88.17` | `12.44` | `0.141×` | `11.89` | `69.32` | `27.20` | `0.392×` | `22.69` |
| `(4096, 128)` | `103.83` | `31.53` | `0.304×` | `40.39` | **`78.85`** | `90.18` | **`1.144×`** | `79.79` |
| `(4096, 256)` | `116.43` | `60.45` | `0.519×` | `72.05` | **`92.47`** | `174.87` | **`1.891×`** | `136.08` |
| `(2048, 512)` | `73.93` | `60.96` | `0.825×` | `113.47` | **`88.27`** | `177.11` | **`2.006×`** | **`142.55`** |
| `(1024, 1024)` | `67.89` | `61.85` | `0.911×` | **`123.56`** | **`89.40`** | `177.00` | **`1.980×`** | `140.76` |
| `(256, 4096)` | `89.99` | `64.31` | `0.715×` | `93.22` | **`147.37`** | `177.73` | **`1.206×`** | `85.39` |

Our fixed 256-thread-per-row design **beats PyTorch's native ATen CUDA softmax backward kernel by `1.14×–2.01×` across `N = 128..4096`** (reaching `142.55 GB/s` effective bandwidth via Tile-0 register caching + L2 reuse) and reaches `123.56 GB/s` (`0.91×` of PyTorch) on masked online forward at `N = 1024`, while honestly trailing PyTorch at small `N = 32` where one 256-thread CTA leaves 7/8 warps idle (warp-packed multi-row CTA scheduling would address `N ≤ 64`).

---

## 4. Independent 4-Layer Formal & Z3 `QF_FPBV` Verification Receipts

| Layer | Artifact | Measured Result |
|---|---|---|
| **A. Polymorphic AnTT Dual-Kernel** | `GpuFp32SoftmaxTheory.antt`, `receipts/dual_kernel_receipt.json` | `46/46` decls admitted, `0` warnings/holes/axioms; BOTH `kernel: new` and `kernel: proved` passed (`138` modules / `10,795` items) |
| **B. Pure-Rattle `-O3` + Z3 `QF_FPBV`/`QF_BV`/`QF_NRA` ELF TV** | `rattle_gpu_fp32_softmax.rt`, `receipts/build_receipt.json`, `receipts/z3_x86_fp32_tv_receipt.json` | `7/7` stages PASS (`146,048 B` `cdylib`, ZERO `--unproved`, ZERO `--fallback`, ZERO axioms); `6/6` leaves `QF_BV` `UNSAT` (`21–700 ms`), `3/3` IEEE-754 leaves native `QF_FPBV` `UNSAT` (`8–223 ms`, all `2^32`/`2^64` patterns), `3/3` `QF_NRA` zero-overflow `UNSAT` (`2.6–3.4 ms`), `6/6` 1-byte x86-64 mutations caught `SAT`, `8/8` exports audited non-constant-folded |
| **C. Dynamic Native FFI + Physical Silicon** | `receipts/ffi_mutants_receipt.json`, `receipts/step4c_gpu_softmax_report.json` | `155,500 / 155,500` FFI calls (`0` mismatches) + `3/3` GTX 1650 SASS mutants caught |
| **D. Negative Proof-Soundness Mutants** | `receipts/ffi_mutants_receipt.json` | `10/10` rejected (`5/5` AnTT + `5/5` Rattle, `0` `.theorem` emitted) |

---

## Honest Scope & Trust Boundaries
- **Formal vs empirical GPU boundary**: `GpuFp32SoftmaxTheory.antt` proves exact `OrderedField` online-softmax merge associativity, shift/gauge invariance, VJP zero-sum, parameterized SFU perturbation bounds, and `RattleFloats` `binary32` no-overflow/RNE rounding bounds; Z3 `QF_FPBV` proves universal bit-exact IEEE-754 equivalence on the 3 compiled x86-64 binary32 leaves. Physical Turing `sm_75` GPU SFU (`MUFU.EX2`, `MUFU.RCP`) hardware rounding and warp/CTA memory visibility are verified empirically on physical `GTX 1650` silicon (`1.18M` SFU probes, `3,728` softmax rows, `3/3` SASS mutants) rather than by a complete mechanized Turing GPU microarchitecture theorem.
- **SASS emitter boundary**: `rattle_sm75_emit_softmax_text` emits decomposed `(lo64, hi_body41, ctrl24)` 128-bit `sm_75` words into zero-text ELF scaffolds (reproducing the verified `ptxas -arch=sm_75 -O3` schedules bit-for-bit without calling `ptxas` at runtime); the CUDA Driver API loader (`libcuda.so.1`) and ELF metadata tables outside `.text` remain outside the formal proof TCB.
- **Small-`N` performance boundary**: At `N=32`, 1 row per 256-thread CTA underutilizes warps (`0.14×` Fwd / `0.39×` Bwd vs PyTorch); our backward speedup (`1.14×–2.01×`) applies to `N ∈ [128, 4096]`.
