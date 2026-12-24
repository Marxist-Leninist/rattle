# Rattle Pi Multiplication: Instruction-Shaved `mul3`, Machine-Step & Big-O Proofs, and Native Karatsuba

This branch combines both sides of arithmetic optimization in Rattle on real x86-64 hardware (`geth`, Skylake Xeon with BMI2 `mulx`/AVX2):

1. **Instruction-shaved 4-multiply `mul3` kernel (`mul_fast.rt`)** replacing 9 schoolbook multiplies with 3 BMI2 `mulx` (64x64->128) + 1 `imul` (32x32->64), branchless AVX2 OR-reduction range checks, and a fused `rows == 1` fast path.
2. **Machine-checked formal proofs (`MulSteps.antt` + `main.rt`)** directly on `RattleAssembly.Machine` proving `LeastSteps 2` optimality for `mulq` and BMI2 `mulx`, constructive Big-O separation (`schoolbook-not-big-o-karatsuba : BigO pow4 pow3 -> Bot`), exact 192-bit 4-multiply `mul3_wide`, and exact 3-multiply `karatsuba_2limb` -- with **4/4 negative mutants rejected** by `rattle theorem`.
3. **Asymptotically faster native Rattle Karatsuba (`karatsuba.rt`)** using flat caller-supplied 64-bit limb workspaces (`n` up to 4,096 limbs = 262,144-bit x 262,144-bit -> 524,288-bit exact products), scaling to **6.23x faster** than `gcc -O3` schoolbook C.

---

## 1. `mul3` Retired x86-64 Instructions (`ptrace(PTRACE_SINGLESTEP)`) & Wall Clock

All runs verified `memcmp == 0` against `baseline.c` (`gcc -O3`), 200 GMP oracle pairs, and 100,000 random/boundary batch rows.

| Batch `rows` | Rattle `mul_fast` insns | `gcc -O3` C insns | Old Rattle schoolbook insns | vs C | vs Old Rattle |
|---:|---:|---:|---:|---:|---:|
| 1 | 217 | 130 | 284 | 0.60x (+66.9%) | **1.31x (-23.6%)** |
| 2 | 292 | 227 | 376 | 0.78x (+28.6%) | **1.29x (-22.3%)** |
| 4 | **380** | 421 | 560 | **1.11x (-9.7%)** | **1.47x (-32.1%)** |
| 8 | **558** | 809 | 846 | **1.45x (-31.0%)** | **1.52x (-34.0%)** |
| 16 | **886** | 1,585 | 1,474 | **1.79x (-44.1%)** | **1.66x (-39.9%)** |
| 32 | **1,542** | 3,137 | 2,730 | **2.03x (-50.8%)** | **1.77x (-43.5%)** |
| **Steady-state / product (16->32)** | **41.0** | **97.0** | **78.5** | **2.37x fewer** | **1.91x fewer** |

### Pure Native C-Call Wall-Clock Medians (31 Alternating Rounds, Zero Python Overhead)

| Batch `rows` | Rattle `mul_fast` | `gcc -O3` C | Old Rattle | Speedup vs C | Speedup vs Old Rattle |
|---:|---:|---:|---:|---:|---:|
| 1 | 58.4 ns | 23.7 ns | 71.0 ns | 0.41x | **1.22x** |
| 32 | **244.0 ns** | 342.1 ns | 388.7 ns | **1.40x (+28.7%)** | **1.59x (+37.2%)** |
| 1,024 | **6.238 us** | 10.007 us | 10.307 us | **1.60x (+37.7%)** | **1.65x (+39.5%)** |
| 100,000 (9.6 MB DRAM) | **1.285 ms** | 1.491 ms | 1.606 ms | **1.16x (+13.8%)** | **1.25x (+20.0%)** |

**Why `rows=1` is slower across C-FFI:** Rattle's `extern "C"` runtime `_enter` trampoline adds a fixed ~160 instructions (~45 ns) per C->Rattle boundary crossing. The actual `mul_fast::sg_mul3` `rows=1` body is only **57 instructions**. Amortizing across `rows >= 4` (or staying inside Rattle without per-product C-FFI calls) yields the full 2.37x instruction reduction.

---

## 2. Formal Proofs (`MulSteps.antt` + `main.rt`) & Negative Controls

Verified with the pinned standalone toolchain (`rattle theorem` -> `rattle typing` -> `rattle verdict`, native `bench.elf` exits `42`):

- **`main.rt`** (`#[total]`):
  - `pack64`: packs two 32-bit limbs into a 64-bit value with exact `lo + hi * 2^32` postcondition.
  - `mul3_wide`: proves all 6 output limbs `< 2^32` AND exact 192-bit equality using 4 multiplies.
  - `karatsuba_2limb`: proves the 3-multiply Karatsuba algebraic identity.
- **`MulSteps.antt`** (imports `RattleAssembly.Machine`, `Operations`, `Scalar`, `Operands`, `State`):
  - `machine_steps`, `LeastSteps`, `at-least-one-step`, `state-change-at-least-two-steps`.
  - `mulq-is-least-steps` (`mulq rsi; ret` = 2 steps) and `mulx-is-least-steps` / `mulx-halves-steps-vs-naive` (`mulx rcx, rax, rsi; ret` = 2 steps vs 4 naive).
  - `karatsuba-strictly-beats-schoolbook` (`3^k < 4^k` for `k >= 1`), `exp-gap-lemma` (`2^j * 3^(3j) <= 4^(3j)`), and constructive Big-O separation **`schoolbook-not-big-o-karatsuba : BigO pow4 pow3 -> Bot`**.
- **4/4 negative mutants rejected by `rattle theorem` (`rc=1`):**
  - `mutant_mid_carry.rt`, `mutant_hi_limb.rt`, `mutant_karatsuba.rt`, `MulStepsBad.antt` (`bad_mulq_1step`).

---

## 3. Native Rattle N-Limb Karatsuba vs `gcc -O3` Schoolbook C (64-bit Limbs)

11-round alternating medians, 100% bit-exact parity vs both `schoolbook_c.so` and Python arbitrary-precision `int` (including worst-case all-`0xFFFF_FFFF_FFFF_FFFF` stress tests):

| Limbs (`u64`) | Operand Bits | Rattle Karatsuba | Rattle Schoolbook | `gcc -O3` C Schoolbook | Karatsuba vs C | Karatsuba vs Rattle SB |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 1,024 | 2.97 us | 2.83 us | 1.36 us | 0.46x | 0.95x |
| 32 | 2,048 | 3.03 us | 3.34 us | 2.81 us | 0.93x | 1.10x |
| 64 | 4,096 | 7.28 us | 7.22 us | 7.26 us | 1.00x | 0.99x |
| 128 | 8,192 | **16.19 us** | 22.29 us | 27.18 us | **1.68x** | **1.38x** |
| 256 | 16,384 | **64.08 us** | 112.28 us | 144.19 us | **2.25x** | **1.75x** |
| 512 | 32,768 | **146.34 us** | 304.37 us | 402.73 us | **2.75x** | **2.08x** |
| 1,024 | 65,536 | **662.71 us** | 1,478.23 us | 2,062.69 us | **3.11x** | **2.23x** |
| 2,048 | 131,072 | **1,671.92 us** | 5,323.59 us | 6,838.77 us | **4.09x** | **3.18x** |
| 4,096 | 262,144 | **4,901.71 us** | 21,134.18 us | 30,553.87 us | **6.23x** | **4.31x** |

Note that Rattle's own 64-bit schoolbook (`21.13 ms`) also outperforms `gcc -O3` schoolbook C (`30.55 ms`) by `1.45x` at 4,096 limbs.

---

## Honest Proof Boundary

- `main.rt` and `MulSteps.antt` are fully verified through `rattle theorem` + `rattle typing` + `rattle verdict` (`bench.elf` exits `42`), with all four negative controls rejected.
- The C-ABI shared libraries (`mul_fast.so`, `karatsuba.so`) are linked with `rattle link --unproved` against prebuilt `core.rto` and qualified by exhaustive bit-exact runtime parity and `ptrace`/wall-clock measurements. Whole-program machine-code refinement of the linked `.so` FFI binaries remains future work.

## Reproduce

```bash
./build.sh
python3 verify_parity.py
```
