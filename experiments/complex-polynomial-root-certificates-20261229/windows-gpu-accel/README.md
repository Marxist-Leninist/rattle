# Pure-Rattle Windows CPU + NVIDIA GPU (`sm_75`) Bounded Exact Contour-Winding & Horner Accelerator

> **Scope & Trust Boundary (Read First):**
> 1. **Formally Proved (Linux x86-64 Preview 4):** `proved_gpu_core/` is a 100% pure-Rattle (`#![dialect(Rattle)]`, zero `unsafe`, zero axioms, zero `--unproved`) whole-program proved crate implementing the exact scalar mathematics of the GPU kernels (32-bit-split 64×64→128 wide multiplication, exact 128-bit comparison, exact 124-bit 2×2 determinant sign over $\mathbb{Z}$ for $|x|,|y| \le 2^{62}-1$, fail-closed domain/zero-exclusion/ray-crossing edge evaluator, and zero-overflow Gaussian integer Horner step). Verified by `cargo-rattle prove --offline --no-cache` (`Proved`, verdict ELF SHA-256 `bafcb4a6e2ba109bc86b58a9e085ea6daf9cc1b2db8c32d4a3ca297f8917ad93`), `cargo-rattle strength --offline --deny-loose` (**15 fixed, 0 loose, 0 open**), `cargo-rattle test --offline`, 6 zero-axiom AnTT theorems in `proofs/Lib.antt`, and **8/8 negative proof mutants rejected**.
> 2. **Native Windows NVIDIA GPU (`sm_75`, Unproved Backend — Hardware-Qualified):** `poly_roots_gpu_kernels.rt` implements the exact same fail-closed algorithms in three GPU entry kernels (`poly_gpu_edge_winding_i64`, `poly_gpu_contour_reduce_u32`, `poly_gpu_eval_horner_i64`), compiled directly by Rattle's native Windows `emit_ptx.exe --target sm_75` (`0.1.0-scagi-gpu`, commit `829d9778f38f`) with **zero hand-written PTX**, assembled by NVIDIA `ptxas.exe` CUDA 12.9 (`-arch=sm_75 -O3`, **0 bytes stack, 0 spill stores, 0 spill loads**), and executed on physical Windows 11 **NVIDIA GeForce RTX 2060** via `C:\Windows\System32\nvcuda.dll` (Driver `610.88`). No formal theorem covers PTX emission or NVIDIA `ptxas`/SASS lowering; the GPU binary is qualified via differential exact-integer testing, live mutation controls, and fail-closed CPU fallback.
> 3. **Native Windows x86-64 CPU (`--unproved` Preview — Behavioral & Parity Qualified):** `poly_roots.exe` is compiled natively on Windows 11 (`x86_64-windows`, `-O3 --whole-program`) and handles full arbitrary-precision solving and exact fallback for any contour/edge exceeding the GPU's signed 62-bit scaled-integer domain. Nothing models Windows PE execution in Rattle's proof checker; Windows CPU results are behavioral qualification, not Windows machine-code proofs.

---

## Architecture: Fail-Closed Bounded GPU Acceleration + Exact Arbitrary-Precision CPU Fallback

Polynomial root isolation over $\mathbb{Q}(i)$ requires arbitrary-precision arithmetic for deep clusters and high-degree rational contours, while most moderate-precision contour edges fit in signed 62-bit common-denominator integers ($|v| \le 2^{62} - 1$, whose 2×2 cross-products fit strictly in 124 bits with zero overflow).

- **`poly_gpu_edge_winding_i64`** (31 regs, 0 stack, 0 spills):
  - Checks `host_domain_ok == 1` and $|x_0|,|y_0|,|x_1|,|y_1| \le 2^{62}-1$. Any violation writes `STATUS_FALLBACK_CPU (2)` immediately (fail-closed, zero silent wraparound).
  - Validates enclosure sign ordering (`STATUS_INVALID (4)` on malformed flags) and zero-exclusion + non-zero endpoints (`STATUS_ZERO_NOT_EXCLUDED (3)`).
  - Computes exact 128-bit determinant sign via 32-bit-split `u64 × u64 → (hi, lo)` and exact half-open positive-ray crossing code (`0`, `1` = +1, `2` = -1).
- **`poly_gpu_contour_reduce_u32`** (19 regs, 0 stack, 0 spills):
  - Bounds-checks contour edge slices and reduces `net_winding = up - down`, propagating any `STATUS_INVALID`, `STATUS_ZERO_NOT_EXCLUDED`, or `STATUS_FALLBACK_CPU` fail-closed to the contour status.
- **`poly_gpu_eval_horner_i64`** (30 regs, 0 stack, 0 spills):
  - Evaluates exact integer-scaled Gaussian Horner recurrence $2^{d \cdot s} P((z_x + i z_y)/2^s)$ with per-step $|v| \le 2^{30}$ and total shift $\le 30$ guards, trapping any overflow cleanly to `STATUS_FALLBACK_CPU (2)`.

---

## Verified Receipts (`DESKTOP-IE6N3FB`, Windows 11 + RTX 2060 `sm_75`, & `geth` Linux Preview 4)

### 1. Native Windows PTX Emission & `sm_75` CUBIN Assembly
- `rattle.exe` (`0.1.0-scagi-gpu`, commit `829d9778f38f`, SHA-256 `a7f703947bf13b3e9593f41dddb6ac7c11e9bf2a5d56ad98c54c15bd1a4f3e2b`)
- `emit_ptx.exe` (`0.1.0-scagi-gpu`, commit `829d9778f38f`, SHA-256 `252f894ea80336a360c6a05604366230c3a7f9a9540bd81c02b19ef26ef4fcd3`)
- `ptxas.exe` (CUDA 12.9 V12.9.86, SHA-256 `bb89f22b3afe5d63141c5d83838c7aff9df66171a02d3c501376c8d7904eae0b`)
- `poly_roots_gpu_kernels.rt` (14,796 B, SHA-256 `acc1dfc10f423b4283222b403e4ffacf98c982cc79836e0fa5bf32efb41fb7e1`)
- `poly_roots_gpu_kernels.ptx` (21,794 B, SHA-256 `d2630f2e05ab46b9849dfadcc21071b1132a7573f99dca0317d7f108b6799f10`)
- `poly_roots_gpu_kernels.sm75.cubin` (16,296 B, SHA-256 `53a6b37aabc1a8cc26b952ba59941c376c5c808713dd85155ddba5ee9d2110cd`)

### 2. Physical RTX 2060 Hardware Qualification (`win-gpu-kernels-receipt.json`)
- **Suite 1 — Adversarial 124-bit Edge & Contour Oracle**: **25,308 edges / 256 contours** (including 124-bit near-collinear pairs where 64-bit multiplication overflows, all 256 4-bit box-sign combinations, `i64::MIN`/`i64::MAX`, zero endpoints, invalid slices, and geometric loops with windings `[+1, -1, +2, 0]`) -> **0 mismatches** (`0.165 ms` GPU kernel).
- **Suite 2 — Bounded Gaussian Horner + Overflow CPU Fallback**: **10,000 points** (`1,474 STATUS_OK` + `8,526 STATUS_FALLBACK_CPU`) -> **0 mismatches** (`0.1801 ms` GPU kernel).
- **Suite 3 — 100,000-Edge / 1,000-Contour Throughput Benchmark**: **0.1167 ms median GPU kernel time** (~**857M exact 124-bit edges/sec**, **2,076.9×** faster than Python CPU oracle kernel time; **0 / 100,000 mismatches**).
- **Suite 4 — Live Physical GPU Mutation Controls**: **3/3 caught** (flipped edge sign, zero-containing box enclosure, 62-bit overflow contour fallback propagation).

### 3. Native Windows x86-64 CPU + RTX 2060 Hybrid 27-Polynomial Verification (`win-hybrid-27poly-receipt.json`)
- Native Windows `-O3 --whole-program` `poly_roots.exe` (466,944 B, SHA-256 `49b9ed98e2f344720ca8e9489d8d9962515a2349cb7b063bec640c5b09eabd0b`):
  - **27/27 polynomials** solved & verified (131 distinct roots, 222 counting multiplicity): **64.312 s** native Windows CPU vs **146.065 s** Python (**2.27× overall**, up to **16.3×** on `degree-64-repeated` and **17.2×** on `complex-cluster-32-bit`).
  - **Hybrid RTX 2060 + Arbitrary-Precision CPU Fallback across all 262 real contours (1,333 real edges)**:
    - **156 / 262 contours (785 / 1,333 edges)** verified directly on RTX 2060 (`3.1585 ms` total GPU kernel time).
    - **106 / 262 contours (548 / 1,333 edges)** exceeding signed 62-bit common-denominator scaling (`wide-dynamic-range`, `roots-of-unity-7/12/16`, `degree-20-distinct`) explicitly tripped GPU `STATUS_FALLBACK_CPU (2)` and passed exact arbitrary-precision CPU verification with **0 mismatches**.
  - **182/182 corrupted certificates rejected** by both native Windows CPU and Hybrid GPU+CPU verifiers.
  - **27/27** bidirectional Python certificates verified; **6/6** unsupported inputs rejected; **27+8** `ray` CLI checks passed; `self-test` passed; **3/3** `cargo-rattle.exe test --offline` passed; **11/11** `platform_smoke.py --target windows-x86_64` passed with bit-identical `certificate_sha256 = 26706940407dd8cd4e4685a3fd6306ced8b9334bbeaa6176d5559fc6a09a4313`.

### 4. Linux Preview 4 Whole-Program Formal Proof (`proved_gpu_core/`)
- `cargo-rattle prove --offline -j 2 --no-cache`: **Proved** (5 steps, 33.1 s), whole-program ELF `bafcb4a6e2ba109bc86b58a9e085ea6daf9cc1b2db8c32d4a3ca297f8917ad93` executed (`rc=0`).
- `cargo-rattle strength --offline --deny-loose`: **15 fixed, 0 loose (0 on purpose), 0 open** (20.4 s).
- `cargo-rattle test --offline`: **1/1 passed** (`0.03 s`).
- Negative proof mutants (`gpu-core-mutants-receipt.json`): **8/8 rejected** (`rc=101`).
