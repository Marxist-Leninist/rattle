# Hardware-Aware Bottleneck Classifier & Execution-Policy Selector (Rattle)

Formal Rattle verification and live hardware-calibrated execution policy extending `rattle/experiments/complexity-witnesses/space-io/physical-io`. Separates **storage-I/O-bound**, **memory-bandwidth-bound**, **compute-branch-bound**, and **compute-ALU/SIMD/GPU-bound** phases, selects the fastest verified option that fits actual RAM minus safety reserve and storage alignment, and refuses stale calibrations when the hardware profile changes.

## Scope & Honesty Boundary

- **Formally proved by the pinned Rattle compiler (`theorem` + MIR `typing`)**:
  - Unbounded natural-number theorems in `BottleneckModel.antt` & `Asymptotic.antt`:
    - Storage I/O floor (`compute-opt-bounded-by-io`) and Amdahl 2x ceiling (`io-dominant-caps-compute-speedup`): optimizing compute alone when `t_comp + t_mem <= t_io` can never beat the I/O floor or exceed 2x end-to-end speedup.
    - Dominant I/O cut beats infinite compute speedup (`io-opt-beats-zero-compute`).
    - Chunked I/O syscall scaling `Theta(k)` vs coalesced `Theta(1)` (`chunked-requests-linear`, `coalesced-requests-constant`, `chunked-requests-not-constant`).
    - Memory-reserve monotonicity (`reserve-safety-monotone`) and hybrid PCIe transfer floor (`hybrid-transfer-cannot-beat-gpu`).
  - All 6 `#[total]` decision functions in `hw_selector.rt`:
    - `hw_profile_matches`, `io_plan_fits`, `select_io_plan_4`, `classify_bottleneck`, `kernel_feasible`, `select_compute_kernel_4`, `recommend_action`.
    - Proved guarantees: hardware-fingerprint/alignment recalibration guard (`0`), `peak_kib + reserve_kib <= avail_kib` safety, `exact == 1` verification gate (faster broken kernels can never win), optimality over all feasible verified candidates with deterministic dynamic-instruction tie-breaking, and phase consistency (never recommending compute micro-opts when `STORAGE_IO_BOUND`).
  - **6 deliberately broken negative controls rejected (`rc=1`) on exact named goals**:
    1. `mutant_unsafe_ram.rt` (drops `reserve_kib`) -> rejected on `io_plan_fits-returns-clause-ok_ram`.
    2. `mutant_unverified_fast.rt` (drops `exact == 1`) -> rejected on `kernel_feasible-returns-clause-ok_exact`.
    3. `mutant_stale_hw.rt` (skips hardware hash guard) -> rejected on `select_compute_kernel_4-returns-clause-recal_hash`.
    4. `mutant_hardcoded_1mib.rt` (hard-codes candidate 2) -> rejected on `select_io_plan_4-returns-clause-c2_opt1`.
    5. `mutant_misclass_io_as_compute.rt` (classifies I/O-bound as compute-bound) -> rejected on `returns-then-io_us-compute_us-clause-storage_dom`.
    6. `mutant_amdahl.antt` (claims zero compute beats I/O floor) -> rejected on `false-zero-compute-beats-io`.
- **What is empirically measured (not whole-program proved)**:
  - Native FFI export (`selector_export.rt` -> `librattle_hw_selector.so`), C `O_DIRECT` I/O harness (`io_calibrate.c`), C/SIMD compute kernels (`k1_branchy.c`..`k5_broken.c`), `PTRACE_SINGLESTEP` tracer (`inst_tracer.c`), and Python calibration driver (`run_calibration.py`).
  - No private paths, hostnames, serials, model weights, or binary blobs are committed.
  - Cross-hardware RTX 2060 comparison ingests exact published 160-step telemetry from `experiments/gpu-ptx-dyadic-training-sm75-20261224` (labeled as ingested receipt, not re-executed on GPU during this CPU-host run).

## 1. Live Host Hardware Probe

- Architecture / CPUs: `x86_64`, `16` logical CPUs
- Detected ISA flags: `sse4_2, avx, avx2, fma, bmi2, avx512f, avx512bw, avx512vl`
- Storage alignment (`statvfs.f_bsize`): `4096` bytes
- Live memory at calibration: `12,873,456` KiB available / `32,089,220` KiB total
- Non-identifying profile hash (`FNV-1a 64`): `16879627660141766373`
- Compiled Rattle DSO SHA-256: `33a8cb2e71603f068e8f57609562cc5d919843a6fc23af8c149bef9069753d71` (`15` FFI boundary checks passed)

## 2. Physical `O_DIRECT` Storage-I/O Calibration (4 MiB packed -> 16 MiB BF16, 8.39M weights)

Fresh-process medians across 3 rotated repeats per arm (`O_DIRECT` + `fsync`, every run verified bit-exact against independent SHA-256):

| Arm | Block bytes | Calls (R/W) | Peak VmHWM (KiB) | Wall (ms) | Read (ms) | Compute (ms) | Write (ms) | Sync (ms) | Rattle Phase |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `full_4mib` | 4,194,304 | 1/1 | 22,144 | 100.46 | 13.38 | 19.32 | 46.16 | 6.18 | `STORAGE_IO_BOUND` |
| `chunk_1mib` | 1,048,576 | 4/4 | 6,784 | 154.34 | 16.32 | 10.81 | 123.41 | 4.71 | `STORAGE_IO_BOUND` |
| `doublebuf_256kib` | 262,144 | 16/16 | 4,096 | 202.76 | 31.29 | 7.47 | 192.33 | 8.57 | `STORAGE_IO_BOUND` |
| `chunk_256kib` | 262,144 | 16/16 | 2,944 | 250.10 | 26.62 | 6.15 | 213.07 | 5.55 | `STORAGE_IO_BOUND` |
| `chunk_64kib` | 65,536 | 64/64 | 2,048 | 351.55 | 69.10 | 5.18 | 271.94 | 5.11 | `STORAGE_IO_BOUND` |

### Hardware-Aware I/O Decisions Executed Through `librattle_hw_selector.so`

| Scenario | Usable RAM (KiB) | Align (B) | Hash Match | Selected Plan | Action Code |
|---|---:|---:|:---:|---|---:|
| `live_host_ample_ram` | 10,776,304 | 4096 | yes | `full_4mib` | `11` |
| `tight_ram_8mib_usable` | 8,192 | 4096 | yes | `chunk_1mib` | `12` |
| `constrained_ram_4_5mib_usable` | 4,608 | 4096 | yes | `doublebuf_256kib` | `13` |
| `severe_ram_2_5mib_usable` | 2,560 | 4096 | yes | `chunk_64kib` | `14` |
| `extreme_ram_1mib_usable_oom_guard` | 1,024 | 4096 | yes | `NONE_FIT` | `15` |
| `hardware_changed_hash_mismatch` | 10,776,304 | 4096 | NO | `RECALIBRATE_REQUIRED` | `0` |
| `storage_alignment_changed_64k` | 10,776,304 | 65536 | yes | `RECALIBRATE_REQUIRED` | `0` |

## 3. Compute-Bound Diagnosis, `PTRACE` Instruction-Class Traces & Regime-Aware Kernel Selection

Same packed-sign4 expansion workload tested in two regimes on the same CPU: (a) **Hot L1/L2 cache** (`4 KiB x 4,000 iters`, compute-bound) and (b) **Full-tensor DRAM streaming** (`4 MiB -> 32 MiB FP32 / 16 MiB BF16`, 8,388,608 weights, 5 iters, 3 rotated repeats), plus exact `PTRACE_SINGLESTEP` + `objdump` dynamic instruction counts inside each kernel symbol (`n = 4096`).

### FP32 (8 bytes out/byte)

| Kernel | Exact | Dyn Insts (n=4096) | ALU | Mem | Branch (%) | SIMD (%) | Hot Cache 4Kx4000 (ms) | DRAM 4MiB / pass (ms) |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|
| `k1_branchy` | `1` | 57,350 | 32,771 | 12,288 | 12,291 (21.43%) | 0.0% | 81.268 | 43.625 |
| `k2_branchless` | `1` | 69,641 | 57,350 | 8,193 | 4,098 (5.88%) | 0.0% | 31.864 | 10.976 |
| `k3_avx2` | `1` | 8,214 | 6,162 | 1,537 | 515 (6.27%) | 81.12% | 6.432 | 5.782 |
| `k4_avx512` | `1` | 3,862 | 2,833 | 770 | 259 (6.71%) | 79.7% | 5.478 | 5.697 |
| `k5_broken` | `0` | 2,584 | 1,044 | 1,024 | 516 (19.97%) | 39.74% | 2.237 | 5.114 |

- Rattle phase on `k1_branchy`: `COMPUTE_BRANCH_BOUND` (`21.43%` branches) -> action `34`
- Rattle phase on `k2_branchless`: `COMPUTE_ALU_SIMD_GPU_BOUND` (`5.88%` branches) -> action `44`
- Rattle hot-cache winner: **`k4_avx512`**; DRAM 4 MiB streaming winner: **`k4_avx512`** (classified `MEMORY_BANDWIDTH_BOUND`)
- Adversarial broken fast kernel (`k5_broken`, `exact=0`, `2.237 ms` hot-cache): **rejected** -> selected `k3_avx2`.

### BF16 (4 bytes out/byte)

| Kernel | Exact | Dyn Insts (n=4096) | ALU | Mem | Branch (%) | SIMD (%) | Hot Cache 4Kx4000 (ms) | DRAM 4MiB / pass (ms) |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|
| `k1_branchy` | `1` | 57,350 | 32,771 | 12,288 | 12,291 (21.43%) | 0.0% | 126.233 | 46.979 |
| `k2_branchless` | `1` | 69,641 | 57,350 | 8,193 | 4,098 (5.88%) | 0.0% | 34.299 | 8.004 |
| `k3_avx2` | `1` | 4,118 | 3,090 | 769 | 259 (6.29%) | 80.99% | 3.973 | 2.527 |
| `k4_avx512` | `1` | 1,941 | 1,423 | 387 | 131 (6.75%) | 79.44% | 3.771 | 2.803 |
| `k5_broken` | `0` | 1,305 | 533 | 512 | 260 (19.92%) | 39.46% | 0.928 | 2.326 |

- Rattle phase on `k1_branchy`: `COMPUTE_BRANCH_BOUND` (`21.43%` branches) -> action `34`
- Rattle phase on `k2_branchless`: `COMPUTE_ALU_SIMD_GPU_BOUND` (`5.88%` branches) -> action `44`
- Rattle hot-cache winner: **`k4_avx512`**; DRAM 4 MiB streaming winner: **`k3_avx2`** (classified `MEMORY_BANDWIDTH_BOUND`)
- Adversarial broken fast kernel (`k5_broken`, `exact=0`, `0.928 ms` hot-cache): **rejected** -> selected `k3_avx2`.

## 4. Cross-Hardware Profile Check (Ingested Published RTX 2060 160-Step Telemetry)

Using exact published timings from `experiments/gpu-ptx-dyadic-training-sm75-20261224` (`rattle/experiments/gpu-ptx-backend/integration/fulltrain/receipts/matched_results.json`; CPU `12.060 s`, Hybrid `13.527 s` with `588.2 MB` PCIe traffic, GPU-only `0.827 s` with `1.41 MB` PCIe traffic):
- RTX 2060 hardware profile -> `librattle_hw_selector.so` selects **`gpu_only_rattle_ptx`**.
- Reusing RTX 2060 calibration on CPU-only host -> **`RECALIBRATE_REQUIRED`**.
- After recalibrating on CPU-only host -> **`cpu_only`**.

## Reproduce

```bash
export RATTLE=/path/to/rattle/compiler
export LOGIC_ROOT=/path/to/rattle/fork
export CORE_RTI=/path/to/core.rti
export CORE_CONTRACTS=/path/to/core.contracts
export CHECKED_LOGIC=/path/to/checked
export LOGIC_HASHES=/path/to/logic.hashes
export CALL_TABLE=/path/to/table/src
export RATTLE_CODEGEN_CORE=/path/to/codegen-core

bash prove.sh
bash build.sh
python3 run_calibration.py
```
