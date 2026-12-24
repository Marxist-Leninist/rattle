# Rattle Packed-Sign4: CPU vs GPU vs Hybrid Qualification (`sm_75`)

## Executive Answer — Which Is Best?

Measured end-to-end on real Linux x86_64 + Turing `sm_75` hardware (**AMD Ryzen 5 5600 6C/12T, 32 MiB L3 + NVIDIA GeForce GTX 1660 SUPER, PCIe 3.0 x16 at 13.0 GB/s H2D / 13.1 GB/s D2H**) using **actual compiled Rattle code on both sides** (`librattle_sign4_hybrid.so` on CPU + `sign4_sm75.cubin` on GPU), the winner depends strictly on **where inputs start and where outputs are consumed**:

| Residency Regime | Winner | 8.39M weights (`n = 4,194,304` B) Measured Median | Why |
|---|---|---|---|
| **GPU → GPU** (live GPU trainer recomputation) | **Rattle GPU-only** | BF16/FP16: **0.102 ms** vs Hybrid 25% `0.700 ms` (**6.8× faster**) · FP32: **0.169 ms** vs Hybrid 25% `1.098 ms` (**6.5× faster**) | Packed bytes stay in VRAM at ~270 GB/s GDDR6; any PCIe detour costs >6×. |
| **Host → GPU** (offloaded weights streamed to GPU, `n ≥ 262 KiB`) | **Rattle GPU-only** *(CPU-only only at tiny `4 KiB`)* | BF16 warm: **0.420 ms** vs Hybrid 10% `0.455 ms` vs CPU 6T `1.855 ms` (**4.4× faster**) · FP32 warm: **0.483 ms** vs Hybrid 10% `0.726 ms` vs CPU 6T `4.173 ms` (**8.6× faster**) | **Proved in Rattle (`hybrid_h2d_total_bytes`):** CPU expansion inflates PCIe H2D traffic from `n` to `n + k·(stride − 1)` (4× for BF16/FP16, 8× for FP32) over the shared H2D DMA queue. Only at tiny `n = 4 KiB` does CPU-only win (`0.023–0.025 ms` vs `0.033 ms`) by skipping kernel launch. |
| **Host → Host** (L3-resident `≤ 1 MiB`) | **Rattle CPU-only** *(or Hybrid 1T on 1M BF16/FP16)* | 256 KiB BF16: **CPU `0.067 ms`** vs Hybrid `0.098 ms` vs GPU RT `0.133 ms` · 1 MiB BF16: **CPU 6T `0.186 ms`**, **Hybrid 1T `0.235 ms`** (beats 1T CPU `0.274 ms` by **1.17×**!) | Inside Ryzen's 32 MiB L3 cache, CPU writes exceed PCIe 3.0 x16 without sync latency; under a 1-thread CPU budget at 1 MiB BF16/FP16, page-aligned Hybrid edges out 1T CPU. |
| **Host → Host** (Cold DRAM streaming, `n = 4 MiB`, isolated buffers) | **Rattle GPU round-trip** *(Hybrid close 2nd on BF16/FP16)* | FP32 (32 MiB out): **GPU RT `3.057 ms`** vs Hybrid 1T `3.470 ms` vs CPU 6T `4.689 ms` (**1.53× faster** than CPU!) · BF16 (16 MiB out): **GPU RT `1.715 ms`**, Hybrid 1T `1.750 ms`, CPU 1T `1.907 ms` | On cold DRAM, PCIe D2H DMA bypasses CPU RFO write-allocate traffic (beating CPU-only on FP32 by 1.53×). Simultaneous CPU + PCIe D2H writes contend on the shared host DDR4 memory controller (`147%–156%` contention, `88%–100%` DRAM-shared factor), preventing ideal 2× hybrid speedup. |

### Key Systems Findings
1. **PCIe Transfer Amplification (Host → GPU, formally proved):** Moving packed 4-bit bytes over PCIe and unpacking on GPU transfers **4× less data** (BF16/FP16) or **8× less data** (FP32) than expanding on CPU. Hybrid splits send `n + k·(stride − 1)` H2D bytes across the same PCIe DMA engine, so Hybrid never beats GPU-only on Host→GPU for real layer sizes (`n ≥ 262 KiB`), in either cold (alloc+pin+H2D+compute+sync) or warm (reusable pinned buffers) runs.
2. **4 KiB Page Alignment & Cross-Arm L3 Cache Contamination Catch (Host → Host):**
   - Snapping the hybrid split `k` to a **4 KiB page boundary** (`hybrid_snap_split(n, k, 4096)`) avoids CPU/GPU shared-page DMA contention.
   - Sharing a single pinned output buffer across interleaved benchmark arms caused `rattle_gpu_roundtrip`'s PCIe DMA writes to invalidate CPU L3 cache right before `rattle_hybrid_opt_1t` while `rattle_cpu_1t` pre-warmed L3 cache for `rattle_cpu_6t`. Giving every Host→Host arm its own isolated pinned buffer eliminated that artifact and revealed true cold-DRAM DDR4 memory-controller saturation (`147%–156%` contention).

## Formal Proofs & Compiled Rattle Selector (`src/sign4_hybrid_verify.rt`, `src/sign4_hybrid_export.rt`)

- **12 `#[total]` contracts proved** by `rattle theorem` (`6.56 s`) and `rattle typing` (`2.18 s`):
  - `hybrid_snap_split` (`align ≤ 4096`), `hybrid_prefix_out_bytes`, `hybrid_suffix_out_bytes`, `hybrid_h2d_total_bytes` (proves `0 < k → n < result`), `max_u64`, `scale_pct`, `cost_gpu_only`, `cost_cpu_only`, `cost_hybrid_host_to_gpu` (with shared-PCIe lower bound), `cost_hybrid_host_to_host` (with shared-DRAM lower bound), `select_best_mode` (6-clause optimality proof), and `optimal_h2h_split_aligned`.
- **3 deliberately broken negative mutants rejected** (`RC=1`, empty `.theorem`): broken `select_best_mode`, broken `hybrid_snap_split` alignment, and overlapping `hybrid_suffix_out_bytes` boundary.
- **Native compiled C-ABI DSO** (`librattle_sign4_hybrid.so`, built by `build_hybrid_dso.sh`) exports both `rattle_bink_sign4` (CPU kernel) and all 7 `rattle_hybrid_*` runtime selector functions.
- **Empirical Policy Validation (`42/48 = 87.5%`)**:
  - Host → GPU (warm): **12/12 (100%)**
  - GPU → GPU (warm): **12/12 (100%)**
  - Host → Host (1T & 6T, isolated buffers): **18/24 (75%)** — all 6 remaining differences are within 1.4%–13% on Host→Host BF16/FP16 crossover points (`n=1M` and `n=4M`).

### Scope Limits
- Formal proofs establish integer arithmetic, partition disjointness, alignment, bus-amplification bounds, and selector optimality given calibrated rates — they do **not** prove PCIe hardware behavior, OS memory pinning, or CUDA driver scheduling.
- Standalone kernel + transfer qualification on `Ryzen 5 5600 + GTX 1660 SUPER` (`sm_75`), not full-trainer step throughput.
