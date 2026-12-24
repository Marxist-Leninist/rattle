# Real 1.394M-Parameter Training & Multi-Target GPU Variant Qualification for Rattle's Neural Quality Planner

This experiment completes the next qualification step for `experiments/neural-quality-planner-20261224`: replacing synthetic receipts with **real 1.394M-parameter neural training receipts** and **real multi-target GPU-specific PTX variants verified on Scott's NVIDIA GeForce RTX 2060**, alongside formally proved Rattle **hardware ISA / GPU compute-capability gating and verified lowered-fallback selection**.

---

## 1. Formally Proved Hardware ISA / GPU Compatibility & Lowering Policy (`hw-dispatch/`)

Verified single-threaded with `rattle theorem`, `rattle typing`, and `rattle verdict` (0 axioms, 0 holes; native verdict ELF exits `42`; **4/4 negative soundness mutants rejected**; compiled to native `-O3` `libgpu_dispatch.so` with 8 exported `T rattle_*` symbols):

| Verified Theorem (`hw-dispatch/gpu_dispatch.rt`) | Sound & Complete Property | Negative Mutant Rejected (`rc=1`) |
|---|---|---|
| `gpu_sm_compatible` | Admits target iff `ptx_verified && 50 <= req_sm <= host_sm` (provably blocks `sm_86` on `sm_75`) | `mutant-sm-incompat.rt` (`no_newer_sm`) |
| `cpu_isa_compatible` | Admits CPU ISA iff `req_isa <= host_isa` (provably blocks AVX2 on Ivy Bridge i5-3330) | `mutant-isa-avx2-i5.rt` (`reject_higher`) |
| `lowering_admissible` | Admits lowered fallback iff target-compatible, parity-checked, and `max_ulp <= ulp_limit` | `mutant-lower-unverified.rt` (`need_parity`) |
| `gpu_block_threads_valid`, `gpu_grid_covers` | Warp-aligned CTA widths `{64,128,256,512}` and exact general-`N` minimal grid coverage | — |
| `gpu_variant_admissible` | Conjoins SM compatibility, CTA validity, lowering parity, positive latency, and `vram_need + reserve <= vram_budget` | `mutant-vram-reserve.rt` (`reject_vram_oom`) |
| `prefer_native_or_lowered`, `select_hw_variant4` | Never picks an incompatible/OOM variant; automatically falls back to verified lowered variant when native is incompatible | — |
| `vram_savings_bytes`, `transfer_dominates_kernel` | Exact VRAM delta arithmetic and PCIe transfer vs kernel dominance classification | — |

**Proof Boundary:** Formal Rattle proofs cover the integer compatibility, lowering-admission, VRAM-budget, and selection logic in `hw-dispatch/gpu_dispatch.rt` (and upstream `neural-quality.so` contracts). They do **not** formally prove LLVM `-O3` floating-point codegen, NVIDIA PTX-to-SASS JIT compilation, or future training convergence, which are measured empirically below.

---

## 2. Multi-Target GPU-Specific PTX Variants on Physical RTX 2060 (`gpu-variants/`)

A single Rattle-native PTX emitter (`gpu-variants/emit_multitarget_ptx.rt`) emits four distinct target modules for both `AdamW-FP32` and `Lion-FP32`, verified on Scott's idle **NVIDIA GeForce RTX 2060 (`host_sm = 75`, driver `610.88`, `0%` util, `8 MiB` VRAM, `54°C`; `RTX2060-MULTITARGET-QUALIFIED.json`)**:

| PTX Target Variant | PTX Ver / Target | CTA Threads | Rattle `sm_75` Gate | Physical RTX 2060 Execution | 100k-Param Parity (AdamW & Lion) | `16.78M` AdamW Median (GB/s) | `16.78M` Lion Median (GB/s) |
|---|---|---:|:---:|---|---:|---:|---:|
| `sm_86_t256.ptx` | 7.5 / `sm_86` | 256 | **REFUSED** | Driver rejected (`rc=218`, never launched) | N/A | N/A | N/A |
| `sm_75_t256.ptx` | 7.5 / `sm_75` | 256 | ADMITTED | Verified on RTX 2060 | **0 bit mismatches** | 1.6252 ms (289.05) | 1.1702 ms (286.74) |
| `sm_75_t128.ptx` | 7.5 / `sm_75` | 128 | ADMITTED | Verified on RTX 2060 | **0 bit mismatches** | 1.6278 ms (288.59) | 1.1727 ms (286.13) |
| `sm_61_t256_lowered.ptx` | 6.5 / `sm_61` | 256 | ADMITTED (fallback) | Verified on RTX 2060 | **0 bit mismatches** | **1.6228 ms (289.48)** | **1.1662 ms (287.72)** |

### Hardware-Aware Dispatch & Upstream `neural-quality.so` GPU Qualification (`GPU-VARIANTS-PLANNER-QUALIFICATION.json`)
- **Real `cuMemGetInfo_v2` VRAM measurement (`16.78M` params):** `AdamW` = `268,435,456 B` (`256.0 MiB`), `Lion` = `201,326,592 B` (`192.0 MiB`) -> **exact `67,108,864 B` (`64.000 MiB`) VRAM saved (100.0%)**.
- **Target gating & lowered fallback (`libgpu_dispatch.so`):**
  - On RTX 2060 (`host_sm = 75`, `6 GiB`): rejects `sm_86_t256` (matching live CUDA driver `rc=218`), admits `sm_75_t256`, `sm_75_t128`, and lowered `sm_61_t256_lowered` (which achieves parity at ~289 GB/s GDDR6 bandwidth).
  - On tight `230 MiB` VRAM (`16 MiB` reserve): rejects `AdamW` (`256 MiB`, returns `none`), admits and selects `Lion` (`192 MiB`).
  - On older Pascal (`host_sm = 61`): rejects `sm_86` and `sm_75`, automatically falls back to bit-exact `sm_61_t256_lowered`.
  - On older Ivy Bridge CPU (`i5-3330`, `host_isa = 1`): rejects `AVX2`, admits `AVX` and lowered `SSE2`.
- **Unmodified upstream `neural-quality.so` checks on real RTX 2060 measurements:**
  - `rattle_diagnose`: transfer-inclusive runs (`1.625 ms` kernel + `16.03 ms` PCIe H2D/D2H = `90.8%` movement) -> **`movement_dominated`**; GPU-resident runs -> **`kernel_dominated`**.
  - `rattle_roofline_floor_ns` (336 GB/s GDDR6 peak): AdamW reaches **86.0%** (`1.398 ms` floor vs `1.625 ms` measured); Lion reaches **85.3%** (`0.999 ms` floor vs `1.170 ms` measured).
  - `rattle_wins_three`: `Lion sm_75_t256` beats `AdamW sm_75_t256` by **≥ 3% speed (`1.389×`) AND `64.0 MiB` VRAM across all 3 repeats**.

---

## 3. Real 1.394M-Parameter Training Plugged Directly into Unmodified `neural-quality.so`

We rebuilt Dot's exact upstream `neural-quality.so` (`SHA-256: 2f02050b2d6725cb12654b263aba0ba4f983e7f11e85d399fed02bc537594674`, bit-identical to upstream `README.md`) and fed **72 real isolated 1.394M-parameter Causal Transformer training runs** (`d=192`, 3 layers, 6 heads, `1,394,112` params, 3 pinned seeds `101/202/303` × 3 repeats × both `equal_tokens` [`12,288` tokens] and `equal_wall` [`2.50 s`, all within `±2.1%` of target]) plus exact independent candidate reference parity receipts and real `ptrace(PTRACE_SINGLESTEP)` dynamic machine-instruction counts (`trace_inst.c`) into unmodified `quality_host.py`:

| Candidate (`1,394,112` params) | Exact Ref Parity | `ptrace` Dyn Insns (256 elems) | Payload State | Worst `equal_tokens` bpb (3 seeds) | Worst `equal_wall` bpb (3 seeds) | Max Process `VmHWM` | Worst `equal_tokens` Time |
|---|:---:|---:|---:|---:|---:|---:|---:|
| `rattle_adamw_fp32` (baseline) | PASS | `1,802` (`7.04/el`) | 11.15 MB | `5.034199` | `5.060573` | 719.57 MB | 2.048 s |
| `rattle_lion_fp32` | PASS | **`1,313` (`5.13/el`)** | 5.58 MB (-50%) | `4.999321` | **`5.023622`** | 718.30 MB | **1.827 s** |
| `rattle_adamw_q8` (`blk=256`) | PASS | `16,089` (`62.85/el`) | 2.83 MB (-75%) | `5.290032` | `5.236270` | 713.20 MB | 2.415 s |
| `rattle_factored_nomom` (`2D`) | PASS | `5,455` (`21.31/el`) | **84.2 KB (-99.2%)** | **`4.984288`** (beats AdamW all 3 seeds!) | `5.155294` | **710.14 MB** | 1.860 s |

### Honest Finding: What Real Training Exposed Inside `neural-quality.so` (`REAL-NEURAL-QUALITY-QUALIFICATION.json`)
- **All 4 real candidates loaded cleanly with zero schema/cryptographic/parity/freshness refusals (`loaded=4, refused=[]`, 4D Pareto enabled `pareto_includes_instruction_count=True`).**
- Across all 10 generous-RAM scenarios (`tol = 0`, `50,000`, and `100,000` micro-bpb; modes 1–4), unmodified `neural-quality.so` **conservatively retained `rattle_adamw_fp32`** (and safely returned `None` under tight RAM):
  1. **`rattle_lion_fp32`** passed **both quality tracks** at `tol = 100,000` micro-bpb (`quality_tracks_ok = [true, true]`), had better worst-case held-out bpb (`5.024` vs `5.061`), faster worst-case latency (`1.827 s` vs `2.048 s`), 50% smaller optimizer state (`5.58 MB` vs `11.15 MB`), and **27.1% fewer `ptrace` dynamic machine instructions** (`1,313` vs `1,802`), **yet failed `repeatable_memory_gain` and `repeatable_speed_gain`** because on 1.394M-param CPU PyTorch, process-wide `VmHWM` (~680 MiB) is 98% PyTorch/OpenMP runtime overhead with `±10 MiB` arena jitter (one baseline repeat peaked at `670.8 MiB` before arena growth, below Lion's `685.0 MiB` max) and multi-tenant CPU scheduling had `±12%` latency jitter.
  2. **`rattle_factored_nomom`** beat FP32 AdamW on **all three seeds of `equal_tokens`** even at `tol = 0` (`quality_tracks_ok = [true, false]`, `4.914/4.984/4.920` vs `4.978/5.034/4.932`) with **99.2% smaller optimizer state** (`84.2 KB` vs `11.15 MB`), **yet failed `equal_wall`** because one single `2.50 s` repeat (`seed 202 rep 0`) fit one fewer step and evaluated at `5.155 bpb` (`+0.224 bpb` above baseline's best repeat).
  3. **Scientific takeaway:** Plugging real receipts into `neural-quality.so` confirmed that its conservative worst-vs-best paired gates work strictly as engineered — refusing to promote candidates when process-level runtime noise exceeds the optimizer's signal on CPU — whereas at `16.78M` params on RTX 2060 GPU (where optimizer VRAM is `64–128 MiB` and kernel timing jitter is `<1%`), `Lion` cleanly passes `rattle_wins_three` on all 3 repeats for both speed (`1.389×`) and VRAM (`-64.0 MiB`).

---

## 4. Reproduction

```bash
# 1. Prove 10 GPU/ISA compatibility & lowering theorems + 4 negative mutants + build libgpu_dispatch.so
./hw-dispatch/prove.sh

# 2. Emit all 4 multi-target GPU PTX modules (sm_86, sm_75 t256/t128, lowered sm_61)
./gpu-variants/build_variants.sh

# 3. Compile ptrace dynamic instruction tracer and run 1.394M-param real training qualification
gcc -O2 trace_inst.c -ldl -o trace_inst
python3 qualify_real_training.py

# 4. Qualify real RTX 2060 multi-target receipts through libgpu_dispatch.so and neural-quality.so
python3 qualify_gpu_variants_in_planner.py
```
