# Formally Proved Floating-Point GPU Computation Graph, 12-Kernel `sm_75` Direct-SASS Emitter & Training-Stability Layer

This branch extends `experiments/rattle-gpu-cpu-dblock-nll-solver-20261225` with:
1. **Formal Floating-Point GPU Computation Graph Proof Obligations (`proofs/GpuFpGraphTheory.antt`)** — 15 unbounded AnTT theorems proving DAG topological acyclicity & RAW-hazard freedom, detached 2-pass `StopGrad` isolation & strict attached-vs-detached gradient gap, EDM denoising schedule positivity, IEEE-754 `Binary32` `IsFinite`/`NotNan` preservation across individual ops and by **structural induction over arbitrary-length FP GPU graphs (`fp-gpu-graph-chain-finite`)**, and monotonic validation stop/rollback rescue.
2. **Unified Zero-`--unproved`, Zero-`ptxas`, Zero-`libm` Shared Library (`rattle_gpu_fp_graph_proved.so`)** — `154,000 bytes`, SHA-256 `e8d0fab61ae7ee7130db5cf833bda756b5405f768f87669d4661637060ced447`, trust boundary in `rattle_gpu_fp_graph_proved.so.axioms` (`12,874 bytes`), exporting:
   - **`rattle_emit_sm75_cubin_v2`**: extended from 8 to **12** exact 2,984-byte direct-SASS Turing `sm_75` `.cubin` hardware kernels (adding `mode 8 = rgpu_add_clamp_f32 [FMNMX]`, `mode 9 = rgpu_rsqrt_norm_f32 [MUFU.RSQ]`, `mode 10 = rgpu_grad_clip_f32 [MUFU.RSQ + FMNMX]`, `mode 11 = rgpu_adamw_m2_f32`).
   - **`rattle_verify_gpu_fp_graph`**: static + runtime verifier checking every node of an arbitrary FP GPU computation graph (valid opcode `0..11`, strict topological order `src0 < dst` & `src1 < dst`, detached 2-pass `StopGrad` enforcement, finite `(a, b)`, `b > 0` for SFU `LG2`/`RCP`/`RSQ`/`grad_clip`, `a <= b` for `FMNMX` clamp, `0 <= a <= 1, b >= 0` for `adamw_m2`).
   - **`rattle_validate_edm_schedule`**: strictly decreasing positive sigma validator + IEEE-754 finite `[c_in, c_skip, c_out, w_snr]` preconditioning solver.
   - **`rattle_val_rollback_step`**: monotonic validation stop / best-checkpoint rollback state machine.
   - Plus `rattle_gpu_launch_allowed`, `rattle_cpu_mc_mixture_nll_f32`, and `rattle_cpu_check_2t_mask`.

## 1. Live Physical GTX 1660 SUPER (`sm_75`) 12-Cubin & 12-Node FP Graph Verification (`results/gpu_12cubins_fp_graph_verify.json`)

- **All 12 `.cubin`s** (`2,984 B` each, emitted in memory directly by `rattle_gpu_fp_graph_proved.so`) passed live execution across sizes `[1, 31, 33, 255, 257, 4097, 1048576]` with OOB canaries intact at **`286.0–288.7 GB/s`** sustained bandwidth; modes `4` (`MUFU.EX2`), `8` (`FMNMX` add-clamp), `9` (`MUFU.RSQ`), and `10` (fused `MUFU.RSQ+FMNMX` L2 grad-clip) were **`0.00e+00` bit-exact** vs PyTorch FP32.
- **12-node detached 2-pass + stability + AdamW FP GPU computation graph** passed `rattle_verify_gpu_fp_graph` (`rc=0`) and executed node-by-node live on GTX 1660 SUPER (`65,536` elements/node) at **`4.77e-07` max relative error** (`all_finite=True`).
- **9/9 malformed FP GPU graphs** (bad opcode `12`, self-loop cycle, backward RAW edge, NaN scalar, `MUFU.RSQ` `b=0`, negative grad-clip radius, inverted `FMNMX` clamp bounds, `beta2 > 1`, un-detached Pass-2->Pass-1 backprop leak) were rejected fail-closed with exact error codes `-2..-8`.
- **EDM schedule validator** (`max_err = 1.02e-07`, rejects non-monotonic / zero sigma) and **5/5 validation rollback transitions** passed.

## 2. 45-Second Long-Horizon Stability & 2nd-Improvement-Pass GPU Study (`results/stability_45s_gpu_graph_results.json`)

Executed live on GTX 1660 SUPER (`1,822,905` proved direct-SASS kernel launches processing `42.38B` FP32 elements) on frozen WikiText-2 byte splits (`D=128, H=4, FF=256, B=16, T=64`; independent dev validation every `5 s`, fixed `16,384`-byte test evaluation at `10 s`, `20 s`, `30 s`, `45 s`):

| Arm | Proved GPU Stability | Steps | ms/st | Peak VRAM | Test @10s | Test @30s | Final Test bpb | Late Drift | Head `\|W\|` | Eff. Index |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`loop_bptt_k16`** | No | 1,464 | 30.88 | 177.9 MiB | 3.1612 | 2.8417 | **2.7731** | +0.0000 | 26.5 | **100.0** |
| **`loop_bptt_k32`** | No | 863 | 52.62 | 311.8 MiB | 3.3138 | 2.9909 | **2.8474** | +0.0000 | 21.8 | 97.6 |
| **`huginn_k32_trunc4_stable`** | **Yes** | 1,634 | 27.78 | **85.1 MiB** | **3.1944** | **2.9272** | **2.8543** | +0.0105 (rescued) | 14.3 | 98.1 |
| **`dblock_2pass_deep2_stable`** | **Yes** | 2,451 | 18.40 | 99.3 MiB | 3.9634 | 3.7312 | **3.6446** | +0.0000 | 16.3 | 83.2 |
| **`dblock_2pass_proved_stable`** | **Yes** | 2,933 | 15.37 | 86.7 MiB | 4.0387 | 3.8085 | **3.7360** | +0.0000 | 17.1 | 81.5 |
| **`dblock_1pass_proved_stable`** | **Yes** | 4,030 | 11.18 | **60.6 MiB** | 4.1532 | 3.8718 | **3.7746** | +0.0000 | 18.8 | 80.7 |
| `dblock_1pass_raw_unbounded` | No | 5,203 | 8.66 | 55.6 MiB | 6.9895 | 5.3677 | 4.7214 | +0.0000 | **67.7** | 62.8 |

### Key Takeaways
1. **Proved GPU FP Stability Layer Eliminates Weight-Norm Runaway & Cuts NLL by `-0.9468 bpb`**: `dblock_1pass_proved_stable` (using live proved `MUFU.RSQ` cosine head + fused `grad_clip` + `adamw_m2` + `FMNMX` param clamp + proved EDM schedule) cut `||W||` by `3.6×` (`67.7 -> 18.8`) and improved 45 s test loss from `4.7214 -> 3.7746 bpb` (and `-2.84 bpb` faster at `10 s`).
2. **2nd Improvement Pass (`dblock_2pass_proved_stable` & `dblock_2pass_deep2_stable`)**: Strictly detached 2-pass refinement improved pure 0-BPTT NLL to `3.7360 bpb` (`1` prelude) and `3.6446 bpb` (`2` preludes) with zero late drift (`+0.0000`).
3. **Deep `K=32` Winner with Proved GPU Stability**: `huginn_k32_trunc4_stable` beat full `K=32` BPTT at both `10 s` and `30 s`, finished within `0.0069 bpb` at `45 s` (`2.8543` vs `2.8474 bpb`) with **`3.66×` less VRAM (`85.1` vs `311.8 MiB`)**, and our proved `rattle_val_rollback_step` cleanly rescued its `+0.0105 bpb` late drift (`2.8648 -> 2.8543 bpb`).

## 3. Fail-Closed Proof & Compiler Mutants (`results/mutant_results.json`)

8/8 negative mutants (`m_theory_bad_dag_cycle`, `m_theory_bad_fp_div_zero`, `m_theory_bad_detached_gap`, `m_theory_bad_rollback`, `m_gpu_bad_mode10_slot`, `m_graph_oob_bufs`, `m_sched_nan_unguarded`, `m_compiler_missing_nodelete`) were rejected fail-closed (`rc=1`, zero artifacts emitted).
