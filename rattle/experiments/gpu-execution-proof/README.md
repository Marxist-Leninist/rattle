# Formal PTX/SIMT GPU Execution Semantics & Refinement Proofs in Rattle + AnTT

`rattle/experiments/gpu-execution-proof/` closes the proof gap left open by `experiments/gpu-barrier-model`: instead of checking one handwritten PTX file with an unverified Python symbolic tracer, this crate defines a **formal small-step operational semantics of a PTX/SIMT GPU CTA directly in AnTT** (`specs/Lib.antt`), proves **end-to-end kernel execution refinement, barrier convergence, warp-schedule invariance, race freedom, warp-shuffle reduction, and grid bijection inside Rattle's own dependent type checker** (`proofs/GpuRefinement.antt` + `src/lib.rt`, zero `sorry`, zero axioms), rejects three deliberate semantic mutants, and cross-checks the 1-to-1 emitted PTX kernels live on **Windows NVIDIA RTX 2060** (compatible with Linux `libcuda.so.1`).

## Machine-checked theorems (`rattle theorem` + `rattle typing`, zero axioms)

All proofs live in `specs/Lib.antt`, `proofs/GpuRefinement.antt`, `proofs/Lib.antt`, and `src/lib.rt` (`#![dialect(Rattle)]`, `#[total]`):

1. **Warp-schedule invariance (`shared_write_commutes_cell`, `shared_write_commutes_race_free`)**: Disjoint `.shared` stores commute for any shared-memory state (`o1 ≠ o2`), proving arbitrary hardware warp-interleaving order before `bar.sync` produces the exact same post-barrier memory state.
2. **Data-race detection (`same_slot_write_causes_race`)**: Two stores to the same `.shared` offset in the same barrier epoch unconditionally set `race_free ≡ false`.
3. **Barrier epoch visibility (`read_before_barrier_returns_none`, `read_after_barrier_returns_value`)**: Reading a `.shared` cell written in the current epoch (before `bar.sync`) always returns `None` (fault), and succeeds with `Some val` only after `release_barrier` increments the epoch.
4. **Universal 128-thread barrier convergence (`sum4_all_128_converge`)**: For all `tid < 128` and all symbolic inputs `a, b, c, d : ℕ`, executing the 23-instruction `sum4_barrier_prog` PTX AST from `pc = 0` brings every thread to the identical convergent barrier `AtBarrier 0 11`.
5. **End-to-end 128-thread PTX refinement (`sum4_barrier_race_free`, `sum4_thread0_computes_exact_sum`, `sum4_all_other_127_threads_done_and_quiet`)**: For all `a, b, c, d : ℕ`, Phase 1 → `release_barrier` → Phase 2 maintains `race_free ≡ true`, terminates all 128 threads in `Done`, makes thread `0` emit global write `[(out_addr, (a + b) + (c + d))]`, and makes all 127 threads `1..127` emit `[]`.
6. **Formal necessity of `bar.sync` (`sum4_missing_barrier_faults`)**: Running Phase 2 without `release_barrier` puts thread `0` into `Status.Fault` for all `a, b, c, d : ℕ`.
7. **Universal 32-lane warp shuffle soundness (`warp_shfl_down_32_exact`)**: For every lane function `v : ℕ → ℕ`, the 5-stage PTX `shfl.sync.down.b32` reduction (`delta = 16, 8, 4, 2, 1`, `clamp = 31`) leaves lane `0` holding exact `sum_lanes 32 v`.
8. **Global write-write race freedom & coverage (`grid_index_injective`, `grid_index_covering`)**: For all `ntid ≥ 1`, `ctaid * ntid + tid` is injective and bijectively covers every `i < n` via `(i / ntid, i % ntid)`.
9. **Executable Rattle contracts (`src/lib.rt`)**: Six `#[total]` `#![dialect(Rattle)]` functions (`producer_shared_offset`, `sum4_verified_reference`, `warp_shfl_down_combine`, `grid_encode`, `grid_decode_ctaid`, `grid_decode_tid`) proved against `specs.*`.

## Negative-control semantic mutants (all 3 rejected by `rattle theorem`)

| Mutant | Mutation | Prover verdict |
|---|---|---|
| Missing `bar.sync` release | `epoch = sm.epoch + 1` → `epoch = sm.epoch` | **REJECTED (`rc=1`)** — `grind` fails epoch visibility |
| Shared write-write race | `MulImm 4 3 4` → `MulImm 4 3 0` (all 4 warps write slot 0) | **REJECTED (`rc=1`)** — `race_free` evaluates to `false`, expected `true` |
| Dropped `shfl.sync` stage | Drop `shfl_down_step 4` | **REJECTED (`rc=1`)** — `omega` synthesizes minimal counterexample `v 4 = 1`, all other lanes `0` |

## Cross-check on physical NVIDIA GPU (Windows RTX 2060 + Linux compatible)

`build.sh` compiles `src/emit_main.rt` natively with Rattle (`--unproved --baseline`) to emit `proved_kernels_sm75.ptx` (exact 1-to-1 PTX realization of the three proved kernels). `run_proved_cuda.py` loads the emitted PTX via Windows `nvcuda.dll` or Linux `libcuda.so.1` (no `nvcc` required).

Measured on Windows (`os=nt`), **NVIDIA GeForce RTX 2060 (`sm_75`, CUDA Driver 13.030)**:
- `sum4_barrier_proved`: **256/256 exact** (including `0` and `4 * u32::MAX`)
- `warp32_shfl_sum_proved`: **256/256 exact** (including all 32 single-lane basis vectors `e_0..e_31`)
- `grid_bijection_probe_proved`: **6/6 grid/block shapes up to `n=10003` exact bijection**

## Honest trust boundary

- **Proved in AnTT + Rattle**: Execution of the modeled PTX instruction ASTs under our formal SIMT/CTA operational semantics (`specs/Lib.antt`) and the six `#![dialect(Rattle)]` functions in `src/lib.rt`, given pinned core contracts.
- **Outside the AnTT theorem (trusted / empirically tested)**: Correspondence between the PTX AST and printed PTX ASCII text, NVIDIA's closed `ptxas`/driver JIT compiler, CUDA driver runtime, physical GPU microarchitecture, and unproved baseline compilation of `emit_main.rt`.

## Verified digests (2026-12-23)

| Artifact | SHA-256 |
|---|---|
| `specs/Lib.antt` | `01a7dc9ffb4297e2ceb30469e564f305e6cf3442dcd1c749be90687876353550` |
| `proofs/Lib.antt` | `7513b83d24ae1e12cdf5c22ef98fb82296073afb28c026273e2890c7710798ab` |
| `proofs/GpuRefinement.antt` | `bee24634758453dc1589a3f6d88953e3ab4ae5ead9536b75d65639dba4a72cfd` |
| `src/lib.rt` | `cd5d6cb28073bc50dfef2ec40c200d74e5d6827b1751d0d28973d2b392cb1a8f` |
| `gpu_exec_proof.theorem` | `b1c7cd0deb4145d6d2a09d4df94fedb87973cb1df8f6649bf9e82ee8b8626c50` |
| `gpu_exec_proof.typing` | `a27189507a121ac24413d9820f27c9f21d7d14f863081db855c3f2b9efd37f3f` |
| `out/emit-proved-ptx` | `ae622f871cfac6dbe3ffd19b80c72392d13e9e963fe1afdb0e190d468cf2f56c` |
| `out/proved_kernels_sm75.ptx` | `755484c13ac4bed41c0f05e80c121f4f627bdafe31d61cfd55e7d95068882438` |

## Reproducing

```sh
# 1. Machine-check all AnTT proofs + Rattle contracts + 3 mutant rejections
python3 prove.py

# 2. Build native Rattle emitter and generate PTX
bash build.sh out/emit-proved-ptx
./out/emit-proved-ptx > out/proved_kernels_sm75.ptx

# 3. Execute on Windows (nvcuda.dll) or Linux (libcuda.so.1) NVIDIA GPU
python3 run_proved_cuda.py out/proved_kernels_sm75.ptx
```
