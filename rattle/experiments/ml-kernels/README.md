# Verified ML Kernel Contracts (`rattle/experiments/ml-kernels`)

Six standalone Rattle contract suites (`43 #[total]` functions checked by `compiler theorem` + `compiler typing`, with `18/18` negative-control mutants rejected) paired with native CUDA/C++ kernels linked directly against the Rattle-exported shared libraries (`DT_NEEDED` + `$ORIGIN` RPATH).

## Suites

| Suite | Theorems (`#[total]`) | Negative Mutants Rejected | What the Rattle contracts establish | Native CUDA/C++ companion |
| --- | --- | --- | --- | --- |
| `movecap/` | 9 | 3/3 (`cap_zero`, `tie_offbyone`, `csr_overflow`) | Cap limit bounds (`>= 1` when `dim > 0`), CSR scatter bounds, tie-breaking admission | `movecap_rattle_v1.cu` (fused 3-pass row/col move-cap) |
| `packed/` | 7 | 3/3 (`rank_overflow`, `sign_offbyone`, `pack_shift`) | 4-bit SYMLOG4 nibble packing/unpacking bijection, rank bounds `[0, 15]`, sign bit (`q >= 8`), clamped 1-level update | `packed_rattle_v1.cu` (fused 4-bit `expand` + `threshold`) |
| `adafactor/` | 6 | 3/3 (`col_undercover`, `floor_drop`, `finite_or`) | Tiled grid coverage, finite-reduction AND-combine gate (fail-closed on NaN/Inf), floor/RMS guards | `adafactor_rattle_v1.cu` (single-pass finite+R/C EMA + in-place `u` rescale + `scale_gradient`) |
| `movecap_v2/` | 9 | 3/3 (`lut_underalloc`, `cap_zero`, `mode_invert`) | Column-LUT admission, cap bounds, and Pass-3 dispatch mode selection | `movecap_rattle_v2.cu` (column-LUT exploration) |
| `decode/` | 6 | 3/3 (`empty_head`, `simplex_overflow`, `early_exit_bypass`) | Non-empty nucleus head invariant, simplex convex weight bounds, full-depth execution gate (`executed_layers == total_layers`) | `decode_rattle_v1.cu` (`O(V)` radix `top_p` CPU + CUDA entropy-gated convex multi-exit fusion) |
| `router/` | 6 | 3/3 (`nonunit_fwd`, `single_expert_leak`, `partition_drop`) | Unit-preserving straight-through gate (`forward_gain == 10000 bp`, zero step-0 forward shock), backward gain routing, token partition conservation | Python/PyTorch STE router boundary |

## Measured Physical GPU/CPU Execution Results (Non-Proof Evidence)

Measured separately on Turing (`sm_75`, GTX 1660 SUPER, PyTorch 2.9.1+cu128) against reference PyTorch implementations:

- `packed`: `0 / 805,306,368` bit/rank diffs; `threshold` `10.43x` faster (`295.6 s -> 28.3 s/step`, temp VRAM `80 -> 0 MiB`); `expand` `2.76x` faster (`23.5 s -> 8.5 s/pass`).
- `movecap` / `movecap_v2`: `0` bit diffs across tested `fp32`/`fp16` large linear shapes (`11.8x-68.2x` vs reference PyTorch).
- `adafactor`: `2.63x` faster (`285.0 s -> 108.4 s/step`, peak temp VRAM `1,152 -> 0.3 MiB`), `< 1.1e-6` max relative error, NaN fail-closed leaving `R`/`C`/`t` untouched.
- `decode`: `V = 200,019` `top_p = 0.95` CPU `5.35x` faster (`13.86 -> 2.59 ms`); CUDA adaptive convex multi-exit fusion `0.097 ms` (`4.93x` vs PyTorch CPU `0.479 ms`), strictly enforcing full depth.

## Scope & Limits

- A passing `theorem` + `typing` verdict applies **only** to the Rattle contracts (`*_core.rt`) under the upstream Rattle trusted computing base.
- The CUDA/C++ kernels (`*.cu`), PTX JIT, GPU driver, floating-point rounding parity, and benchmarks are tested by execution and differential checks, **not** formally proved end-to-end.
- `build.sh` uses `compiler link --unproved` for the FFI shared library wrapper around the checked core contracts.

## Reproducing Proofs & Builds

Copy `env.sh.example` to `env.sh` inside any suite directory, configure your Rattle toolchain paths, and run:

```bash
./prove.sh                     # checks *_core.rt (expected rc=0)
./prove.sh mutant1_*.rt m1     # negative-control check (expected rc=1)
./build.sh                     # builds librattle_<suite>.so
```
