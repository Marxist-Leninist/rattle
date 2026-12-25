# Proved Shared-Library (`cdylib`) Verdicts in Rattle

This branch extends the Rattle compiler so crates exporting safe, unconditional `#[unsafe(no_mangle)] pub extern "C" fn` entry points can be formally proved and linked into a Linux `.so` shared library **without `--unproved`** via:

```
rattle theorem -> rattle typing -> rattle imports --library -> cc -shared -Wl,-z,nodelete -> rattle verdict -O3 --no-fallback --image base.so
```

## Compiler Changes (`rattle/compiler/`)

1. **Fail-Closed Export Admission (`proving/goals/src/callee.rt`, `proving/prover/src/theorem/foreign.rt`):**
   - Added `Callee::is_safe_unconditional_export()`: admits Rattle-defined `extern "C"` exports **only** when `!is_foreign_function()`, safe (`!is_unsafe`), unconditional (`!has_requires && !has_starred_requires`), `Offer::Plain`, `level_count == 0`, no unwritten generics, valid C-ABI types, and valid `Role::Entry` crossing.
   - Any `unsafe extern "C" fn` or `extern "C" fn` carrying a `requires` precondition is **rejected fail-closed** at `verdict` (`"foreign code may call it, and nothing holds that to its requires"`), because foreign C/Python callers cannot be held to Rattle preconditions.
   - Proved exports are excluded from `foreign_library` axioms (`state_contracts`) because their bodies are formally proved, not assumed.
2. **Conditional Verdict Exports & Empty-Imports Universe Fix (`proving/prover/src/verdict/assuming.rt`, `proving/prover/src/lib.rt`):**
   - Added `prover::Export` and `ConditionalVerdict::exports()`.
   - Separated `Role::Entry` exports from foreign imports in `find_boundary`, allowing zero foreign imports when `!exports.is_empty()`.
   - Lifted empty-import `Axioms` record to `std.Logic.Lift {0, 𝓁 + 2} (record {})` so AnTT `RattleForeign.Verified.Assumption` (`ForeignCode -> Type (𝓁 + 2)`) checks with zero changes to the trusted AnTT logic (`logic.hashes` unchanged).
3. **Retaining Exported Roots Across MIR Pruning (`backend/build/src/{lib,passes,optimize,generate}.rt`):**
   - Added `Program::extra_roots` so `Pass::Prune`, `Pass::PruneMethods`, `Pass::EmptyStatics`, and `optimize::run` retain exported `extern "C"` functions and their callees even when `main()` does not call them.
4. **Shared-Library Linking & `--library` Import Tables (`backend/abi/ffi/hosted/src/{boundary,image}.rt`, `backend/codegen/src/unlinked.rt`, `cli/src/{arguments,steps}.rt`, `cli/rattle/src/{hosted,axioms}.rt`):**
   - Added `rattle imports --library` (`Boundary::of_library`) to emit a shared-library `.init_array` import table even when a crate keeps `pub fn main() {}` as its `RattleLinuxHost` verdict anchor.
   - Separated import adapters/stubs (checked during `proved::build`) from export adapters/stubs (attached alongside `_enter` in `Unlinked::link_hosted_library` during the hosted `hosted::library_runtime` link).
   - Documented every proved C-ABI export transparently in `.so.axioms`.

## Verification: `dblock_engine_proved.so` (Zero `--unproved`)

- **Source & Proofs:** `src/dblock_engine_proved.rt` (8 exported C-ABI functions + proved IEEE-754 FP32 finite/NaN-free primitives + 24-step Newton-Raphson `sqrt` + `idx2d`), `proofs/DiffusionBlocksBounds.antt` (7 unbounded asymptotic/break-even theorems), `proofs/Invariants.antt` (5 loop invariants), `proofs/Lib.antt` (**143 proof obligations discharged**).
- **Build Result:** `dblock_engine_proved.so` (139 KB, SHA-256 `8fa0cb2c9cb403b3a79455db2319acac6e61a4f8da06f81278a8c0851cd64a01`), 8 dynamic C symbols exported via `nm -D`, zero `--unproved` flags.
- **Live `ctypes.CDLL` & FD Gradient Parity:**
  - `rattle_dblock_gemm_fwd` (`32x64 @ 64x64`): `max_err = 5.96e-07` (`accum = 1.43e-06`)
  - `rattle_dblock_gemm_bwd_dx` / `rattle_dblock_gemm_bwd_dw`: `dx_err = 7.15e-07`, `dw_err = 3.58e-07`
  - `rattle_dblock_edm_euler_step` (`n = 2048`): `max_err = 2.38e-07`
  - `rattle_dblock_snr_mse_fwd_bwd`: `loss_err = 1.00e-07`, `grad_err = 0.00e+00`
  - `rattle_dblock_adamw_step` (`n = 2048`, proved Newton `sqrt`): `max_err = 2.59e-07`
  - `rattle_dblock_check_2t_mask`: `1024/1024` exhaustive `T = 16` pairs + out-of-range guards
  - `rattle_dblock_budget_check`: exact `O(1)` VRAM and `p * m < K` break-even boundary
  - Central finite-difference gradient parity (`X` cos `0.999997`, `W1` cos `0.999981`, `W2` cos `0.999998`) + 50-step AdamW training (`0.336895 -> 0.000344`, 979.8x reduction)
  - `12/12` malformed / NaN / Inf / OOB calls safely returned `-1` / `-2` with zero crashes.
- **Fail-Closed Negative Mutants (`5/5` rejected, zero `.so` / `.theorem` emitted):**
  - `m1_compiler_export_requires`: rejected at `verdict` (`rc = 1`, `"foreign code may call it..."`)
  - `m2_compiler_export_unsafe`: rejected at `verdict` (`rc = 1`, `"foreign code may call it..."`)
  - `m3_proof_oob_dim` (`m > 129`): rejected at `theorem` (`rc = 1`)
  - `m4_proof_mask_leak` (`k_pos <= t`): rejected at `theorem` (`rc = 1`)
  - `m5_proof_nan_unguarded` (dropped `is_fin` guard): rejected at `theorem` (`rc = 1`)
- **Standalone Executable Regression:** standalone `verdict -O3` ELF (`63,344 B`) passed and exited `0`.

## Honest Trusted-Base & Scope Boundaries

- **Formally proved by AnTT:** All 143 goals in `dblock_engine_proved.rt` (memory bounds, integer overflow freedom, IEEE-754 FP32 `NotNan` & finiteness, `2T x 2T` causal non-leakage, `DiffusionBlocksBounds.antt` unbounded complexity/break-even theorems), MIR typing (`typing`), and `Program` conditional verdict checking (`verdict`) against unchanged `logic.hashes`.
- **Trusted base (explicitly noted in `dblock_engine_proved.so.axioms`):** The C-ABI entry adapters (`Role::Entry`), `hosted::library_runtime`, the second ELF link (`image.join`), glibc/libpthread, foreign C/Python caller upholding C-ABI & valid buffer pointers of size `CAP = 16384`, and the `rattle` compiler binary itself (bootstrapped unproved as upstream Rattle does).
- **Minimal `core.rt`:** `dblock_engine_proved.so` links against a proved minimal `core.rt` using fixed-capacity proved arrays (`&[f32; 16384]` / `&mut [f32; 16384]`) with dynamic dimension guards (`<= 128x128` / `<= 16384`, supporting arbitrary larger shapes via tiling/chunking) rather than re-proving the full 500 MB `library/core` (`RefSlice`/`MutSlice`/`f32x8`).
