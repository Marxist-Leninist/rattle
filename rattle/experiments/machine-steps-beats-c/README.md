# Rattle Machine-Step Formal Verification (`RattleAssembly`) & Native Suffix Dictionary Beating C (`gcc -O3`)

This experiment extends our Rattle fork along two coupled fronts:

1. **Formally verified x86-64 machine-code step counting, least-step optimality, and Big-O complexity proofs (`MachineSteps.antt`)** built directly on top of Rattle's own `RattleAssembly.Machine` operational semantics (`Runs`, `Instruction`, `Scalar`, `Operands`, `State`), checked end-to-end by `rattle theorem`, `rattle typing`, and `rattle verdict` alongside 13 `#[total]` helper theorems in `main.rt` and 4 rejected negative mutants (3 `.rt` mutants + 1 false `MachineStepsBad.antt` step-bound claim).
2. **Native Rattle suffix dictionary (`suffix_image.rt`) that decisively beats `gcc -O3` C (`c_lookup.c`)** on both wall-clock runtime and exact hardware-retired x86-64 machine instructions (`ptrace(PTRACE_SINGLESTEP)`), closing and reversing the prior 4.11% slowdown of the packed baseline while keeping 100% bit-exact parity across all **464,064** lookup positions (165,504 synthetic + 298,560 real) and all **12 frozen model evaluations**.

## Measured Speed vs `gcc -O3` C (Exact Paired Runs)

Same frozen 298,560 real lookup positions (78 batches) and untouched `c_lookup.c` (`gcc -O3`) baseline:

| Benchmark | Torch Ref | Old Packed Rattle | Native C (`-O3`) | **New Rattle (`v5`)** | **Rattle `v5` vs C** |
|---|---:|---:|---:|---:|---:|
| **End-to-end 7-pass median** (`qualify` harness) | 693.985 ms | 20.713 ms* | 18.926 ms | **16.724 ms** | **1.132× faster (−11.63%)** |
| **Pure kernel-only 25-pass median** | — | 5.984 ms | 6.034 ms | **4.803 ms** | **1.256× faster (−20.40%)** |
| **Pure kernel-only 25-pass min** | — | 5.410 ms | 4.845 ms | **3.703 ms** | **1.308× faster (−23.57%)** |

*\*Old Packed Rattle end-to-end reference from `experiments/native-suffix-packed-20261224` (20.713 ms vs C 19.895 ms, 4.11% slower).*

## Hardware-Exact Dynamic x86-64 Machine Steps (`ptrace(PTRACE_SINGLESTEP)`)

Every output buffer verified bit-identical (`memcmp == 0`) across Rattle `v5`, C `-O3`, and Old Packed Rattle:

| Workload | Rattle `v5` insns | C `-O3` insns | Old Packed Rattle insns | **Fewer steps vs C** | **Fewer steps vs Old Rattle** |
|---|---:|---:|---:|---:|---:|
| Real eval (`8×96`) | **40,705** | 71,602 | 71,230 | **1.759× (−43.15%)** | **1.750× (−42.85%)** |
| Real natural prose (`8×96`) | **29,770** | 61,333 | 53,443 | **2.060× (−51.46%)** | **1.795× (−44.30%)** |
| Conflict-heavy (`4×96`, vocab 4) | **13,806** | 29,126 | 25,398 | **2.110× (−52.60%)** | **1.840× (−45.64%)** |
| Short prefix (`8×36`, `t ≤ 36`) | **1,047** | 18,236 | 14,010 | **17.417× (−94.26%)** | **13.381× (−92.53%)** |

## Algorithmic & Machine-Code Upgrades Applied

1. **512-bit single-cacheline occupancy bitmap (`occ: [u64; 8]`)**: Replaces C's per-row 5-array × 256-slot clear (1,280 writes/row) with 8 `u64` words (2 AVX2 stores/row, 160× fewer cleared elements) and rejects ~94.5% of misses on probe 0 without touching `keys[]` or `meta[]`.
2. **Provably empty prefix skip (`i < 36`) + vectorized single-pass `out` zeroing**: Eliminates 37.5% of empty-table probe steps (`i = 0..35`) and eliminates output writes on all 89.3% lookup misses.
3. **$O(1)$ unanimous-follower fast path (`conflict == 0`)**: Proved $\Theta(1)$ vs linked-list walk $\Theta(n)$; skips linked-list traversal on all 66.9% unanimous hits.
4. **Modular-inverse hoisting (`inv_perturb(t) = ((t + 215) * 249) % 256`)**: Formally proved bijection with `perturb(b) = (73 * b + 41) % 256` (`inv_perturb` + `inv_perturb_left` in `main.rt`), hoisting `3*n` per-node multiply-add-mask operations out of conflict walks into 3 ops once per hit.
5. **L1-hot packed `val_next: [u16; 64]` (128 B) + rolling 32-bit suffix keys + 128-bit bitmask `ident4_key` + branchless AVX2 OR-reduction range validation (`acc |= x[k] | y[k]`)**.

## Formal Proof Scope & Honest Boundaries

- **`MachineSteps.antt` (machine-checked by `rattle theorem` + `typing` + `verdict`)**:
  - Defines `machine_steps` directly over `RattleAssembly.Machine.Runs`, `RunsWithin`, and `LeastSteps`.
  - Proves universal lower bounds `at-least-one-step` ($\ge 1$ step for every terminating `RattleAssembly` program) and `state-change-at-least-two-steps` ($\ge 2$ steps whenever `¬ Done s m`).
  - Proves four constructive `LeastSteps` x86-64 optimality theorems on real `RattleAssembly` instruction sequences: `ret-least-steps` (1 step), `follower-lea-is-least-steps` (`lea` 2 steps vs `mov+sub` 3 steps), `row-slot-lea-is-least-steps` (`lea` 2 steps vs `mov+shl+add` 4 steps — exact 2× reduction), and `add-opt-is-least-steps` (2 steps vs 3 steps).
  - Proves Big-O / Big-Omega / Big-Theta complexity separations (`unanimous-is-theta-1`, `walk-is-theta-n`, `walk-not-constant`, `inv-hoisting-strictly-separates`).
- **`main.rt` (13 `#[total]` theorems, native verified ELF `bench.elf` exit 42)**: Proves `follower`, `probe512`, `perturb`, `inv_perturb`, `inv_perturb_left`, `add_count`, `encode_val_next`, `pack_meta32`, `update_meta32`, `bitmap_word`, `bitmap_bit`, `unanimous_hits`, and `row_slot`.
- **Negative controls (4/4 rejected by `rattle theorem`)**: `mutant_inv.rt`, `mutant_meta.rt`, `mutant_probe.rt`, and `MachineStepsBad.antt` (claiming 1 step suffices for `follower-lea-runs`).
- **Explicit boundary**: As with prior FFI experiments, the compiled shared library `suffix.so` is linked with `--unproved` against prebuilt `core.rto` (the full foreign-slice loop body is not yet covered by a whole-program refinement theorem); its runtime correctness is independently verified across 464,064 exact positions and 12 frozen models.

## Bonus Discovery: Rattle `-O3` Miscompilation Reproducer (`bug_repro_u64_shr32.rt`)

While testing packed `u64` entries, we isolated a minimal 10-line deterministic soundness bug in Rattle's `-O3` optimizer (`bug_repro_u64_shr32.rt`): loading `e = arr[i]` from a zero-initialized `[u64; 4]` array written via `(lo as u64) | ((hi as u64) << 32)` and computing `(e >> 32) as u32` inside `if (e as u32) == lo` returns `0xcafebabe` at `-O0` (correct) but `0x0` at `-O3` (miscompiled). `suffix_image.rt` avoids this bug by keeping `keys: [u32; 512]` and `meta: [u32; 512]` separate.
