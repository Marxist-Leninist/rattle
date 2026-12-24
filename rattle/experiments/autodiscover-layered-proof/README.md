# Rattle Automated Universal Theorem Discovery & 6-Layer Verification Calculus

Verified on GETH (Intel Xeon Skylake, x86_64 Linux) on 2026-12-24 using Rattle compiler SHA-256 `31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a`.

## Why This Exists

Surviving a finite numerical screen (e.g., 40,000 exact samples on `Q=100`) is **falsification**, not a proof. This upgrade turns discovery into an end-to-end **universal proof-promoting pipeline** and embeds it inside a **6-layer connected verification & assumption-tracking model**:

1. **6-Layer Connected Verification & No-Axiom-Laundering Calculus (`layered_stack.rt`)**:
   - Explicitly models all 6 verification layers:
     - **L1**: Pure Mathematical / Unbounded Arithmetic
     - **L2**: Floating-Point / Outward-Interval Rounding & Overflow
     - **L3**: Compiler Lowering & Register Allocation
     - **L4**: CPU/GPU Machine Instruction Semantics
     - **L5**: Memory Hierarchy, Alignment, Disjointness & Concurrency
     - **L6**: OS, Allocator, Storage I/O & Empirical Runtime Telemetry
   - Formal trust lattice (`0 = UNPROVED`, `1 = CONDITIONAL`, `2 = PROVED`):
     - `finite_screen_is_not_proof`: proves that even `10^12` passing finite samples yield `0 (UNPROVED)` unless `theorem`, `typing`, and `verdict` all pass.
     - `trust_compose` & `end_to_end_stack_trust`: prove that adding ANY unverified/empirical axiom (`extra_axioms > 0`) ALWAYS downgrades the composed result to `< 2 (CONDITIONAL)`, and ANY unproved layer forces `0 (UNPROVED)`.
     - `library_admit_discovered`: blocks admission unless finite screen survived, universal `theorem` (`rc=0`), `typing` (`rc=0`), native `verdict` (`exit 42`), AND a negative soundness mutant rejection (`rc=1`) all passed, with valid layer `1..6` and honest `PROVED (2)` vs `CONDITIONAL (1)` tagging.
     - Extends beyond quadratic GD with `non_quadratic_lsmooth_descent` (general L-smooth descent), `adamw_safe_step_bound` (adaptive AdamW safe per-coordinate step cap), and `register_spill_count` (compiler/ISA register-file spill law).

2. **Automated Conjecture-to-Proof Discovery Engine (`rattle_discover.py`)**:
   - Synthesizes **38 symbolic candidates** across 5 domains (`L1` interval contraction, `L2` outward rounding & fusion, `L3/L4` compiler hoisting + register spills, `L5` streaming I/O ceiling & roofline bandwidth, `L1/L2` non-quadratic decoupled AdamW T-step norm envelope + finite-gap separation).
   - Screens every candidate on **576,400 exact finite evaluations** → **26 false candidates** disproved immediately at Stage 1 with exact counterexamples.
   - Automatically emits standalone `.rt` files for all **12 finite-screen survivors** and invokes Rattle's real universal prover (`theorem`, `typing`, `verdict` ELF):
     - **4/4 finite-screen traps refuted (`rc=1`, empty `.theorem`)**:
       - `d1_trap_q101_shift` (survived 40,000 finite checks on `Q=100`, refuted universally at `q >= 101`)
       - `d2_trap_u101_shift` (survived 5,000 finite checks on `u <= 100`, refuted universally at `u >= 101`)
       - `d3_trap_avx512_r17` (survived 2,400 finite checks on `R <= 16`, refuted universally on AVX-512 `R=32`)
       - `d5_trap_t21_shift` (survived 2,000 finite checks on `t <= 20`, refuted universally at `t >= 21`)
     - **8/8 genuine universal theorems proved & auto-promoted** (`theorem rc=0`, `typing rc=0`, `verdict exit 42`, plus **8/8 per-candidate negative mutants rejected `rc=1`**), alongside **5 auto-synthesized dominance & auxiliary theorems** (proving `max(q-lo, hi-q) <= q-1 < q`, fused `k_fused*u < k_unfused*u`, roofline byte-traffic dominance, decoupled WD strict shrinkage, and the non-zero finite-screen unchecked gap).

3. **Unified 23-Theorem Library & Native C-ABI Cross-Check**:
   - `verified_discovered_library.rt` (**23 `#[total]` theorems**) passed full `theorem` (`rc=0`, `7.49s`), `typing` (`rc=0`), and `verdict` ELF (`exit 42`, SHA-256 `cda34194b03eae91...`).
   - **5/5 unified negative soundness mutants rejected (`rc=1`)**: `mut1_axiom_launder` (`no_axiom_laundering`), `mut2_finite_as_proof` (`finite_only_never_proved`), `mut3_admit_no_mutant` (`rejects_no_mutant_check`), `mut4_spill_drop` (`zero_iff_fits`), `mut5_ceil_offbyone` (`covers`). (13 negative mutants rejected in total.)
   - Compiled to native C-ABI `librattle_autodiscover_layered.so` (10 `rt_*` exports) and verified against real 20-instruction AdamW kernel & 3-seed qualification receipts (`NATIVE-LAYERED-RECEIPT.json`).

## Honest Scope & Limits

- Auto-discovered theorems are newly derived and machine-checked within this Rattle library from symbolic grammars; we do **not** claim they are novel to mathematics literature without separate literature review.
- Rattle's universal prover checks bounded `u64` / scaled fixed-point arithmetic domains (up to `10^12`), not unbounded real analysis or full IEEE-754 bit-level hardware silicon microcode.
- Full end-to-end neural training claims that rely on hardware/OS timing and non-quadratic empirical loss dynamics are explicitly classified by `end_to_end_stack_trust` as `1 (CONDITIONAL)`, never `2 (PROVED)`.
