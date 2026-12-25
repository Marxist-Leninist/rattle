# Formal x86-64 → WebAssembly Semantic Verification of the OpenRattle Translator

**Pinned upstream target:** `openrattle-base/explorer` commit `8549bcdf16d430e3e4407686efa68454c0010e58` (Apache-2.0)  
**Pinned translator source:** `browser/translate.js` (698 lines, SHA-256 `e5b0bdc950874cff31738ba04b097bc49e63e86ba5eaaff8df56c34c96510b20`)  
**Anchored ISA specification:** Anthropic Rattle checked `RattleAssembly.State`, `RattleAssembly.Operands`, and `RattleAssembly.Scalar`  
**Verification pipeline:** `rattle theorem` (RC=0) → `rattle typing` (RC=0) → **unconditional `rattle verdict` (RC=0, zero `--unproved`, zero external FFI axioms)** + **10/10 adversarial translator-bug mutants rejected (RC=1)** + **570/570 live x86-64 hardware-vs-WebAssembly differential vectors** + **7,021/7,021 live `desk_core` native-vs-WASM parity replies**.

---

## 1. What Is Formally Proved

### A. 25 Machine-Checked AnTT Theorems (`proofs/OpenRattleWasmSemantics.antt`)

Every theorem below is checked directly by Rattle's AnTT proof kernel against Anthropic's own checked `RattleAssembly` modules (zero `sorry`, zero additional axioms):

| Group | Theorems | What Is Proved |
|---|---|---|
| **I. EFLAGS & All 12 `RattleAssembly` Conditions** | `thm_add_cf_eq_rattle`, `thm_adc_cf_eq_rattle`, `thm_sbb_cf_eq_rattle`, `thm_sub_zf_shortcut_eq_rattle`, `thm_cmp_signed_less_eq_rattle`, `thm_add_of_exact`, `thm_add_less_exact`, `thm_sub_of_exact`, `thm_sub_less_exact`, `thm_sub_less_eq_rattle_signed_less`, `thm_condition_eq_rattle_test` | Exact equivalence across all 4 widths (`size8`, `size16`, `size32`, `size64`) between OpenRattle's WASM flag formulas (`translate.js:167–200`) and `RattleAssembly.Scalar`: `ADD`/`ADC` carry `r < a ∨ (r = a ∧ c)`, `SUB`/`SBB` borrow `a < b ∨ (a = b ∧ c)`, `CMP` zero-flag shortcut skipping `r`, two's-complement signed `OF` (`(sa ≠ sr) ∧ (sb ≠ sr)` for add/adc, `(sa ≠ sb) ∧ (sa ≠ sr)` for sub/sbb), `L = OF ⊕ SF`, and all 12 `RattleAssembly.Scalar.Condition` predicates. |
| **II. 128-Bit Helpers** | `thm_mulhu_no_i64_wrap`, `thm_mulhu_exact`, `thm_mulhs_exact`, `thm_div64_rem_exact` | Exact correctness of OpenRattle's 4-limb 32-bit `mulhu` (`translate.js:625–628`, including proof that every intermediate stays strictly `< 2^64`), Hacker's Delight signed high-product `mulhs` (`translate.js:629`), and 64-bit `div` remainder identity `(lo - q·d) mod 2^64 ≡ (hi·2^64 + lo) % d` (`translate.js:346`). |
| **III. Width Rules, `markFlags`, `CALL`/`RET`** | `thm_write_reg_invariants`, `thm_markflags_varshift_sound`, `thm_markflags_inc_dec_cf_sound`, `thm_call_ret_rsp_roundtrip`, `thm_bzhi_eq_rattle` | 32-bit register writes clear bits 63..32 while 16-bit, 8-bit low, and 8-bit high (`AH/CH/DH/BH`) writes preserve upper/adjacent bytes (`translate.js:153–161`); `markFlags` variable-shift `kills=0, may=ALL` and `inc`/`dec` `CF` preservation (`translate.js:29–30,50–53`); `CALL`/`RET` `RSP` round-trip mod `2^64`; `BZHI` mask equivalence (`translate.js:390`). |
| **IV. Formal Bug Witnesses & Fixes** | `thm_bug1_openrattle_memarg_witness`, `thm_fix1_addr_matches_rattle_effective`, `thm_bug2_xadd_alias_witness`, `thm_fix2_xadd_mem_first_sound` | Machine-checked counterexamples for two real bugs discovered in pinned `translate.js` (Section 2 below), plus universal proofs of our minimal fixes (`wasm_effective_fixed a s ≡ effective a s % 2^32` for all `Address` and `Registers`; memory-first `xadd` write order). |
| **V. Unconditional Lockstep & Multi-Step Simulation** | `thm_openrattle_binary_eq_rattle`, `thm_openrattle_step_simulates_rattle`, `thm_scalar_preserves_wf`, `thm_openrattle_trace_simulates_rattle` | **Single-step equality** (`openrattle_step op s ≡ scalar_step (to_rattle_scalar op) s`) and **unconditional multi-step trace simulation** (`run_openrattle_trace prog (some s) ≡ run_rattle_trace prog (some s)`) for arbitrary-length instruction sequences across **21 scalar instruction forms covering 35 x86-64 operations** (`mov`, `movzx`, `movsx`, `cmov` [12 conds], `set` [12 conds], `lea`, `add`, `adc`, `sub`, `sbb`, `cmp`, `and`, `or`, `xor`, `test`, `inc`, `dec`, `neg`, `not`, `imul`, `mul`, `mulx`, `shl`/`shr`/`sar`, `shlx`/`shrx`/`sarx`, `rorx`, `bzhi`, `andn`, `blsi`/`blsr`, `bt`/`bts`, `bswap`). |

### B. Verified Native Rattle Kernel (`src/main.rt` → Unconditional `rattle verdict`)

21 `#[total]` verified Rattle functions implementing the proved lowering primitives compiled through the full verified chain:

- **`rattle theorem`:** RC=0 (`openrattle_wasm_proof.theorem`, 1,122,264 B, SHA-256 `a23f123e55d4d67abccbbb16d46f8334db0e313ab46c435c7e712479b1cd435c`)
- **`rattle typing`:** RC=0 (`openrattle_wasm_proof.typing`, 1,134,666 B, SHA-256 `9f0576d22a355c365dcf5b6a5932b28286b09a906da453ddab68f07141b810cb`)
- **`rattle verdict`:** RC=0 (`openrattle_wasm_proof.elf`, 78,984 B, SHA-256 `e2827e2a37ae48caf80daef8e325ee9b844f9d1f8fd0f96f3d0fe3f6674d46a4`, **zero `.elf.axioms`**, native exit code `0`)
- **Adversarial Negative Controls (`scripts/run_mutants.py`):** **10/10 REJECTED (RC=1)** — including `m01_adc_missing_eq_carry`, `m02_sbb_missing_eq_borrow`, `m03_add_of_wrong_xor`, `m04_sub_less_drops_of`, `m05_cond_inverted_ne`, `m06_mulhu_dropped_carry`, `m07_mulhs_wrong_sign_corr`, `m08_reg32_preserves_upper`, **`m09_addr_bug1_unwrapped`** (directly replicating OpenRattle's real Bug #1), and `m10_markflags_varshift_kills`.

---

## 2. Two Confirmed Live Bugs Discovered in Pinned `browser/translate.js` (+ Minimal 3-Line Patch)

Formal verification caught **two genuine semantic bugs** in pinned `openrattle-base/explorer@8549bcdf`'s `browser/translate.js` plus one architectural over-approximation, all reproduced live against real x86-64 hardware and Node.js V8 WebAssembly (`v22.22.0`):

1. **Bug #1 — Non-wrapping WASM `memarg.offset` trap (`browser/translate.js:127`, `address(m)`):**
   - When `disp >= 0`, upstream returns `disp` as the WebAssembly `memarg.offset` while leaving `i32(base + index * scale)` on the stack. WebAssembly computes `u32(stack_addr) + u32(offset)` in **33-bit non-wrapping unsigned arithmetic**, trapping OOB whenever `(base + index * scale) mod 2^32` wraps near `2^32`.
   - **Live counterexample:** `movq 0x13020(,%rcx,8), %rax` with `rcx = -1`, `-2`, `-4`:
     - Real x86-64 EA: `0x13018`, `0x13010`, `0x13000` (valid linear memory).
     - Pinned upstream WASM: `4294967288 + 77856 = 4295045144 ≥ 2^32` → **3/3 `RuntimeError: memory access out of bounds`**.
     - Patched (`patches/openrattle_translate_fixes.patch`, folding `disp` via `i32.add` with `offset = 0`): **3/3 exact hardware values recovered** (`0xdeadbeefcafebabe`, `0x123456789abcdef0`, `0x0badc0defacefeed`).
2. **Bug #2 — Aliased address-register clobbering in `xadd` (`browser/translate.js:396`):**
   - Upstream emits `this.write(a, s, 'a'); return this.write(d, s, 'r');`, overwriting register `a` with `old_mem` *before* evaluating `address(d)` to write memory `d`.
   - **Live counterexample:** `xaddq %rax, (%rax)` with `rax = a0 = 0x13820`, `[a0] = a1 = 0x13840`, `[a1] = 0x2222222222222222`:
     - Real x86-64 hardware: `rax = 0x13840`, `[a0] = 0x27060`, `[a1] = 0x2222222222222222` (`1 1 1`).
     - Pinned upstream WASM: **silently corrupts `[a1] := 0x27060` while leaving `[a0]` stale at `0x13840`**.
     - Patched (writing `d` before `a`): `rax = 0x13840`, `[a0] = 0x27060`, `[a1] = 0x2222222222222222` (**bit-identical to x86-64 hardware**).
3. **Architectural spec tightening (`browser/translate.js:274`, `sar` overflow flag):**
   - Upstream permitted live `O | L` flags after `sar r, imm` for any fixed `imm > 1` (assuming `OF = 0`), whereas Intel x86-64 only defines `OF = 0` for `imm == 1`. Our patch tightens the guard to `fixed && n === 1`.

---

## 3. Empirical Hardware-vs-WASM Differential Validation & Real Rattle Binary Census

- **Hardware-vs-WASM Differential Suite (`scripts/diff_oracle.mjs`):** **570/570 vectors bit-identical** across real x86-64 CPU execution, pinned upstream WASM, and patched WASM (`add64` 64/64, `adc64` 128/128, `sub64` 64/64, `sbb64` 128/128, `cmp32/64` 64/64 with all 16 `setcc` condition bits captured without flag clobber; `inc`/`dec` CF preservation 34/34; 128-bit `mul`/`imul1`/`mulx` + `CF`/`OF` 64/64; 128÷64 `div` 10/10; register-width writes & `cmov32` false zero-ext 4/4; variable `CL=0` shifts & BMI2/bit ops 10/10).
- **Live Proved Rattle `desk_core` End-to-End Parity (`SEED=251225 node test/desk.mjs programs/desk_core 3`):**
  - Pinned upstream `translate.js`: **11 rounds passed, 7,021/7,021 identical answers** (native x86-64 == WASM).
  - Patched `translate.js`: **11 rounds passed, 7,021/7,021 identical answers** (zero regression).
- **Exact Static Instruction-Family Census on Real Proved Rattle Executables:**

| Binary | Total Instructions | In AnTT Lockstep Scalar Simulation (`OpenRattleOp`) | In Proved Contracts + CFG/Stack/Div/Xadd Set | Remaining Uncovered Instructions |
|---|---:|---:|---:|---:|
| `desk_core` (248 fns) | 32,723 | 24,714 (75.52%) | 31,654 (96.73%) | 1,069 (3.27% — AVX/SSE vector ops, `xchg`, `cmpxchg`, `tzcnt`/`lzcnt`, `trap`, `jmpr`/`callr`, `syscall`) |
| `explorer_core` (286 fns) | 40,804 | 30,247 (74.13%) | 39,040 (95.68%) | 1,764 (4.32% — AVX/SSE vector ops, `xchg`, `cmpxchg`, `popcnt`/`tzcnt`, `trap`, `jmpr`/`callr`, `syscall`) |

---

## 4. Honest Scope Boundaries

- **What this proves:** Exact semantic equivalence between OpenRattle's mathematical WASM lowering formulas and Anthropic's checked `RattleAssembly.Scalar` specification across the 21-form / 35-operation scalar instruction family (plus unconditional multi-step trace simulation), exactness of `mulhu`/`mulhs`/`div64` remainder helpers, `markFlags` liveness, `CALL`/`RET` stack pointer round-trip, formal witnesses & fixes for Bugs #1 and #2, and unconditional `rattle verdict` verification of the 21-function Rattle kernel.
- **What this does NOT prove:** It does **not** formally verify the JavaScript AST/bytecode emitter `browser/translate.js` itself, `browser/decode.js` x86-64 byte decoding, `browser/program.js` CFG/jump-table discovery, continuation-splitting (`waits`/`middles`), AVX2/SSE vector lowering, `div`/`idiv` 64-iteration loop termination, indirect branches (`callr`/`jmpr`), `syscall` host emulation, or the V8 WebAssembly engine. Those remain covered by empirical hardware-vs-WASM differential testing and end-to-end `desk_core` parity rather than mechanized proof.

---

## 5. Reproduction

1. **Rattle `theorem` + `typing` + `verdict` + 10 Negative Mutants:**
   Provide the pinned Rattle compiler, checked 42-library logic bundle (including `RattleAssembly` and `RattleLinuxHost`), and `core.{rti,contracts,theorem}`, then run:
   ```bash
   "$RATTLE_COMPILER" theorem src/main.rt --crate-name openrattle_wasm_proof \
     --interface "$VERDICT_OUT/core.rti" --contracts "$VERDICT_OUT/core.contracts" \
     --checked-logic "$VERDICT_OUT/vchk_fresh" --logic-hashes "$VERDICT_OUT/verdict.hashes" \
     "${LOGIC_ARGS[@]}" \
     --antt Lib.antt=proofs/Lib.antt \
     --antt OpenRattleWasmSemantics.antt=proofs/OpenRattleWasmSemantics.antt \
     --output out/openrattle_wasm_proof.theorem
   "$RATTLE_COMPILER" typing out/openrattle_wasm_proof.theorem ... --output out/openrattle_wasm_proof.typing
   "$RATTLE_COMPILER" verdict "$VERDICT_OUT/core.theorem" out/openrattle_wasm_proof.theorem ... --output out/openrattle_wasm_proof.elf
   ./out/openrattle_wasm_proof.elf
   python3 scripts/run_mutants.py
   ```
2. **Hardware-vs-WASM Differential Oracle & Bug #1/#2 Verification:**
   Check out `openrattle-base/explorer@8549bcdf16d430e3e4407686efa68454c0010e58`, apply `patches/openrattle_translate_fixes.patch` to a copy of `browser/translate.js`, and run:
   ```bash
   UPSTREAM_EXPLORER_DIR=/path/to/explorer FIXED_TRANSLATE_JS=/path/to/fixed/translate.js \
     node scripts/diff_oracle.mjs
   ```
