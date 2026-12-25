# Rattle Unified Logic-Patterns & Coding-Obligation Library (2026-12-25)

A reusable, formally proved Rattle logic-checking library that **unifies formal deductive logic patterns directly with software coding verification** (guard entailment, branch refactor equivalence, fail-closed access-control policies, and strict separation between formal deductive validity and informal heuristic fallacy scores), with an interactive live demonstration at `/fallacies/`.

## Live Offline Mirrors (100% Client-Side, All 4 HTTPS Mirrors)
- Primary: https://opentransformers.dynv6.net/fallacies/
- Mirror SG1: https://sg1.opentransformers.dynv6.net/fallacies/
- Mirror SG2: https://sg2.opentransformers.dynv6.net/fallacies/
- Mirror zqx: https://zqx.lat/fallacies/

## Builds on & Formally Qualifies Peer Foundation (`experiments/logic-patterns-reference-20261225`)
We preserved Dot's unqualified reference branch (`b3ae739d`) untouched and ran the real Rattle compiler on it:
- **Compiler findings on verbatim unqualified source:** Dot's source used Rust's `assert!` macro (not in Rattle scope) and omitted spaces around AnTT infix operators (`a/1`, `255-a`).
- **Real Rattle qualification result:** After fixing `main() -> u8` and AnTT infix spacing, the entire 3-atom propositional core passed `rattle theorem` (`rc=0`), `rattle typing` (`rc=0`), and **unconditional `rattle verdict` native ELF** (`rc=0`, zero `--unproved`), and rejected all `3/3` staged mutants on their exact violated proof obligations.

## Unified Coding-Verification Architecture (`rattle/logic_patterns_unified.rt`)
1. **3-Atom (8-Row) Deductive Core (`logic_pattern_receipt`)**: 100% ABI-compatible with `experiments/logic-patterns-reference-20261225` (`256*status + countermask`, exact packed-u16 SHA-256 digest `d56646f2fa08414494e5af8b3eff00d0522d5eab500e8bc1b795fc9e7cdfa439`). Distinguishes `VALID` (`256`), `VALID_VACUOUS` (`512`, unsatisfiable premises), `INVALID` (`1..255`, exact countermodel bitmask), and `MALFORMED` (`768`).
2. **4-Atom (16-Row) Coding-Guard Engine (`logic_pattern_receipt_4`)**: Composed from two proved 8-bit halves (`lo + 256*hi`) covering all `65,536 x 65,536 = 4,294,967,296` input pairs over 4 boolean code flags (e.g. `in_bounds, non_null, authed, locked`).
3. **Unified Coding-Obligation Verifiers (`extern "C"` APIs proved inside the same unconditional verdict binary):**
   - `verify_guard_entailment(guard_mask, obligation_mask)` — proves caller precondition guards deductively entail callee safety obligations (catching *Affirming-the-Consequent* guard bugs with exact failing state rows).
   - `verify_branch_refactor_equiv(old_cond, new_cond)` — proves conditional refactors (e.g. De Morgan `!(A && B) <=> (!A || !B)`) are bit-identical across all 16 boolean states and emits exact countermodels on buggy refactors.
   - `verify_auth_fail_closed(admit_mask, authorized_mask)` — proves fail-closed access control with zero unauthorized bypass states.
   - `unified_formal_vs_informal_verdict(p, c, heuristic_score)` — packs formal deductive receipts (`0..768`) with heuristic fallacy scores (`0..100`) and formally proves **strict separation of concerns**: heuristic rhetorical scores can never flip or alter a formal deductive verdict.

## Formal Proofs, Negative Mutants & 4-Way Bit Parity (`web/assets/logic_patterns_rattle_receipt.json`)
- **Unconditional Formal Verdict:** `rattle theorem` (`rc=0`), `rattle typing` (`rc=0`), `rattle verdict` native ELF (`unified_verdict.elf`, `rc=0`, zero `--unproved`, executed `rc=0`).
- **5/5 Negative Soundness Mutants Rejected (`rc=1` on exact violated AnTT goals):**
  1. `mut1_bad_bit.rt` — flipped countermodel bit `(1-p)*c` -> rejected at `bad_bit::exact`
  2. `mut2_malformed_bypass.rt` — malformed `>255` returned `512` -> rejected at `logic_pattern_receipt::malformed_p`
  3. `mut3_valid_status_zero.rt` — valid status returned `0` -> rejected at `classify_bounded::valid`
  4. `mut4_auth_fail_open.rt` — 4-atom `counter_mask_4` dropped high byte -> rejected at `counter_mask_4::hi_rows`
  5. `mut5_heuristic_corrupts_formal.rt` — heuristic score `>= 50` flipped formal receipt -> rejected at `unified_formal_vs_informal_verdict::malformed_p_invariant`
- **4-Way Exhaustive Bit Parity (`Pure Rattle -O3 --no-fallback` == `C11 -Werror` == `Python` == `Browser/Node.js`):**
  - `65,536 / 65,536` 3-atom pairs (`0` mismatches), exact digest `d56646f2fa08414494e5af8b3eff00d0522d5eab500e8bc1b795fc9e7cdfa439`
  - `40,048 / 40,048` 4-atom coding-obligation checks (`0` mismatches)
  - `245 / 245` formal-vs-informal separation checks (`0` mismatches)
  - Native throughput: Pure Rattle `-O3 --no-fallback` completed all `65,536` calls in `139.66 ms` (`2.13 us`/call via Python ctypes), faster than GCC C11 `-O3 -Werror` (`174.78 ms`).

## Honest Scope Limits
- Formal Rattle proofs cover the propositional 3-atom/4-atom truth-table contracts, coding-obligation verifiers, and formal-vs-informal separation inside `rattle/logic_patterns_unified.rt`, not natural-language prose interpretation, empirical truth of premises, browser JS formula parsing, or the host OS/toolchain.
- The callable FFI shared library (`scagi_logic_patterns_engine.rt`) uses Rattle's library compilation pipeline (`-O3 --no-fallback`) and is verified bit-for-bit against the reference across all `65,536 + 40,048 + 245` test cases.
