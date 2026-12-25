# Self-Calibrating Bottleneck Classifier & Candidate Selector (Pure Rattle)

Formally proved, integer-only pure-Rattle (`#![dialect(Rattle)]`, `#[total]`) implementation of:

1. **Bottleneck phase classifier** (`classify_bottleneck`, `dominant_phase_us`, `is_storage_bottleneck`, `bottleneck_share_bps`)
   - Exact integer classification into `COMPUTE_BOUND (1)`, `MEMORY_BW_BOUND (2)`, or `STORAGE_BOUND (3)`.
   - Exhaustive, overflow-free, deterministic tie-breaking (`STORAGE_BOUND > MEMORY_BW_BOUND > COMPUTE_BOUND`).
2. **Correctness- and dynamic-budget-gated candidate selector** (`dynamic_ram_budget_kib`, `dynamic_vram_budget_kib`, `candidate_admit`, `select_pair_id`, `select_pair_us`, `select_best_of_4_id`, `select_best_of_4_us`)
   - Dynamic host-RAM budget (`total_ram_kib - os_reserve_kib`, never a hardcoded 8 GiB cap) and dynamic VRAM budget (`total_vram_kib - safety_reserve_kib`).
   - Rejects any candidate with `correct == 0`, `peak_ram_kib > ram_budget_kib`, or `peak_vram_kib > vram_budget_kib`.
   - Selects the strictly fastest surviving candidate and falls back deterministically to `NO_VALID_CANDIDATE (0)` when none pass.
3. **Self-calibrating drift / recalibration trigger** (`abs_diff_u64`, `within_tolerance_bps`, `hw_fingerprint_changed`, `workload_shape_drifted`, `cached_winner_valid`, `needs_recalibration`, `self_calibrating_step`)
   - Keeps the cached winner when hardware fingerprint and workload shape are unchanged and the winner remains valid and within budget.
   - Forces recalibration when RAM/VRAM/disk fingerprint changes, workload shape drifts beyond cross-multiplied basis-point tolerance, or the cached winner is invalid/over-budget.

## Verification

- **Native proof & typing:** `python3 prove.py` (`rattle theorem` `RC=0`, `rattle typing` `RC=0`).
- **Functions / ensures / witnesses:** 23 `#[total]` public functions, 23 `ensures` blocks, 5 proved workload witnesses.
- **Negative mutants:** 6/6 rejected (`RC=1`):
  - `select_incorrect_faster_candidate`
  - `select_over_budget_ram_candidate`
  - `select_over_budget_vram_candidate`
  - `skip_recal_on_hw_fingerprint_change`
  - `drop_storage_bound_branch`
  - `hardcode_8gib_ram_cap`
- **CPU binary:** `./build.sh && ./out/self-calibrating-selector` (`RC=0`).

See `out/proof_receipt.json` for SHA-256 receipts.
