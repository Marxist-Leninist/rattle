# Rattle Fixed-Point Q16 Gaussian Attention Normalization Loop & Matched Benchmark

Completes the native normalization loop, weighted value mixing, Rattle-proved Q48 reciprocal-multiply optimization, and matched CPU speed/accuracy benchmark building on the verified Q16 exponential lookup table (`exp-q16-table.u32le`, SHA-256 `80454d9704a7f53747d3e255d4dfd0883ccf9039d1572ed2eecbd059294f9f6d`).

## 1. Formal Verification Scope (`policy.rt`)

All **14 `#[total]` functions** in the unified `policy.rt` crate pass both `rattle theorem` (6.60 s) and `rattle typing` (2.29 s) under `Lib.antt`:

- **Q16 exponential lookup (4 functions):** `clamp_index`, `lookup_indices`, `lerp_q16_arith`, `rounding_bracket`
- **Exact-division row normalization & deficit bound (6 functions):** `shift_distance`, `weight_acc_step`, `anchor_denom_check`, `norm_weight_q16`, `norm_remainder_step`, `norm_deficit_div` (proving `z ∈ [65536, 12582912]`, `q_i ≤ 65536`, total floor deficit `< n ≤ 191`, i.e., `≤ 0.291443%` for `n ≤ 192`, and no `u64` overflow)
- **Reciprocal-Q48 division-free inner loop (2 functions):** `recip_q48` (`inv_z = floor(2^48 / z) ∈ [22369621, 2^32]`) and `norm_weight_recip` (`(w * inv_z) / 2^32 ≤ 65536`, replacing `n` per-element 64-bit hardware divisions with 1 division per row + multiply-shift)
- **Weighted value accumulation (2 functions):** `value_mix_acc` (`≤ 8589934592` overflow-free in `u64`) and `value_mix_finalize` (convex output `≤ 131072`)

### Negative Mutant Controls (`mutants/`, 6/6 rejected by `rattle theorem`)
1. `bad_weight_acc_overflow.rt` (`count < 193` vs `12582912` cap) — rejected
2. `bad_norm_weight_unbounded.rt` (missing `w ≤ z` guard) — rejected
3. `bad_deficit_div_off_by_one.rt` (`deficit + 1 < n` off-by-one) — rejected
4. `bad_anchor_denom_zero.rt` (missing `65536 ≤ z` anchor floor) — rejected
5. `bad_value_mix_acc_overflow.rt` (`val ≤ 131073` overflow mutant) — rejected
6. `bad_recip_q48_overflow.rt` (`1 ≤ z` allowing `inv_z > 2^32`) — rejected

## 2. Accuracy & Negative-Input Verification

- **Exact-division native worker (`main.rt`):**
  - 2,249 rows / 219,862 weights (all widths `1..192` + edge cases: tied minima, `u64::MAX` tail saturation, large base offsets): **100% bit-exact** against Python integer reference; max deficit `85/65536` (`0.1297%`), max L1 vs FP64 `0.001297`, max single-weight error `7.09e-5`.
  - Full Gaussian kernel regression (`Mode 2`, 256 rows × `val_dim = 64` = 16,384 outputs): **100% bit-exact**; max relative output error vs FP64 `0.000742` (`0.074%`).
  - **8/8** malformed inputs (corrupted table byte, invalid mode, `n=0`, `n=193`, trailing bytes, `val > 131072`) rejected with exit code `2` and empty stdout.
- **Reciprocal-Q48 native worker (`main_fast.rt`):**
  - 2,048 rows / 193,536 weights: `193,535 / 193,536` weights bit-identical to exact floor division; `1` weight differs by `-1` Q16 ULP; max deficit `70/65536` (`0.107%`), never overshoots `65536`; max L1 vs FP64 `0.001075`.

## 3. Matched Speed Benchmark (CPU Single-Thread, Delta-Timed, 5 Trials)

Host: Intel Xeon Skylake @ 2.0 GHz, GCC 13.3.0 `-O3` (`-lm`), Rattle compiler (`--no-debug-assertions`). All Q16 implementations match 64-bit checksums bit-for-bit on every workload. Both `bench_fp32_contig.c` and `main_fast.rt` use contiguous `i`-outer, `j`-inner value accumulation.

| Workload | Rattle Q16 exact-div | Rattle Q16 recip-Q48 | GCC `-O3` Q16 recip-Q48 | GCC `-O3` FP32 `expf` | Rattle-recip / FP32 | GCC-recip / FP32 |
|---|---:|---:|---:|---:|---:|---:|
| `norm_only_n16` | 28.62 Melem/s | **71.93 Melem/s** | 129.47 Melem/s | 51.14 Melem/s | **1.41×** | **2.53×** |
| `norm_only_n64` | 28.52 Melem/s | **78.32 Melem/s** | 131.40 Melem/s | 61.48 Melem/s | **1.27×** | **2.14×** |
| `norm_only_n128` | 29.34 Melem/s | **79.91 Melem/s** | 128.47 Melem/s | 59.27 Melem/s | **1.35×** | **2.17×** |
| `norm_only_n192` | 23.73 Melem/s | **69.33 Melem/s** | 93.14 Melem/s | 49.85 Melem/s | **1.39×** | **1.87×** |
| `gauss_attn_n64_d64` | 1.79 Melem/s | **4.75 Melem/s** | 16.11 Melem/s | 15.39 Melem/s | 0.31× | **1.05×** |
| `gauss_attn_n192_d64` | 2.55 Melem/s | **3.87 Melem/s** | 13.59 Melem/s | 13.15 Melem/s | 0.29× | **1.03×** |

### Key Findings & Boundaries
- **Normalization win:** Replacing per-element 64-bit division with Rattle-proved `recip_q48` + `norm_weight_recip` sped up the Rattle native kernel **2.5×–2.9×**, making the **Rattle-compiled binary itself 1.27×–1.41× faster than GCC `-O3` FP32 `expf`** across `n = 16..192`.
- **Dense value-mix gap:** On `D = 64` value mixing, GCC `-O3` auto-vectorizes the inner `j = 0..63` loop (where C Q16 recip still edges FP32 at `1.03×–1.05×`), while Rattle's scalar backend runs at `0.29×–0.31×` of vectorized FP32 — isolating SIMD codegen for the value-mix loop as the concrete next optimization target.
- **Proof boundary:** `policy.rt` functions are formally proved (`theorem` + `typing`), while the `main.rt` / `main_fast.rt` I/O & loop drivers are compiled with `--unproved` and verified empirically against FP64 and exact integer references.
