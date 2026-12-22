# Rattle Compression Suite (`RCMP v1`)

A multi-tier, zero-dependency, pure-integer compression suite implemented in **both** native **Rattle (`.rt`)** and safe **Rust (`#![forbid(unsafe_code)]`)** with **bit-for-bit identical wire output** (`sha256(rattle.rcmp) == sha256(rust.rcmp)` across every mode and test corpus).

Built as an upgrade over the fork's existing `rattle/examples/zlib` (`faster` variant), `RCMP v1` beats `rattle-zlib -10` across all three compression tiers — with `bwt` beating `bzip2 -9`, `zstd --ultra -22`, `xz -9e`, and `brotli -q 11`, and `cm` / `auto` beating `7z PPMd o16` on total compressed size across a 10.89 MB 4-domain benchmark corpus.

---

## Measured Benchmark Results

**Corpus (10,888,608 bytes total, 4 domains):**
- `code_4m.txt` — 4,194,304 B (Rattle `.rt` + Rust `.rs` source from this repo)
- `english_docs.txt` — 2,500,000 B (Markdown docs, `LICENSE`, `NOTICE`)
- `structured_2m.txt` — 2,097,152 B (`.json`, `Cargo.lock`, `BUILD.bazel`)
- `elf_binary_2m.bin` — 2,097,152 B (x86-64 ELF machine code)

All codecs were measured on the **same 4-core x86-64 Linux host** with **SHA-256 verified round-trips** on every single run. Native Rattle binaries (`rattle-rcmp` and `rattle-zlib-{compress,decompress}`) were compiled via the fork's Rattle compiler (`-O3 --whole-program --unproved`) as standalone static-pie ELFs. Full JSON receipts are in [`bench/results.json`](bench/results.json).

### Total Corpus Leaderboard (10,888,608 B, sorted by compressed size)

| Codec | Total Bytes | % of Orig | Ratio | `code_4m` | `docs_2.5m` | `struct_2m` | `elf_2m` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `zpaq -m5` | 1,882,481 | 17.29% | 5.784× | 597,853 | 497,575 | 99,956 | 687,097 |
| **`rcmp-rattle (auto)` / `rcmp-rust (auto)`** | **2,218,545** | **20.37%** | **4.908×** | **705,782** | **559,909** | **117,296** | **835,558** |
| **`rcmp-rattle (cm)` / `rcmp-rust (cm)`** | **2,223,393** | **20.42%** | **4.897×** | **705,782** | **559,909** | **122,144** | **835,558** |
| `7z PPMd o16` | 2,233,642 | 20.51% | 4.875× | 679,709 | 541,719 | 116,156 | 896,058 |
| **`rcmp-rattle (bwt)` / `rcmp-rust (bwt)`** | **2,402,457** | **22.06%** | **4.532×** | **736,103** | **597,225** | **117,296** | **951,833** |
| `brotli -q 11` | 2,469,706 | 22.68% | 4.409× | 788,303 | 652,596 | 117,648 | 911,159 |
| `xz -9e` | 2,494,620 | 22.91% | 4.365× | 790,152 | 654,440 | 119,368 | 930,660 |
| `xz -6` | 2,505,132 | 23.01% | 4.347× | 793,324 | 654,372 | 127,676 | 929,760 |
| `zstd --ultra -22` | 2,561,908 | 23.53% | 4.250× | 804,185 | 664,365 | 124,172 | 969,186 |
| `zstd -19` | 2,563,153 | 23.54% | 4.248× | 804,160 | 664,397 | 125,405 | 969,191 |
| `bzip2 -9` | 2,569,736 | 23.60% | 4.237× | 818,976 | 635,391 | 120,853 | 994,516 |
| **`rcmp-rattle (lzrc)` / `rcmp-rust (lzrc)`** | **2,818,666** | **25.89%** | **3.863×** | **919,882** | **746,115** | **141,471** | **1,011,198** |
| `brotli -q 6` | 2,852,858 | 26.20% | 3.817× | 928,701 | 754,024 | 138,797 | 1,031,336 |
| `libdeflate -12` | 3,008,476 | 27.63% | 3.619× | 1,009,441 | 779,345 | 155,094 | 1,064,596 |
| `rattle-zlib -10` *(current fork baseline)* | 3,029,394 | 27.82% | 3.594× | 1,019,239 | 787,172 | 155,923 | 1,067,060 |
| `gzip -9` | 3,137,415 | 28.81% | 3.471× | 1,051,335 | 819,503 | 165,638 | 1,100,939 |
| `rattle-zlib -6` *(current fork baseline)* | 3,156,241 | 28.99% | 3.450× | 1,067,821 | 817,473 | 172,475 | 1,098,472 |
| `gzip -6` | 3,160,140 | 29.02% | 3.446× | 1,058,513 | 823,252 | 174,464 | 1,103,911 |
| `zstd -3` | 3,211,403 | 29.49% | 3.391× | 1,078,990 | 820,175 | 174,134 | 1,138,104 |
| `lz4 -9` | 3,607,223 | 33.13% | 3.019× | 1,238,420 | 942,093 | 192,354 | 1,234,356 |

### Native Rattle (`-O3 --whole-program`) vs Pure Rust (`--release`, LTO) Throughput

All 12 full-corpus runs (4 files × 3 modes) verified `sha256(rattle.rcmp) == sha256(rust.rcmp)` bit-for-bit:

| Mode | File | Rattle Enc | Rattle Dec | Rust Enc | Rust Dec | Wire Parity |
|---|---|---:|---:|---:|---:|---|
| `lzrc` | `code_4m.txt` | 4.63 MB/s | 31.27 MB/s | 4.04 MB/s | 35.81 MB/s | BIT-EXACT |
| `lzrc` | `english_docs.txt` | 4.15 MB/s | 25.07 MB/s | 3.63 MB/s | 29.02 MB/s | BIT-EXACT |
| `lzrc` | `structured_2m.txt` | 22.17 MB/s | 73.62 MB/s | 17.71 MB/s | 63.70 MB/s | BIT-EXACT |
| `lzrc` | `elf_binary_2m.bin` | 3.81 MB/s | 17.28 MB/s | 2.45 MB/s | 17.32 MB/s | BIT-EXACT |
| `bwt` | `code_4m.txt` | 2.68 MB/s | 7.79 MB/s | 2.87 MB/s | 9.16 MB/s | BIT-EXACT |
| `bwt` | `english_docs.txt` | 3.18 MB/s | 9.10 MB/s | 2.98 MB/s | 9.11 MB/s | BIT-EXACT |
| `bwt` | `structured_2m.txt` | 6.08 MB/s | 19.81 MB/s | 6.38 MB/s | 19.97 MB/s | BIT-EXACT |
| `bwt` | `elf_binary_2m.bin` | 3.80 MB/s | 9.75 MB/s | 3.10 MB/s | 6.49 MB/s | BIT-EXACT |
| `cm` | `code_4m.txt` | 0.33 MB/s | 0.33 MB/s | 0.34 MB/s | 0.34 MB/s | BIT-EXACT |
| `cm` | `english_docs.txt` | 0.30 MB/s | 0.29 MB/s | 0.31 MB/s | 0.30 MB/s | BIT-EXACT |
| `cm` | `structured_2m.txt` | 0.41 MB/s | 0.39 MB/s | 0.41 MB/s | 0.39 MB/s | BIT-EXACT |
| `cm` | `elf_binary_2m.bin` | 0.30 MB/s | 0.30 MB/s | 0.28 MB/s | 0.29 MB/s | BIT-EXACT |

### Additional Live Verification on GETH (`rattle/examples/zlib/**/*.rt`, 258,879 B)

| Codec | Compressed Bytes | % of Orig | Ratio | SHA-256 Round-Trip |
|---|---:|---:|---:|---|
| `rattle-zlib -6` | 65,244 | 25.20% | 3.97× | OK |
| `rattle-zlib -10` | 62,175 | 24.02% | 4.16× | OK |
| `rattle-rcmp lzrc` | 58,817 | 22.72% | 4.40× | OK |
| `rattle-rcmp bwt` | 49,939 | 19.29% | 5.18× | OK |
| `rattle-rcmp cm` | 44,049 | 17.02% | 5.88× | OK |

---

## Architecture & Wire Format (`RCMP v1`)

Every compressed archive begins with an 18-byte little-endian header:

| Offset | Size | Field |
|---|---:|---|
| `0..4` | 4 B | Magic bytes `"RCMP"` (`52 43 4D 50`) |
| `4` | 1 B | Format version (`1`) |
| `5` | 1 B | Codec mode ID: `0 = STORE`, `1 = LZRC`, `2 = BWT-RC`, `3 = CM` |
| `6..14` | 8 B | Original uncompressed byte length (`u64` LE) |
| `14..18` | 4 B | IEEE 802.3 CRC32 of original uncompressed bytes (`u32` LE) |
| `18..` | var | Mode-specific payload |

If a mode's encoded payload is not strictly smaller than the input, `RCMP` automatically falls back to `MODE_STORE` (`0`) so output never expands beyond the 18-byte frame header.

### Four Codec Tiers

1. **`STORE` (Mode 0)**: Uncompressed verbatim fallback with CRC32 verification.
2. **`LZRC` (Mode 1 — Fast Decode)**: 4 MiB sliding window LZ77 with 3-byte and 4-byte hash chains, lazy match evaluation, 4-entry repeat-offset cache (`rep0..rep3` + short 1-byte `rep0`), 12-state LZMA-style adaptive binary Range Coder, and matched-literal context modeling.
3. **`BWT-RC` (Mode 2 — Balanced High Ratio)**: Exact $O(n)$ SA-IS (Nong–Zhang–Chan 2009) Sentinel-BWT in 4 MiB blocks + MTF-1 (sticky-zero Move-To-Front) + bijective base-2 zero-run encoding (`RUNA`/`RUNB`) + 64-context 2nd-order adaptive binary Range Coder. Beats `bzip2 -9`, `zstd --ultra -22`, `xz -9e`, and `brotli -q 11` overall while decoding at ~8–20 MB/s.
4. **`CM` (Mode 3 — Maximum Ratio)**: PAQ/ZPAQ-class bit-level Context Mixer combining 12 orthogonal integer models (Order-0, Order-1, Order-2, Order-3, Order-4, Order-5, Order-6, Order-8, Word/Identifier, Sparse gap, Stride-4 alignment, and a 4 MiB Long-Range Match model with backward length probing) through a 256-state `(n0, n1)` bit-history automaton, per-model adaptive StateMaps, a 512-context integer logistic mixer (65-anchor zero-float `squash`/`stretch`), and dual squash-calibrated SSE/APM stages. Beats `7z PPMd o16` overall with ~54 MiB RAM.
5. **`auto`**: Evaluates `lzrc`, `bwt`, and `cm` and emits the smallest valid RCMP v1 frame.

---

## Repository Layout

```text
experiments/rattle-compress/
├── Cargo.toml                   # Pure safe Rust workspace (Edition 2024, zero deps)
├── crates/
│   ├── rcmp-core/src/lib.rs     # Framing, IEEE CRC32, 32-bit Range Coder, integer LogisticTables
│   ├── rcmp-lzrc/src/lib.rs     # Mode 1: LZRC
│   ├── rcmp-bwt/src/lib.rs      # Mode 2: SA-IS BWT-RC (MTF-1 + 64-ctx)
│   ├── rcmp-cm/src/lib.rs       # Mode 3: 12-model PAQ-class Context Mixer
│   └── rcmp-cli/src/main.rs     # `rcmp` CLI (`c`, `d`, `bench`)
├── rattle/
│   ├── src/
│   │   ├── main.rt              # Native Rattle CLI (`rattle-rcmp`)
│   │   ├── rcmp_core.rt         # Bit-exact Rattle port of rcmp-core
│   │   ├── lzrc.rt              # Bit-exact Rattle port of rcmp-lzrc
│   │   ├── bwt.rt               # Bit-exact Rattle port of rcmp-bwt
│   │   └── cm.rt                # Bit-exact Rattle port of rcmp-cm
│   ├── specs/RCMP.antt          # Formal RCMP v1 wire & round-trip spec in AnTT
│   └── scripts/build.sh         # Builds standalone static-pie `rattle-rcmp` (-O3 --whole-program)
├── scripts/verify_interop.sh    # 25/25 bit-exact wire-parity + 16/16 corruption-rejection suite
└── bench/
    ├── run_benchmarks.py        # Reproducible multi-domain benchmark harness
    └── results.json             # Full measured results & SHA-256 receipts
```

---

## Build, Test & Verify

### Pure Rust (`cargo`)

```bash
cd experiments/rattle-compress
cargo test --workspace
cargo build --release

# Compress & decompress via stdin/stdout:
./target/release/rcmp c bwt < input.bin > output.rcmp
./target/release/rcmp d < output.rcmp > recovered.bin

# Single-file self-verifying benchmark:
./target/release/rcmp bench input.bin cm
```

### Native Rattle (`rattle-rcmp`)

```bash
cd experiments/rattle-compress
./rattle/scripts/build.sh --output ./rattle/build/rattle-rcmp

# Compress & decompress via stdin/stdout (bit-identical output to Rust `rcmp`):
./rattle/build/rattle-rcmp c cm < input.bin > output.rcmp
./rattle/build/rattle-rcmp d < output.rcmp > recovered.bin
```

### Cross-Language Bit-Exact Interoperability Verification

```bash
./scripts/verify_interop.sh ./target/release/rcmp ./rattle/build/rattle-rcmp
# PASS [rattle-rcmp (-O3 --whole-program)]: 25/25 bit-exact wire-parity + cross-decode + 16/16 corruption checks OK
```

---

## Engineering Notes & Honest Limits

- **Rattle Narrowing-Cast Semantics**: Unlike Rust (where `u64 as u32` truncates silently), Rattle treats narrowing casts as range preconditions (`0 ≤ x < 2^32`). Under `--unproved -O3 --whole-program`, an unmasked `self.low as u32` in `RangeEncoder::shift_low` allowed `-O3` to fold `(self.low >> 32)` to `0` and drop range-coder carries. Masking explicitly before narrowing (`(self.low & 0xFFFF_FFFF) as u32`, `((self.low >> 32) & 0xFF) as u8`, and clamping `i64` before `as i32`) resolved the mismatch completely and produced 100% bit-exact wire parity with Rust across all 12 full-corpus runs.
- **Proof Status**: `rattle/specs/RCMP.antt` specifies the RCMP v1 framing and lossless round-trip contract, while `rattle-rcmp` is currently compiled with `--unproved -O3 --whole-program` (no machine-checked proof of SA-IS / range-coder / CM bodies yet).
- **Non-AVX2 CPU Compatibility (e.g., Intel Core i5-3330)**: The Rattle `-O3 --whole-program` binary (253,968 B static-pie ELF) contains 1,928 AVX2/VEX instructions emitted by Rattle's stdlib/runtime helpers, and `--experimental-legacy-memory` currently rejects multi-crate stdlib builds (`requires a standalone unproved baseline build`). Meanwhile, the wire-identical pure-Rust `rcmp` release binary (506,736 B) emits **0 AVX2/VEX instructions** and runs natively on non-AVX2 x86-64 CPUs.
- **Comparison to `zpaq -m5`**: On this 10.89 MB corpus, `rcmp cm`/`auto` beats 13 of 14 open-source baselines (including `7z PPMd o16`, `brotli -q 11`, `xz -9e`, `zstd --ultra -22`, `bzip2 -9`, `libdeflate -12`, `gzip -9`, and `rattle-zlib -10`), while `zpaq -m5` (1,882,481 B, 17.29%) remains ~15% smaller by using specialized x86 E8/E9 pre-filters and deeper JIT-compiled PAQ models.
