# Rattle Compression Suite (`examples/compress`)

Pure, zero-`unsafe` (`#![forbid(unsafe_code)]`) high-ratio compression crates written in the **Rattle Rust dialect** that compile identically under both the **Rattle compiler** (`.rt` entrypoints) and **standard Rust / Cargo** (`.rs` entrypoints) with **zero external dependencies**.

Compared against the monorepo's existing `examples/zlib` (DEFLATE, RFC 1950/1951) and top open-source compressors (`zlib-9`, `zstd-19`, `bzip2-9`, `xz-9` / LZMA2, `brotli-11`), `examples/compress` reduces total compressed size on a 4-genre 2.09 MB benchmark corpus by **19.9% vs `examples/zlib-10`**, **6.1% vs `xz-9`**, and **3.9% vs `brotli-11`**.

## Crates

| Crate | Path | Format | Highlights |
|---|---|---|---|
| `rattle_lzma` | `examples/compress/lzma` | Standard `.lzma` (`FORMAT_ALONE`) | Bit-for-bit interoperable both ways with `/usr/bin/xz --format=lzma`; 12-state Markov model, 2/3/4-byte hash match finder (up to 16 MiB dictionary), 4-slot rep-distance cache, lazy lookahead (levels 3–5), and forward dynamic-programming optimal parser (levels 6–9). |
| `rattle_ppm` | `examples/compress/ppm` | `RTPM` v1 (20-byte header + IEEE CRC-32) | Order-2..8 Prediction by Partial Matching with bounded flat-arena memory (`4..=64` MiB, deterministic restart), inline single-symbol contexts + 256-column binary SEE, Pitman-Yor half-count discounting, empirical multi-symbol SEE, full 256-bit symbol exclusion, and update exclusion. |
| `rattle_compress` | `examples/compress/cli` | `rattle-compress` CLI | Unified `encode` (`--codec auto\|lzma\|ppm`), `decode` (auto-detects `RTPM` vs `.lzma`), `bench`, and `selftest` subcommands. `--codec auto` routes UTF-8/ASCII text/code/JSON to PPM and binary/ELF streams to LZMA. |

## Verification & Proof Status

- **Verified (empirical + unit tests):**
  - `#![forbid(unsafe_code)]` across all three crates; zero external crate dependencies.
  - Compiles with **zero warnings** under `cargo test --workspace --release` (`rustc`) and compiles cleanly under `/opt/sg-private/rattle-toolchain-20261219/compiler build --unproved -O3 --whole-program` (1.00 s build, 312 KB binary).
  - Bit-exact round-trip verified across edge cases (empty, 1-byte, repeated runs, PRNG, arena restart, corrupt/truncated stream rejection) and all 4 corpus files (`science_abstracts.txt`, `rattle_source.rt`, `records.jsonl`, `binary_elf.bin`).
  - Bidirectional interoperability verified with `/usr/bin/xz --format=lzma`: `xz -d --format=lzma` decodes every `rattle_lzma` output bit-identically, and `rattle_lzma::decompress` decodes `xz --format=lzma` outputs (including unknown-size EOS streams).
- **Not formally proved yet:**
  - The Rattle build uses `--unproved` (`rattle build --unproved -O3 --whole-program`); AnTT theorem proofs (`specs/` and `proofs/`) have not yet been written for `rattle_lzma` or `rattle_ppm`.

## Quick Start

### Standard Rust (Cargo)

```bash
cd examples/compress
cargo test --workspace --release
cargo build --release --bin rattle-compress

# Encode / decode (auto selects PPM for text/code/JSON, LZMA for binary)
./target/release/rattle-compress encode --codec auto --level 9 --order 6 input.txt output.rtz
./target/release/rattle-compress decode output.rtz restored.txt

# Standard .lzma interoperable with xz --format=lzma
./target/release/rattle-compress encode --codec lzma --level 6 input.bin output.lzma
xz -d --format=lzma -c output.lzma > restored.bin

# Self-test & benchmark
./target/release/rattle-compress selftest
./target/release/rattle-compress bench file1 file2
```

### Rattle Compiler

```bash
RATTLE_ROOT=/path/to/rattle \
RATTLE_COMPILER=/path/to/rattle/build/rattle \
  ./examples/compress/scripts/build_rattle.sh

./examples/compress/build/rattle-compress selftest
```

If you already have a cached Rattle stdlib directory containing `core.rti..std.rti`, pass `RATTLE_STD_DIR=/path/to/std` to skip rebuilding stdlib.

## Summary Benchmark Results (2.09 MB Multi-Genre Corpus)

Full per-file byte counts, corpus SHA-256 hashes, and Rattle vs `rustc` codegen numbers are in [`BENCHMARKS.md`](./BENCHMARKS.md).

| Codec | Sci (bpb) | Code (bpb) | JSON (bpb) | ELF (bpb) | Total Bytes | Ratio | Avg bpb |
|---|---:|---:|---:|---:|---:|---:|---:|
| `zlib-9` (DEFLATE max) | 2.753 | 1.967 | 2.621 | 3.263 | 702,259 | 2.983× | 2.682 |
| `fork_zlib-10` (existing `examples/zlib`) | 2.651 | 1.899 | 2.533 | 3.140 | 677,057 | 3.094× | 2.585 |
| `zstd-19` | 2.370 | 1.678 | 2.238 | 2.796 | 601,487 | 3.483× | 2.297 |
| `bzip2-9` | 2.207 | 1.557 | 2.063 | 3.087 | 590,227 | 3.549× | 2.254 |
| `rattle_lzma-9` (Rattle-compiled `.lzma`) | 2.309 | 1.654 | 2.176 | 2.631 | 580,573 | 3.609× | 2.217 |
| `xz-9` (LZMA2 extreme) | 2.304 | 1.645 | 2.172 | 2.601 | 577,504 | 3.628× | 2.205 |
| `brotli-11` | 2.202 | 1.610 | 2.061 | 2.661 | 564,413 | 3.712× | 2.155 |
| `rattle_ppm-o7` (Rattle-compiled PPM) | 2.077 | **1.544** | 1.948 | 2.956 | 563,563 | 3.717× | 2.152 |
| **`rattle_auto` (L9+O6, Rattle-compiled)** | **2.066** | 1.578 | **1.942** | 2.631 | 542,748 | **3.860×** | **2.073** |
| **`rattle_auto` (L9+O7, Rattle-compiled)** | 2.077 | **1.544** | 1.948 | 2.631 | **542,076** | **3.865×** | **2.070** |
