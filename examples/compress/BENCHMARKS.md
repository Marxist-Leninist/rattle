# Benchmark Report: `examples/compress` vs Fork `examples/zlib` & Open-Source Compressors

- **Date:** 2026-12-22 UTC
- **Host:** Linux x86-64 (16-core host, single-threaded runs)
- **Rattle compiler:** `/opt/sg-private/rattle-toolchain-20261219/compiler` (`build --unproved -O3 --whole-program`, 1.00 s build, 191 MB peak RSS, 312,360-byte binary)
- **Cargo/rustc:** `cargo build --release` (`opt-level = 3`, `lto = true`, `codegen-units = 1`, 13.06 s build)
- **Integrity:** Every single row below passed bit-exact round-trip verification (`decompressed == original`); all `rattle_lzma` outputs also passed bidirectional interoperability checks with `/usr/bin/xz --format=lzma`.

## Benchmark Corpus (2,095,006 bytes total)

| File | Genre | Raw Bytes | SHA-256 |
|---|---|---:|---|
| `science_abstracts.txt` | Scientific English prose / abstracts | 533,342 | `91f1293b7cea5dc511e051805bf0990c5e8ca65092ed56dfa2c28d0425770a26` |
| `rattle_source.rt` | Concatenated Rattle `.rt` source code | 432,504 | `b65e8e1d5d80d0dc0d2ad6818f5600d49c0053da6a91b335b58d739be23f46c5` |
| `records.jsonl` | Structured JSONL records | 600,000 | `2961686f3a3c40eff92a61dd4f0abddfaa5fd09b1afd0312929b0e8e807eb3c2` |
| `binary_elf.bin` | Compiled x86-64 ELF binary | 529,160 | `f7f772b9082e9263a4eb3b3698909da17c981fca947e99fa3be2dc31584e9d0d` |
| **Total** | **4 genres** | **2,095,006** | — |

## Full Head-to-Head Comparison (Compressed Bytes & Bits per Byte)

| Codec | Sci (B / bpb) | Code (B / bpb) | JSON (B / bpb) | ELF (B / bpb) | Total Bytes | Ratio | Avg bpb | Comp MB/s | Dec MB/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `zstd-3` | 181,758 / 2.726 | 111,890 / 2.070 | 192,691 / 2.569 | 218,626 / 3.305 | 704,965 | 2.972× | 2.692 | 76.5 | 364.7 |
| `zlib-6` (DEFLATE) | 183,720 / 2.756 | 107,148 / 1.982 | 197,074 / 2.628 | 216,680 / 3.276 | 704,622 | 2.973× | 2.691 | 9.7 | 83.2 |
| `zlib-9` (DEFLATE max) | 183,510 / 2.753 | 106,353 / 1.967 | 196,559 / 2.621 | 215,837 / 3.263 | 702,259 | 2.983× | 2.682 | 7.0 | 149.8 |
| `fork_zlib-6` (`examples/zlib`) | 181,603 / 2.724 | 107,838 / 1.995 | 194,750 / 2.597 | 213,140 / 3.222 | 697,331 | 3.004× | 2.663 | 30.5 | 82.5 |
| `fork_zlib-9` (`examples/zlib`) | 177,189 / 2.658 | 103,270 / 1.910 | 190,337 / 2.538 | 208,037 / 3.145 | 678,833 | 3.086× | 2.592 | 15.2 | 96.5 |
| `fork_zlib-10` (`examples/zlib` max) | 176,736 / 2.651 | 102,681 / 1.899 | 189,942 / 2.533 | 207,698 / 3.140 | 677,057 | 3.094× | 2.585 | 13.6 | 77.6 |
| `brotli-6` | 167,947 / 2.519 | 97,985 / 1.812 | 178,268 / 2.377 | 194,320 / 2.938 | 638,520 | 3.281× | 2.438 | 10.9 | 177.2 |
| `zstd-19` | 158,014 / 2.370 | 90,695 / 1.678 | 167,818 / 2.238 | 184,960 / 2.796 | 601,487 | 3.483× | 2.297 | 1.5 | 358.6 |
| `bzip2-9` | 147,138 / 2.207 | 84,150 / 1.557 | 154,748 / 2.063 | 204,191 / 3.087 | 590,227 | 3.549× | 2.254 | 7.5 | 15.5 |
| `rattle_lzma-6` (Rattle) | 154,974 / 2.325 | 90,335 / 1.671 | 164,381 / 2.192 | 174,331 / 2.636 | 584,021 | 3.587× | 2.230 | 0.53 | 35.18 |
| `rattle_lzma-9` (Rattle) | 153,910 / 2.309 | 89,438 / 1.654 | 163,191 / 2.176 | 174,034 / 2.631 | 580,573 | 3.609× | 2.217 | 0.37 | 30.88 |
| `lzma-6` (`xz --format=lzma`) | 153,444 / 2.302 | 88,911 / 1.645 | 163,434 / 2.179 | **171,973 / 2.600** | 577,762 | 3.626× | 2.206 | 1.6 | 35.9 |
| `xz-9` (LZMA2 extreme) | 153,620 / 2.304 | 88,924 / 1.645 | 162,904 / 2.172 | 172,056 / 2.601 | 577,504 | 3.628× | 2.205 | 1.1 | 31.4 |
| `rattle_ppm-o5` (Rattle, 32 MiB) | 138,078 / 2.071 | 88,100 / 1.630 | 146,892 / 1.959 | 199,594 / 3.018 | 572,664 | 3.658× | 2.187 | 0.51 | 0.62 |
| `rattle_ppm-o6` (Rattle, 32 MiB) | **137,746 / 2.066** | 85,310 / 1.578 | **145,658 / 1.942** | 196,695 / 2.974 | 565,409 | 3.705× | 2.159 | 0.52 | 0.51 |
| `brotli-11` | 146,814 / 2.202 | 87,058 / 1.610 | 154,559 / 2.061 | 175,982 / 2.661 | 564,413 | 3.712× | 2.155 | 0.3 | 172.5 |
| `rattle_ppm-o7` (Rattle, 48 MiB) | 138,464 / 2.077 | **83,461 / 1.544** | 146,117 / 1.948 | 195,521 / 2.956 | 563,563 | 3.717× | 2.152 | 0.48 | 0.53 |
| **`rattle_auto` (L9+O6, Rattle)** | **137,746 / 2.066** | 85,310 / 1.578 | **145,658 / 1.942** | 174,034 / 2.631 | 542,748 | **3.860×** | **2.073** | 0.62 | 0.89 |
| **`rattle_auto` (L9+O7, Rattle)** | 138,464 / 2.077 | **83,461 / 1.544** | 146,117 / 1.948 | 174,034 / 2.631 | **542,076** | **3.865×** | **2.070** | 0.59 | 0.80 |

## Rattle Compiler vs Cargo/rustc Codegen Comparison (Identical Source, Same Host)

Both compilers produced **bit-for-bit identical compressed outputs** on every corpus file:

| Configuration | Total Bytes | Rattle Comp MB/s | Cargo Comp MB/s | Rattle Dec MB/s | Cargo Dec MB/s |
|---|---:|---:|---:|---:|---:|
| `lzma-6` | 584,021 | 0.53 | 0.53 | **35.18** | 26.86 |
| `lzma-9` | 580,573 | **0.37** | 0.34 | **30.88** | 23.01 |
| `ppm-o6` (32 MiB) | 565,409 | **0.52** | 0.48 | **0.51** | 0.45 |
| `auto` (L9+O6) | 542,748 | 0.62 | 0.62 | **0.89** | 0.86 |

## Key Takeaways

1. **Beats the fork's `examples/zlib` by a wide margin:** Even `examples/zlib` at max level 10 (`677,057 B`, 3.094×) is outperformed by **14.3%** with `rattle_lzma-9` (`580,573 B`, 3.609×), **16.8%** with `rattle_ppm-o7` (`563,563 B`, 3.717×), and **19.9%** with `rattle_auto` (`542,076 B`, 3.865×).
2. **Beats `brotli-11` and `xz-9` overall:** `rattle_ppm-o7` alone beats `brotli-11` and `xz-9` in aggregate (`563,563 B` vs `564,413 B` and `577,504 B`), while `rattle_auto` widens the lead to **3.9% smaller than `brotli-11`** and **6.1% smaller than `xz-9`**.
3. **Standard `.lzma` compatibility at near-C `liblzma` parity:** `rattle_lzma-9` lands within **0.53%** of C `xz-9` (`580,573 B` vs `577,504 B`), decodes at **35.2 MB/s** (`level 6`, matching C `xz` decode speed), and interoperates bidirectionally with `/usr/bin/xz --format=lzma`.
4. **Trade-off transparency:** `rattle_ppm` is symmetric (~0.5 MB/s encode and decode) and best suited for archival text/code/JSON workloads where compression ratio dominates, while `rattle_lzma` provides asymmetric fast decompression (~31–35 MB/s) and standard `.lzma` format interoperability for general-purpose and binary payloads.
