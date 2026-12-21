# Pinned proof build and the i5 lane

There are two separate tracks. Neither changes the default compiler lane, the default branch, or a live trainer.

## Official proof-enabled workflow (AVX2)

`official-proof.sh BOROS_GIT UPSTREAM_RATTLE_GIT` checks the exact public Boros and upstream Rattle commits, clean source, native Linux AVX2, the exact Boros release compiler checksum and the pinned Bazel version. It then builds and runs the unchanged upstream workflow and products proof targets, with no unproved fallback. This runs two upstream targets, not the full release suite. A compiler checksum mismatch is a failed reproduction, not a reason to bypass the check.

**Status: not run.** The one-job CI pilot in `.github/workflows/boros-proof.yml` has never started. On 21 December 2026 GitHub answered `Actions has been disabled for this repository` (HTTP 422) to a workflow dispatch on this fork, although the repository setting reads enabled, and no push since 20 December 08:21 UTC has created a run. That has to be cleared in the fork's Actions settings or with GitHub before the pilot can report anything. The proofs belong to the stock lane and need AVX2; they say nothing about the lane below.

## Legacy lane for a processor without AVX2 (not a proof build)

`--experimental-legacy-memory` now selects a whole lane for unproved baseline builds:

| Step | What the option changes |
|---|---|
| `object --baseline` | Leading and trailing zeros are counted with shifts, ors and POPCNT. A fused multiply-add compiles to `UD2` and a marker word. |
| `link --baseline`, and a clean `build --baseline` | The three byte helpers are the scalar loops in `legacy_memory.rt`. |

Without the option every step emits what it did before. Six stock-lane programs were byte-identical across the change.

Why the bit counts matter more than the AVX2 helpers: an AVX2 instruction faults on an older processor, so a test run finds it. LZCNT and TZCNT do not fault there. Their bytes run as BSR and BSF and return other answers, so a program can pass a smoke test on the i5 and still be wrong. They have to be found in the bytes, not by running.

### What `i5-native.sh` does

```sh
git clone https://github.com/RattleSolana/boros.git ../boros
ANTT_BIN=/path/to/antt bash experiments/boros/i5-native.sh /path/to/seed/rattle ../boros /tmp/boros-i5
```

1. Builds stage 1 of this tree's compiler with the seed. Stage 1 is reproducible: three builds on two hosts gave SHA-256 `18d6d4ba1bb21ea582cea19b38448b148fd00cee52c36d3b8dde871c6c72782b`.
2. Builds the pinned, **unmodified** Boros workflow and products examples, the `compat.rt` fixture and `legacy_bits.rt` twice: in the stock lane (`avx2/`) and with every object and the link in the legacy lane (`i5/`). `OVERLAY=1` adds the same pair for the `make-overlay.py` source. The baseline generator already compiles Boros's lanes one element at a time, so the overlay is not needed.
3. Runs every build on the build host. All must exit 0 with identical output.
4. Runs `isa_gate.py`. The legacy set must pass and the stock set must fail.

`antt` is needed for one generated compiler source. A host that cannot build it can pass `LISTINGS=` a copy from one that can; both routes are pinned to the same digest and gave byte-identical programs.

### What the gate checks

`isa_gate.py` reads the symbol table, decodes every byte of every function, and rejects: any instruction that needs AVX2, FMA, BMI1, BMI2, LZCNT, MOVBE, ADX, AVX-512 or a later extension; the fused-product marker; any undecodable or misaligned byte; and any direct jump or call that does not land on a decoded instruction or an `INT3` padding byte. Bytes between functions are the compiler's inline tables and padding and are counted, not decoded. Indirect transfers are not resolved. It is a check of the linked bytes, not a proof. A second decoder (capstone, by instruction group) agreed with it on every file below: same instruction counts, no missing-feature group in the legacy set, AVX2 5 and BMI 3 in each stock program.

### Results, 21 December 2026

Fork `daee511e374363a0da7c8837f55d49ec8bf5162d`, Boros `09a130a8bb7bd44781cc690d7bc270a6489f7969`, seed compiler `31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a`.

| Program (legacy lane, unmodified Boros) | Instructions decoded | Functions | Rejected | SHA-256 (first 20) |
|---|---|---|---|---|
| `i5/workflow` | 57,420 | 781 | 0 | `43d924c9bcca9cb4b103` |
| `i5/products` | 49,291 | 712 | 0 | `c604a5f3e4e8f5eff43c` |
| `i5/compat` | 75,240 | 1,125 | 0 | `a000e52aebf811a2901d` |
| `i5/bits` | 46,886 | 830 | 0 | `b56d3ee79388d799ee47` |

The stock-lane builds of the same four are each rejected for AVX2 (5, all in `rattle_fill` and `rattle_compare`) and for TZCNT or LZCNT (3 in the Boros programs, 37 in `bits`).

`bits` prints `1560000 cases; checksum 16641877513047311603` in both lanes on an AVX2 host. The stock build computes that line with LZCNT and TZCNT, the legacy build without them, across 8- to 128-bit words, 128-bit division and the conversions of 128-bit integers to floats. `compat` prints `2184 bit-exact matmul outputs; byte-identical 3+4 resume; truncated checkpoint rejected.` in both.

**On the physical machine.** `run-on-i5.sh` ran on an Intel Core i5-3330 (Debian 12, kernel 6.1; `/proc/cpuinfo` lists `sse4_2 popcnt avx` and no `avx2`, `bmi1`, `bmi2`, `abm` or `fma`) at 09:10 UTC. The bundle came from a second AVX2 host, where the script produced the same eight files, byte for byte, as on the first. On the i5 the bytes matched `SHA256SUMS`, the gate passed again with the i5's own objdump, and all four legacy-lane programs exited 0 with output identical to the build host's, including the `compat` line and the `bits` checksum.

The stock-lane builds of the same source were run there as a control. `workflow`, `products` and `compat` died of an illegal instruction (exit 132). `bits` exited 136, a divide error, without printing its line. That is consistent with what the gate warns about: it reaches LZCNT and TZCNT before any AVX2 instruction, this processor runs them as BSR and BSF without faulting, and the 128-bit division then works from a wrong count.

### What this does not show

- No proof covers the legacy lane. The contracts at the changed sites describe the stock lane, and the x86 model does not cover a processor before Haswell.
- A program that needs a fused multiply-add cannot use this lane: it stops at the marked trap. A correctly rounded software fallback is the missing piece.
- These are four small programs. Nothing here measures speed, and nothing is wired into a trainer.
- Only the stage 1 compiler was built and used. The full compiler's `build --baseline` path was compiled with these changes (209 crates) but not linked or run.
- The compilers themselves still need AVX2. This is a cross-build for the i5, not a compiler that runs on it.
