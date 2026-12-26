# Native scatter-add for the embedding gradient: a full-training speedup

Date: 26 December 2026. Status: **tested**, not proved (see Limits).
Setting: one CPU research host under load, single thread (`OPENBLAS_NUM_THREADS=1`), `nice 19`.

## Question

The pairrows factored-optimizer kernel (branch `experiments/factored-pairrows-training-qualified-20261224`,
folder `rattle/experiments/factored-pairrows-training-qualified`) beat its matched reference in held-out kernel
trials, yet its 768-step training qualification showed no step-time gain. Why, and what does move full training?

## Finding

A per-statement profile of that training step (`base.py`: B=8, T=64, W=256, V=256; 39.7 ms per step; the script is
`scripts/profile.py`):

| part of the step | share |
|---|---|
| BLAS matrix products (15 gemm calls) | 65.7% |
| `np.add.at` scatter of the embedding gradient | 10.6% (4.2 ms) |
| native factored update, 6 tensors | 4.3% (1.7 ms) |
| Python finite/sign checks around the update | 3.8% |
| everything else in NumPy | about 15% |

The optimizer kernel is 4.3% of the step, so a 1.24x kernel gain moves the step by under 1%, below run-to-run
noise. The single `np.add.at` call costs more than twice the whole native update.

## Change

`scatter_add_rows` (`src/scatter.rt`) does `dst[idx[i], :] += src[i, :]` for `i` in order. Every index is checked
before the first write; pointers are checked for range, alignment and separation. The element order is the same
as `numpy.add.at`, so the result is bit-identical. `src/reference.c` is the C twin with the same checks.

## Evidence

Kernel alone (`results/bench.json`; median of 300 interleaved runs, microseconds):

| n | rows x cols | numpy | C | Rattle | Rattle vs numpy | Rattle vs C |
|---|---|---|---|---|---|---|
| 512 | 256 x 256 | 4094 | 158 | 92 | 44.3x | 1.71x |
| 512 | 256 x 64 | 1101 | 80 | 47 | 23.4x | 1.70x |
| 4096 | 1000 x 256 | 26806 | 824 | 692 | 38.7x | 1.19x |
| 65536 | 4096 x 64 | 144298 | 3775 | 3658 | 39.4x | 1.03x |

Bitwise check (`results/verify.log`): equal to `numpy.add.at` in 160 cases, 6,948,352 float32
words, for both libraries; 8 malformed inputs rejected with the target untouched.

Full training (`results/qualification.json`, `results/results.ndjson`): 768 steps, three seeds, arms in rotated
order. The factored update is the same in every arm, so only the scatter differs. The last column says whether
the final state hash and the losses are identical in all three arms and equal to the `exact_state` published
with the pairrows training qualification:

| seed | numpy (s) | Rattle (s) | C (s) | Rattle vs numpy | C vs numpy | identical |
|---|---|---|---|---|---|---|
| 15321 | 32.53 | 29.45 | 28.70 | 1.1045 | 1.1335 | yes |
| 15322 | 34.20 | 30.87 | 28.87 | 1.1078 | 1.1847 | yes |
| 15323 | 32.06 | 29.63 | 28.75 | 1.0819 | 1.1153 | yes |

Median step speedup over the numpy arm: Rattle 1.1045, C 1.1335.

## Limits

- The gain comes from moving the scatter out of NumPy. The C twin gains the same within noise: this is not a
  Rattle-over-C result for full training.
- The C reference has no `restrict`; a tuned C version may match the Rattle kernel time.
- One small model on CPU. BLAS still dominates the step and nothing here changes that.
- Timings come from a loaded machine: read the rotated order and the medians, not single runs.
- No theorem covers the kernel. It is specialised native code linked with `--unproved`; the index and pointer
  checks are runtime checks.
- The three-seed result holds the optimizer fixed. It is not comparable with benchmarks that swap the optimizer
  and the scatter together.

## Layout

- `src/`: the kernel and its C twin.
- `scripts/`: profile, bitwise check, kernel benchmark, training replay and the A/B driver. Two scripts read the
  pairrows kernel build from the folder named by `PAIRROWS_DIR`; the original absolute path is redacted, and the
  hashes of the scripts as they ran are in `results/ORIGINAL-SOURCE.sha256`.
- `results/`: benchmark, qualification, per-run lines, bitwise check, build note, toolchain and library hashes.
  The libraries themselves are not published.
- `SHA256SUMS`: hashes of every published file.

## Reproduce

Build `src/scatter.rt` with the toolchain named in `results/TOOLCHAIN.txt` and `src/reference.c` with a C compiler
into `librattle_scatter.so` and `libc_scatter.so`. Put `base.py` from the pairrows training qualification beside the
scripts (it builds its own corpus and checks the manifest), set `PAIRROWS_DIR`, then run `scripts/run_ab.sh`.

Fork addition under the repository's Apache-2.0 licence; not supported or endorsed by Anthropic.
