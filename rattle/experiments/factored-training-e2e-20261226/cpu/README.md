# Matched Rattle CPU training-loop experiment

CPU-RESULTS.md reports the measured result and its limits. Source and numeric
receipts cover the 393,472-parameter prototype, four matched arms, three seeds
and exact-state checkpoint continuation checks.

The project owner's private replay bundle retains the exact corpus, measured
native libraries and six trained checkpoints. This public directory contains
source and audit receipts. It contains no dataset arrays, model checkpoints,
compiled libraries, credentials or host-private guide documents.

The original benchmark source reconstructs its corpus from installed Python and
documentation files. Exact replay uses the private frozen dataset through
reproduce_npz.py, preserving scored source. The adapter received data/loader
validation after the scored run; it did not generate the reported timings.

The original factor and bias build scripts require the pinned Rattle compiler
and generated core artifacts. This source directory does not include a complete
compiler/core installation. Raw-pointer native links retain --unproved. Numeric
parity checks are not a whole-program proof.

The numeric environment receipt retains provenance hashes while omitting local
library paths and installed-document names. The original private manifest is
identified by its SHA-256 inside that receipt.
