# Iterated Gaussian kernel smoother + CPWL spline reaction (byte LM pilot)

Independent classical memory model, not a neural network or an equivalence claim.
At each byte position q is the preceding 3 bytes. With one-hot positions the squared
Euclidean distance between q and stored context c equals 2 times their Hamming distance.
Fit empirical next-byte counts once on the training prefix. Normalize a Gaussian-weighted
sum of context counts to get p_K(q). Use bandwidth 0.65 in exp(-H/0.65²) and 0.3 total
unigram prior mass. The order-3 backoff baseline starts from additive-one unigram and blends
successively with empirical order-1, 2, and 3 distributions (pseudocount strength 5).
Initialize p_0 to the backoff probability distribution. Repeat twice:
p <- normalize(g((1-0.65)p+0.65 p_K(q))), where g is a fixed, scalar continuous
piecewise-linear monotone function applied elementwise. This is a discrete
relaxation/reaction composition, not a numerical proof of a particular PDE.
The spline candidates and all constants are explicit in pilot.mjs; choose a
nonidentity shape using calibration only, not test. No weights trained by a neural net.

## Data and split

Pinned Apache-2.0 public repository anthropics/rattle commit 3237c1496bb7566637d2bacf51c67d8c984d4e56.
Use exactly LICENSE (Git blob 16fe87b06e802f094b3fbb0894b137bca2b16ef1) and README.md
(5577fa036f0353fc485451c99d62ad8ed332d6de), real UTF-8 English prose/Markdown.
Split each document by bytes into 65% training, 15% calibration, 20% heldout contiguous prefixes/segments.
First 3 bytes of each evaluation segment supply context only. No cross-segment context.
Teacher-forced next-byte likelihood, no sampled long generation, no external data.
Inputs are not vendored; retrieve pinned files and run node pilot.mjs LICENSE README.md.
The model function was executed in a JavaScript V8 isolate; the Node CLI wrapper is provided for replay
but was not independently executed here.

## Results (lower is better; bits per byte)

| Model | Calibration (3370 positions) | Heldout (4496 positions) |
|---|---:|---:|
| Backoff order-3 (`trigram` in code) | 3.0907 | 3.8830 |
| Gaussian smoother only | 3.5020 | 4.0207 |
| Mixed smoothing twice, identity reaction | 3.3138 | 3.8386 |
| Soft reaction | 3.4154 | 3.9126 |
| Sharp reaction | 3.1552 | 3.7242 |
| Sharp2 reaction (calibration-selected among nonidentity candidates) | 3.1048 | 3.6973 |

The baseline still won calibration when considering all methods. Do not promote the
CPWL method based on this one split; heldout results for all methods are exploratory,
and the two documents share topical style. 2,959 distinct training context anchors.
This is not a matched Transformer benchmark, efficient scalable inference, or an
intelligence claim. It is a small reproducible demonstration of genuine autoregressive
language modelling with a purely non-neural function family.

## Rattle proof

The Rattle source and AnTT proof check one fixed-point interpolation segment:
for unsigned integers x,y0,y1<=255, the exact segment numerator is
(255-x)*y0+x*y1, bounded by 65025 and free of overflow. Divide by 255 mathematically
to recover the rational interpolated value. On the compatible Rattle compiler and checked core,
the theorem and typing stages both exited 0.
Theorem SHA256 e5ef6f1bc56a72c6c8e5dc83bc30e744d556188197ff32cc30c863ec00028a88;
typing SHA256 ebaf4bb20002b4b2fce65387e493bca3b3a9cf20dc9e361fb9a09a6146b65e26.
No theorem covers the floating-point LM, Gaussian, spline normalization, fit, or full network,
and no native Rattle executable was compiled. The proof primitive is an independently checked
building block, not the current JavaScript pilot's execution path. Set RATTLE_BIN,
RATTLE_PROOF_SOURCE, RATTLE_CORE_CACHE and optionally RATTLE_PROOF_HELPER to compatible
existing compiler/core/helper and run python3 prove.py; the portable wrapper is adapted
from the established helper, not separately tested.
