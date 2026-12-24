# Measured CPU/GPU foreign-call boundary for the Rattle optimizer

A synthetic dense FP32 update benchmark on one Windows machine with GeForce RTX
2060, 6 GiB, sm75, driver API 13030. CPU is vectorized NumPy 2.2.6 on that same
host, not fused C or Rattle CPU. GPU is the previously qualified Rattle-generated
block256 cubin. No training-quality, GPU-wide theorem, or universal speed claim.

Preregistered training sizes 4096, 16384, 65536, 262144 parameters and held-out
131072; five runs per size with rotated order. Representative GPU/NumPy outputs
matched exactly (1,916,928 FP32 words), scalar/NumPy independent checks matched
278,528 words. Every timed transfer result also matched; CPU and GPU timing
includes language/foreign-call and synchronization overhead, excludes fixture
creation/context initialization and GPU allocation. Transfer timing includes
upload/download of all four arrays. Context startup 195.008 ms includes driver
init/context creation and guard query, not module loading. It is reported
separately from warmed timings. Post-init measured window 0.219 s includes
shutdown and final query; process peak 169,594,880 bytes. No live service change.

| Parameters | CPU NumPy ms | GPU resident ms | GPU transfer-inclusive ms |
|---:|---:|---:|---:|
| 4096 | .0669 | .3584 | .7083 |
| 16384 | .1749 | .3388 | .6126 |
| 65536 | .5438 | .4392 | 1.2695 |
| 131072 (held out) | 1.0317 | .3376 | 2.1198 |
| 262144 | 4.1167 | .5094 | 6.8902 |

Linear fit T(n)=alpha+beta*n (ns, ns/parameter) to four training medians:
CPU alpha -173780, beta 16.0771, held-out relative error 87.41%; resident GPU
alpha 358638, beta .60676, error 29.79%; transfer GPU alpha 189547, beta
25.0529, error 63.85%. The CPU intercept is unphysical; all three held-out
errors are material. Reject global linear crossover rather than publish an
apparently precise threshold.

A conservative piecewise evidence table uses non-overlapping full five-sample
ranges at exact measured sizes, not statistical confidence intervals. CPU
wins both small sizes resident; GPU wins all three larger resident sizes
(only a bracket of 16384 to 65536 for a possible transition). CPU wins every
observed transfer-inclusive size. Between measured sizes adjacent agreement
is a candidate only, with abstention pending qualification; no extrapolation.
Thus the selector is monotone in the observed resident decisions, not a
proof of monotonic runtimes or monotone hardware behavior. With unmatched
hardware, workload, numerical profile or residency, always abstain.

## Replay
Use the source-only optimizer ancestor path, rebuild its cubins with its
versioned Rattle compiler and ptxas, verify the hashes in GPU-MANIFEST.json.
Copy both sm75 cubins and harness.py alongside boundary.py. Run boundary.py
on a genuinely idle compatible device with enough memory and no live jobs.
All source and exact raw synthetic timing/correctness receipt are included.
No binary cubin, private host identifier, lease data or user model is included.
Selector.py can be run without GPU to reproduce measured evidence decisions.
