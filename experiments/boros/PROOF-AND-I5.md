# Pinned proof build and i5 experiment

There are two separate tracks. Neither changes the default compiler, the default branch, or a live trainer.

## Official proof-enabled workflow (AVX2)

`official-proof.sh BOROS_GIT UPSTREAM_RATTLE_GIT` checks the exact public Boros and upstream Rattle commits, clean source, native Linux AVX2, the exact Boros release compiler checksum and the pinned Bazel version. It then builds and runs the unchanged upstream workflow and products proof targets, with no unproved fallback. This runs two upstream targets, not the full release suite. A compiler checksum mismatch is a failed reproduction, not a reason to bypass the check. A one-job opt-in public CI pilot bootstraps the named upstream revision separately on a standard GitHub runner.

## Scalar i5 preparation (not an official proof build)

`make-overlay.py` operates only on a disposable Boros source copy whose `rattle/linalg/src/lib.rt` matches the recorded digest. It keeps the numerical contracts in place but routes bounded validation, dense products and append through scalar loops with the same left-fold order. The Boros workflow and the custom matrix/checkpoint fixture passed as unproved binaries on AVX2 Linux (2,184 bit-exact matmul outputs, exact resume, truncated-checkpoint rejection). That is a functional result only.

Disassembly of **both scalar executables** still contains `vpbroadcastq ymm15,xmm0` in the generated `rattle_fill` runtime helper and `vpcmpeqq ymm15,ymm15,ymmword ptr [...]` in `rattle_compare`. Those forms require AVX2 and explicitly fail the Ivy Bridge admission gate. Scalarizing the application is not enough. The next gate is an audited older-CPU compiler/runtime emission route, then an exact proof verdict for that emitted program where supported and native testing on the physical i5 once idle. No i5 execution or speedup is claimed.

On this branch only, every push schedules the single proof pilot.
