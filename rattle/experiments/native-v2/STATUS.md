# Rattle Ivy Bridge native backend audit
Pinned upstream: 3237c1496bb7566637d2bacf51c67d8c984d4e56. No shared upstream checkout changed.

- Three stock native baseline ELFs ran on the cloud. Even the trivial integer-only ELF contains post-v2 instructions in injected helpers, independent of whether its entry point reaches them. Compare, copy and fill contain AVX/AVX2 and TZCNT; the fused case adds FMA. Stock CLI rejects x86-64-v2.
- A Rattle-written candidate emitter used upstream's assembler crate to make 197 bytes of direct machine code. The exact bytes passed 180,069 reference checks (overlapping memmove, all fill bytes, unsigned compare and reversed comparisons) on cloud and on the physical i5-3330. The C wrapper only tests the emitted bytes.
- experimental-legacy-memory.patch is an opt-in standalone unproved baseline build integration. It changes byte routines only, not floating remainder or guest objects; this is not a v2 target or a verified compiler. Unchanged v3 builds and verifier keep their original path. Only dry-run application is being checked here.

## Next gates
1. Thread an actual architecture profile through backend and runtime, enforce cache/object compatibility, and reject verified and optimized lanes until profiled. Audit executable ranges and gate inline asm. Preserve the v3 default.
2. Replace LZCNT/TZCNT with zero-safe legacy sequences, avoid optimized BMI2/AVX, and preserve fused one-rounding behavior with a proved software implementation or reject such builds.
3. Check the linked host image too (AnTT, musl, shims), and execute an actual entire compiler and its own rebuilt outputs on the physical i5.
4. Extend the x86 model scope to Ivy Bridge, parameterize PlainHost and refinement assumptions, and prove the narrower emitted bytes and runtime routines; replay independently. Current model does not cover Intel before Haswell even though it models legacy BSF and BSR encodings.

Whole compiler build unverified; leave this branch experimental. Reproducible native helper checks live in the sibling native-v2-probes branch.


## Update, 21 December 2026 (branch experiments/boros-i5-native)
- Gate 2, in part: the opt-in lane now counts leading and trailing zeros without LZCNT or TZCNT at all four baseline emit sites, and compiles a fused multiply-add to a marked trap instead of rounding twice. A correctly rounded software fallback is still missing. BMI2 and AVX are not emitted by the baseline generator outside the stock byte helpers, which the lane replaces.
- The option reached no link before: a build with it gave the same ELF as one without. It is now routed through `link_program`, and accepted by `object --baseline` and `link --baseline`.
- First whole programs on the physical i5-3330: four legacy-lane programs, among them unmodified Boros examples, passed a static instruction gate and ran natively with the build host's output. See experiments/boros/PROOF-AND-I5.md.
- Gates 1, 3 and 4 are unchanged: there is no architecture profile in the object format, the compiler itself has not run on the i5, and no proof covers the lane.
