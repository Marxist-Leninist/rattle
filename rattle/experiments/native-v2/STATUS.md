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
