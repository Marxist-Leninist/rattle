# ML boundary experiments in Rattle

This branch adds four independent experiments, without changing the compiler's
default behavior or its proof assumptions:

| Folder | Added | Still outside scope |
| --- | --- | --- |
| bf16 | 16-bit storage and exact software f32 conversions | Native bf16 MIR ops or SIMD |
| weights | Read-only mapping of a Linux memory file with all lifetime seals | Mutable disk files; verified mmap or verified C ABI |
| span | Byte range and alignment checks for bf16 spans | Mapping lifetime and tensor metadata authentication |
| python | Bounded out-of-process worker, usable from Python and PyTorch | Formally verified in-process Python/PyTorch extension |

The working binaries were compiled with a toolchain compatible with Rattle
a1fcbbde3998bcfded484ad5845cb13f01453dd1. See each folder for replay instructions.
The end-to-end builds are unproved. Do not infer a change to the compiler's
float model, Linux memory model, or foreign-code proof obligations. The test
cases use fixtures, not production checkpoints.

Motivation: https://github.com/anthropics/rattle/issues/1639 . The implementation
limitations are observable in source; they do not establish why they exist.

## Fixture results

- bf16: 1,317,504 native comparisons against an independent exact oracle.
- weights: native Linux fixture plus 1,000 deterministic range comparisons;
  missing seals, wrong length, and out-of-range accesses refused.
- span: 98,744 native comparisons against Python integers with 64-bit overflow
  and alignment cases.
- Python/PyTorch: 144,041 byte elements across 14 fixtures; non-contiguous,
  empty, scalar and wrong-dtype checks on CPU PyTorch 2.10. The worker remains
  unproved; the leaf proof replay is included for toolchains with headroom.
