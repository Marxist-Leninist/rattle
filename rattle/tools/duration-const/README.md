# Compile-time Duration float regression

Upstream report: [anthropics/rattle#1754](https://github.com/anthropics/rattle/issues/1754).
This change follows the report's narrow idea: mark four public conversions/ratios
and their four private helpers `const fn` without changing any arithmetic or
contract. The original Apache-2.0 header is preserved and the file is marked
modified.

## Reproduce

From the `rattle/` directory of this branch, take a known-compatible Rattle
compiler (the test used the pinned community release
[rattle-foundation v0.1.0-preview.2](https://github.com/rattle-foundation/rattle/releases/tag/v0.1.0-preview.2),
commit `af85f4ed9041bf7df397a6970f3e016a6bbbc3bd`). Set COMPILER to its absolute
binary path and OUT to an absolute temporary output path:

```bash
"$COMPILER" build --unproved --crate-name const_duration --output "$OUT" \
  --threads 2 --library-crates core,os,access,heap,global,alloc,std \
  core=library/core/src/lib.rt \
  os=library/os/src/lib.rt,core \
  access=library/access/src/lib.rt,core,os \
  heap=library/heap/src/lib.rt,core,access,os \
  global=library/global/src/lib.rt,core \
  alloc=library/alloc/src/lib.rt,core,global \
  std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
  const_duration=tools/duration-const/const_duration.rt,core,std
"$OUT"
```

In an isolated Linux x86-64 test, the seven library trees and third-party
dependencies were taken from the public fork base
`2de000434d62031fcda40e1eca58d06e13cef068` and their Git tree IDs were matched
against the archive source. The unchanged file failed with eight
"only a const fn can be called here" compiler errors. The changed file built
and executed all eight assertions (f32/f64 conversion, ratio, division by zero,
and Duration::MAX); a wrong-divisor mutation compiled but failed at runtime.

The build is **unproved**. Separately, the scoped `--trial --only time-floats`
check of the same modified file in the pinned community release returned 0,
after regenerating its core contracts. A wrong f64 divisor (1e8 instead of 1e9)
was rejected by the checker in Seconds.antt (exit 1). This is a scoped trial
with the community proof kit, not a full theorem or verified build of this fork.
The community binary is not an official Anthropic release and the checksum
is an integrity check, not a security audit. No changes to the compiler or
default branch, and no deployment.
