# Real physical Ivy Bridge i5-3330 packed-sign benchmark
Actual Rattle baseline-generator shared object from public experiment 88216fd5eeabfd78a76df372fbe0488f49a220b6, path rattle/experiments/packed-sign4-ivy-compat/. Exact DSO SHA fc30bdb8bc3a9a4d8d0ed69ec6d7861fd441d7f36f2e962cac01e524cf41436c, built on another Linux x86 host then transferred and hash-verified. No executable or model/checkpoint data included. This is a **negative performance result**, not a recommended baseline replacement.
Physical CPU Intel Core i5-3330 3.00GHz, CPUID AVX=1 AVX2=0. One idle core, low priority, limited test (2.345s), equal deterministic inputs, preallocated output, independent scalar reference exact byte parity on every measured arm. Seven rotated rounds, median; F32/BF16/F16, packed sizes 4KiB/64KiB/256KiB. C comparator compiled GCC13.3 -O3 -march=ivybridge -mtune=ivybridge. No physical GPU or full transformer timing. Actual native Rattle baseline generator prioritizes ISA-compatible code, not optimized SIMD.
At 256KiB input:
|format|Rattle direct ms|Rattle arithmetic ms|optimized Ivy C ms|
|---|---:|---:|---:|
|F32|15.089|16.792|0.1565|
|BF16|14.894|17.215|0.07483|
|F16|14.741|17.087|0.07460|
C is ~96–230x faster than these baseline variants under this cache-reusing test. Logical bytes/sec are not measured physical memory bus bytes. Prior AVX2 optimized Rattle result cannot be applied on this machine. Do not deploy Rattle baseline for speed.
Every all256 packed bytes x3 types x2 symbols and malformed guard checks passed, and all27 measured outputs exactly matched. Peak process RSS6,860KiB, transient cgroup peak6,381,568B, hard physical128MiB and zero swap. First attempt stopped cleanly due 128MiB **virtual** cap and an exact 256MiB+16KiB virtual load segment. Corrected virtual cap384MiB while preserving hard physical limit. Existing host services and health stayed unchanged; no production deployment.
### Reproduce
Build the exact baseline DSO from linked source experiment. Use only a verified supported ISA host. Compile harness:
`cc -O3 -march=ivybridge -mtune=ivybridge -fPIE -pie bench.c opt.c -ldl -o bench`
`cc -O2 -march=x86-64 -fPIE -pie smoke.c -ldl -o smoke`
`cc -O2 -march=x86-64 cpuid.c -o cpuid`
Place locally built exact DSO beside executables, and run cpuid, smoke and bench under a dedicated hard128MiB physical/no-swap cgroup, 384MiB virtual cap, wall deadline (bench8s), one low-priority CPU. These are short synthetic experiments, not full model workload, and no hardware/ISA claim beyond matching tested paths. The raw FFI, actual code generation and system layers remain formally unproved as documented in linked experiment.
