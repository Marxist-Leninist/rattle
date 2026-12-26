# Exact finite moments from a direct sm_75 row-dot emitter

The new Rattle export `rattle_emit_sm75_rowdot` emits a 2,984-byte Turing cubin. One thread computes the dot product of two corresponding matrix rows with an FP32 fused multiply-add loop. The earlier matrix-vector kernel broadcast its second operand across rows. This kernel indexes **both** inputs at `row*K + column`. The only change in the cubin relative to mode 12 is bit 3 of byte 1859. Disassembly identifies that change as the address source register for the second load, from R0 to R8. The original thirteen modes and their ABI remain intact.

## Measured result

On a GeForce GTX 1650, nine launches processed all 17,828 pairs from [the finite-moments-gram oracle](https://github.com/Marxist-Leninist/rattle/blob/493211f966bd158d3ebaade347a7d8746682cc2a/rattle/experiments/finite-moments-gram/oracle.py) in the original order. A tenth launch checked seven extra boundary pairs, including a dot product of exactly 16,777,216. No row used a CPU fallback.

| Check | Result |
|---|---:|
| Original corpus, raw integer values from the GPU | 106,968 / 106,968 |
| Original corpus, host-centred entries versus independent pair differences | 53,484 / 53,484 |
| Original corpus, positive semidefinite Gram tests | 17,828 / 17,828 |
| Additional boundary pairs | 7 / 7 |
| Unchanged output guard words across all launches | 2,686 / 2,686 |
| Invalid input, altered statistic and modified cubin controls rejected | 13 / 13 |

The corpus used 873,984 FMAs including zero padding. The extra cases used another 2,688. Counts come from the launched shapes and instruction loop. No throughput measurement is implied. The CUDA driver loaded Rattle's bytes directly. No CUDA source, PTX generation or GPU-side library is needed.

## Data and exactness

For equal-length integer vectors `x,y` of length 0 through 64 with entries in `[-256,256]`, set `u=x+256`, `v=y+256`. Build six pairs of rows per example from `(1,1), (u,1), (v,1), (u,u), (u,v), (v,v)`. Pad **after** shifting, including zeros for the unused parts of each ones vector. Even an empty example yields six zeros. The GPU computes the six raw moments `n,sx,sy,xx,xy,yy`.

Every exact product lies between 0 and 512². Every partial sum is bounded by 64 × 512² = 2²⁴. Binary32 represents every integer in this inclusive interval, so each FFMA starting at zero has an exactly representable result. Host Python integers handle centring, the PSD comparison and reference checks. In particular, the centred numerator `n*xy-sx*sy` can be negative and its intermediate products can exceed binary32's consecutive integer range. This is an integer-domain result. Arbitrary real inputs or longer vectors need a separate argument.

`rowdot.patch` adds Rattle source and AnTT proofs over the [pinned emitter](https://github.com/Marxist-Leninist/rattle/tree/73cc210410241a149c566c9ee19438c51b4326e3/experiments/rattle-gpu-full-isa-zero-axiom-elf-20261225). `thm-rowdot-full-rowdot` proves the model's in-range thread halts without an out-of-bounds fault and writes the row's sequential binary32 FMA result for positive K. `rowdot-bounded-step` separately checks the natural-number accumulator bound. The representability argument above, host packing and centring, machine model fidelity, full ELF serialization, toolchain, CUDA driver and physical hardware remain outside that combined proof. The standalone verdict emitted no axioms file. The shared library verdict is conditional on foreign-call obligations. The build's negative test reverts the second address to R0 and requires the proof to fail at the row-dot body obligation.

## Reproduce

Run `python3 check_receipts.py` to check consistency of the included results without a GPU or compiler.

Use a Linux x86-64 Rattle compiler with the cdylib verdict extension, its matching core FMA crate and checked logic. The build script takes absolute paths via `RATTLE_GPU_COMPILER`, `RATTLE_GPU_CORE`, `RATTLE_GPU_PROFILE` (JSON with a `logic` array of name/path pairs), `RATTLE_GPU_HOST_LOGIC`, `RATTLE_GPU_CHECKED_LOGIC` and `RATTLE_GPU_LOGIC_HASHES`. Compiler, core, logic and patch digests are recorded in [the build receipt](results/build.json). Python 3 with NumPy, GNU patch and a C linker are required. Use a fresh output directory.

```sh
python3 build.py out --base ../rattle-gpu-full-isa-zero-axiom-elf-20261225 --negative
python3 emit.py out
python3 check_corpus.py ../../rattle/experiments/finite-moments-gram/oracle.py
python3 live.py out/rowdot.cubin --cpu-only
python3 live.py out/rowdot.cubin
```

The corpus check accepts a file path to the pinned oracle. Adjust the relative path to your checkout. The CPU-only command tests the data layout and references with NumPy. The last command needs `cuobjdump`, `libcuda.so.1` and a free compute capability 7.5 device. It rejects a mismatched cubin before loading it. The kernel ABI is `(out, A, B, K, bias, M)` with three device pointers, unsigned 32-bit dimensions and an FP32 bias. For this driver, allocate distinct contiguous buffers holding M, M×K and M×K floats, use at most 12,288 rows, K from 1 through 64, and zero bias. The matvec launch checker for the broadcast layout does not check the second matrix span.

[Live receipt](results/live.json) · [Layout receipt](results/layout.json) · [Corpus comparison](results/corpus.json) · [Emission checks](results/emit.json)
