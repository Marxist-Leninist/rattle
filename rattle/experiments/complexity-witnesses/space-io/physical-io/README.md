# Real RAM, direct-I/O and chunk-size tradeoffs

Complementary empirical measurements for the preceding formal logical space/I/O model. This directory is not a new whole-program proof. Tests ran on Linux x86-64, ext4 on an existing virtual block volume, GCC 13.3.0 -O3. The measured process is a fresh native executable for each arm, not the Python dataset generator/verifier. All 45 runs matched independent expected SHA-256; spill files also matched. No model weights, customer data, hardware identifiers, private paths or binaries are included.

Two separate workloads:
* C host computes uint16(x)+1 from every uint8 input, processing 16 MiB into 32 MiB. Neither C code nor I/O wrapper is proved. It mirrors the earlier concrete Rattle byte transform.
* Actual Rattle-generated sign-pair native DSO decodes 4 MiB packed bytes into 16 MiB (8,388,608 BF16 weights). The sign/packed-word/bounds arithmetic has previously checked Rattle theorem/MIR and rejected false threshold; the exported native pointer loop, FFI, driver and C I/O/profiling wrapper are not fully proved. The test used the exact qualified DSO SHA-256 39249576a759c18c199c214d7049250768f4eca4e475a1061b739d0ea330ca00. Its source and build receipt are in [the separate published Rattle sign-pair branch](https://github.com/Marxist-Leninist/rattle/tree/86876f228e3e79d913f7728a44767550f8a5cc11/rattle/experiments/packed-sign4-cpu) (private mirror commit 765332d21e86cb5fabc160506729ca58e74c1446).

The materialized arm holds the entire input/output in aligned private memory. The streamed arm reads a block, transforms into an output block, writes it directly to the final file, then reuses both buffers. Spilled first writes the transformed output to an intermediate file, fsyncs, reads that same file and copies into the final file. Same input and output extents, exclusive output creation, O_DIRECT aligned I/O and fsync (final output; plus intermediate for spill), no global cache drop. Kernel-accounted `/proc/self/io` deltas are not direct measurement of SSD NAND traffic or host/cloud-device cache behavior. Device counters are not included because the shared machine has other I/O. Input creation/hash checks and output hash checks occur outside the measured child. Measured wall includes allocation, direct I/O, transform, sync and in-process memory samples; excludes loading the Rattle DSO before baseline. This is not a comparison of C vs Rattle kernel speed because the workloads differ.

## Fresh-process medians (3 per arm)

| Workload / mode | VmHWM KiB | Sampled PSS KiB | Kernel read bytes | Kernel write bytes | Wall ms |
|---|---:|---:|---:|---:|---:|
| C full |50900|49277|16781312|33554432|140.25|
| C stream64 KiB |1940|317|16781312|33554432|1231.09|
| C spill64 KiB |1944|321|50331648|67108864|2707.98|
| Rattle BF16 full |22328|20705|4194304|16777216|89.05|
| Rattle BF16 stream64 KiB |2168|545|4194304|16777216|378.69|
| Rattle BF16 spill64 KiB |2164|545|20971520|33554432|882.23|

VmHWM is the child executable's resident-set high-water from Linux process status. Rss/Pss are sampled at live-buffer and completion points, not continuous PSS peaks. The raw getrusage maxrss also appears in results but is not used for comparison: it can reflect launcher pre-exec high-water, inconsistent with executable-local VmHWM. Occasional extra 4 KiB in read_bytes is recorded as observed, not guessed to be input payload. cancelled_write_bytes is zero. The no-spill streaming arm achieves lower RAM without increasing the logical file payload or materially changing accounted traffic; spilling increases both storage reads and writes. Tiny direct I/O blocks are substantially slower here.

## Controlled block-size sweep (three fresh repeats, rotated order)

| Workload / block | VmHWM KiB | Sampled PSS KiB | Payload buffer bytes | Wall ms |
|---|---:|---:|---:|---:|
| C full 16MiB |50900|49277|50331648|141.50|
| C 64KiB |1940|317|196608|1267.94|
| C 256KiB |2520|897|786432|524.00|
| C 1MiB |4820|3197|3145728|398.81|
| C 4MiB |14036|12413|12582912|239.36|
| Rattle BF16 full 4MiB |22328|20705|20971520|94.26|
| Rattle BF16 64KiB |2168|545|327680|389.26|
| Rattle BF16 256KiB |3128|1505|1310720|192.84|
| Rattle BF16 1MiB |6968|5345|5242880|174.30|

All 27 sweep outputs matched their independent expected hash. Payload sizes and observed kernel accounted bytes are in raw JSON. For this measured environment choose whole-buffer when it fits a safe RAM budget including fixed runtime reserve; otherwise choose calibrated blocks based on memory/time requirements. C 4 MiB has 72.4% less peak resident memory than full, with 1.69x wall time. For this BF16 workload, 1 MiB is the time-first chunk (68.8% less VmHWM, 1.85x wall); 256 KiB is the memory-first compromise (86.0% less VmHWM; only 18.54 ms slower than 1 MiB, about 2.05x full wall). The smallest block is not the best joint objective. This is an environment-specific policy based on three repeats, not a universal optimum or a proof of physical storage speed.

## Reproduce

On a consenting Linux x86-64 isolated writable filesystem supporting aligned O_DIRECT, with at least 2 GiB scratch free and safe resource headroom, build four C wrappers via ./build.sh. For BF16 supply the exact trusted Rattle DSO built from the separate source branch and pinned compatible compiler; the runner refuses mismatched DSO SHA. Run the fixture scripts sequentially with fresh work directory names. The scripts create their own synthetic inputs, hash independent expected output, enforce exclusive new output and time limits, and do not delete existing files.
```sh
./build.sh
python3 bench.py work-c
python3 bench_bf16.py work-bf16 /absolute/trusted/librattle_pair.so
python3 bench_sweep.py c work-c sweep-c
python3 bench_sweep.py bf16 work-bf16 sweep-bf16 /absolute/trusted/librattle_pair.so
```
Reproduction writes total about 1.3 GiB scratch across all runs. No need to decrease RAM pressure or drop a system cache. The byte counts/retained results are exact for these fixtures; elapsed times, RSS/PSS and kernel overhead may differ. Rebuilds can change executable hashes by toolchain. Apache-2.0 fork terms and existing attribution preserved.
