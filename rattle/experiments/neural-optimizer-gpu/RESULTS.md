# GPU optimizer qualification: NVIDIA Turing, 24 December 2026

The Rattle source emits PTX for a dense rounded FP32 AdamW update and two
experimental factored second-moment updates. The generated PTX was assembled
offline using NVIDIA ptxas 12.4.131 with contraction disabled. This is not the
separate direct SASS emitter and not a fully verified compiler.

Nine arithmetic policy functions passed Rattle theorem and MIR typing.
Two deliberate negative controls were rejected (incorrect reduction peer and
omitted reserve). The checked scope is index and span arithmetic, bounds, and
admission/state size, not full floating-point, host runtime or GPU semantics.
The native host generator uses an unproved build.

Eight native cubins compiled across sm61, sm75, sm80, sm86, each with 128 and
256 threads. Only sm75 has physical execution evidence here. Do not select
other targets for real training without independent qualification.

## Independent synthetic GPU validation

Physical Windows NVIDIA GeForce RTX 2060 (6 GiB, compute capability 7.5);
CUDA driver API version 13030. Fourteen tests, eight-step and single-step
cases at both block widths, compare all final words with a separate CPU scalar
FP32 oracle. Result: 76,160 / 76,160 exact FP32 words and zero maximum absolute
difference, including unchanged gradient arrays. All eight-step tests use
fixed precomputed correction scalars and synthetic gradients: they are
repeated optimizer-update qualification, not end-to-end neural training.

65,536 parameters (256x256 factored shape), five replicates per variant:

| Threads | Update | Resident median ms | Transfer-inclusive median ms | Explicit bytes |
|---:|---|---:|---:|---:|
| 128 | Dense | 0.7924 | 3.0065 | 1048576 |
| 128 | Factored + first moment | 1.5290 | 3.5595 | 788484 |
| 128 | Factored, no first moment | 1.6105 | 2.7955 | 526340 |
| 256 | Dense | 0.5456 | 2.2175 | 1048576 |
| 256 | Factored + first moment | 1.6924 | 3.3635 | 788484 |
| 256 | Factored, no first moment | 1.5977 | 2.9756 | 526340 |

Resident includes host launch and synchronization; transfer includes uploads
and downloads, not context startup. These are not pure GPU event timings.
The fastest measured update is dense, while factored methods reduce storage.
Persistent moment state: dense 524288 bytes; factored with first moment
264192 bytes; without first moment 2048 bytes plus transient mean scalar.
The algorithms have distinct convergence behavior; no quality equivalence
or universal speed claim is made.

The bounded test reported 8 -> 82 -> 8 MiB GPU memory before/context/after,
52 -> 54 C, measured context test window 0.5 s after context initialization,
peak host process memory 143523840 bytes. No live service was changed.

Run the supplied scripts with matching Rattle prebuilt library/checked logic
and official ptxas environment variables. For a synthetic hardware replay,
use only capability-matched, hash-verified cubins and the matching manifest
from the assembly step; the harness fails closed on busy/hot GPU or explicit
memory and context bounds. The harness expects its own directory to include
both block widths and a GPU-MANIFEST.json of the corresponding target files.
