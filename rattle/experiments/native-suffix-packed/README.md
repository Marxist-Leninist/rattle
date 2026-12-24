# Packed native Rattle suffix dictionary (experimental baseline)

This is a fixed-window four-byte suffix lookup, not a general-purpose language model or replacement for neural inference. It adds only the eligible follower (age >=32), uses a 256-slot open-addressed exact-key dictionary, and keeps byte-packed one-based linked positions (zero means empty). Every output row contains exact target hits, fixed perturbed-follower hits, match class and count. Each row has independent state. Shape is 1–4096 rows and 1–96 columns, and byte values must be 0–255. The slice ABI uses pointer + element count for each contiguous int64 array. Inputs and outputs must be valid disjoint allocations; caller is responsible for this. Negative return codes indicate errors; discard output on any error.

## Prior paired measurements (seconds)

Median of seven alternating, matched lookup passes over the same 298,560 positions; columns are Python/Torch reference, native Rattle, and native C. Raw times are in MEASURED.json.

| Version | Reference | Rattle | C | Rattle vs C time |
|---|---:|---:|---:|---:|
| Development | 0.831118 | 0.024370 | 0.019193 | 26.97% slower |
| O3 | 0.810300 | 0.022182 | 0.020260 | 9.49% slower |
| Packed O3 | 0.877243 | 0.020713 | 0.019895 | 4.11% slower |

Packed is about 42.35x faster than this Python/Torch lookup reference, but it has **not beaten C**. Runs were separate and host wall timings are noisy; do not infer an architectural ranking or extrapolate this speed. The packed version's 165,504 synthetic and 298,560 real lookup positions were exactly matched to reference/C; all 12 frozen 96-context model evaluations had identical full recorded scores across Python/Torch vs Rattle lookup implementations. Six 32-context models remained unchanged. No retraining. Total packed evaluation wall time 30.90161s reference versus 21.60193s with Rattle; that includes other work and is not a C comparison. Real corpus/checkpoints are deliberately excluded.

## Source and proof scope

The complete measured native image source is unmodified `suffix_image.rt`. `main.rt` is the separate nine-helper contract program (follower/suffix/near index, probe, perturb, count, link encode/decode, output index). The actual helper theorem and MIR typing passed, native verdict exited 42, and a deliberately false encode_link(j)=j+2 mutation failed its specific returns obligation. See hashes/timings and pinned inputs in MEASURED.json. The whole exported dictionary, its loops, foreign slice ABI, compiler, Linux and prebuilt core are **not** fully proved. Shared-object build uses explicitly `link --unproved`, not a full verified executable. Helper checks don't establish all dictionary assumptions.

The local prefix's Apache-2.0 terms and existing attribution remain unchanged. The public bundle contains only source, configuration-free checks and aggregate measurements; no machine-specific files or vendor binary. Native binaries are represented by measured hashes, not distributed.

## Reproduction
* Linux x86-64, a compatible Rattle compiler and matching prebuilt core artifacts are required. Read repository build guidance and supply compiler + core paths; `RATTLE=/your/compiler CORE=/your/core ./build.sh` (absolute paths). It uses Rattle O3/no-fallback, then links with the explicit unproved flag and compiles the same C reference at O3. Compare source/compiler/core hashes to MEASURED.json before describing a reproduction as exact. The portable wrapper is an adaptation of the measured build; not a fresh full compilation for this bundle.
* `python3 synthetic_parity.py` loads those two local libraries, evaluates an independent naive reference and compares raw integer outputs. It can also take two explicit absolute library paths. No Torch or data downloads. This public fixture was run against the two exact measured native libraries, producing the SYNTHETIC.json receipt.
* For the scoped helper proof, supply compatible `RATTLE`, `LOGIC_ROOT` (source checkout), `CALL_TABLE` (generated call table source), `LOGIC_HASHES` (logic hash manifest) and `CHECKED_LOGIC` (prechecked Linux logic directory) to `./prove.sh`. Use a fresh workspace and the pinned hashes/sources in MEASURED.json and ordered imports in logic.tsv. This portable wrapper expresses the actual successful theorem/typing/verdict/negative-control commands, but has not rerun the compiler here. No precompiled proof cache or complete core theorem is implied.
