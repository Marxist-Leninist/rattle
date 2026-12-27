# Existing direct-SASS training inputs

These three **unchanged, 2,984-byte `sm_75` cubins** were copied from GETH through
SG MCP and decoded locally from base64. Local byte counts and SHA-256 hashes
match the existing emitter manifest. No emitter rebuild or GPU execution was
performed while staging these inputs.

Origin directory:
`geth:/var/tmp/rattle-gpu-full-isa-20261225/out/cubins/`.

| File | Numerical operation | SHA-256 |
|---|---|---|
| `mode0.cubin` | `out[i] = fma(z[i], b, round32(x[i]*a))` | `3487c71db563e7176b633321f8215b6144482b83177bdafe079727cefcbf1a2a` |
| `mode3.cubin` | Squared difference: `fma(round32(round32(x[i]-z[i])^2), a, b)` | `2960b9610a4597aa86b6821eaf84d4baa7e47974f4bed88e1f10753d1272aeb0` |
| `mode12.cubin` | Row-major matrix/vector product, sequential FP32 FMA from initial scalar bias | `e04c6e9f4e74410cc192c0e2adb7b6ed277df148282879cb695a121817014702` |

All expose CUDA kernel `rgpu_tensor_f32`. Modes 0/3 accept six parameters in
order: `(out:u64, x:u64, z:u64, a:f32, b:f32, n:u32)`. Mode 12 uses
`(out:u64, A:u64, x:u64, K:u32, bias:f32, M:u32)`; **K is integer bits**, not
floating-point K. Launch an ordinary one-dimensional grid covering n/M, with
warp-multiple block width. The existing matvec launch helper's envelope is
`1 <= M <= 65536`, `1 <= K <= 1024`, `1 <= blocks <= 65535`, and a warp-multiple
thread count from 32 through 1024. The supplied harness uses 128 threads.

## Source and recorded build lineage

Pinned public source commit:
[`73cc210410241a149c566c9ee19438c51b4326e3`](https://github.com/Marxist-Leninist/rattle/tree/73cc210410241a149c566c9ee19438c51b4326e3/experiments/rattle-gpu-full-isa-zero-axiom-elf-20261225).
The branch was `experiments/rattle-gpu-full-isa-zero-axiom-elf-20261225` at lookup.
The staged manifest supplies immutable source, proof, builder and receipt links.
The public Rattle emitter source and `SassFullIsaV2.antt` were downloaded through
authenticated `gh` read operations on GETH and their SHA-256 hashes matched the
corresponding GETH files.

The existing C-ABI emitter is
`geth:/var/tmp/rattle-gpu-full-isa-20261225/out/rattle_gpu_full_isa_v2_proved.so`
(SHA-256 `a7fa3b211f96a324db8eac0c518681289ce9ba900344f1874a5f82e1c7b042d0`).
Its export `rattle_emit_sm75_cubin_v3(u64 mode, void *out2984) -> u64` emits these
bytes. The copied historical receipts report Rattle theorem/typing/verdict
compilation, no `--unproved` or `ptxas`, and byte identity between all 13 cubins
and the standalone Rattle emitter's outputs. These are archived build claims;
this staging operation verified identities and did not repeat the build.

`provenance/` preserves the original cubin manifest, shared-emitter receipt,
standalone-emitter receipt and nonempty shared library `.axioms` file. That
`.axioms` file explicitly states that no theorem covers the complete foreign
executable; retain it when assessing the proof boundary.

## Prior hardware evidence and current gate

The pinned public commit contains `results/live_gtx1660_13modes_receipt.json`,
copied here byte-for-byte. It records a physical GTX 1660 SUPER (`sm_75`) run,
all 13 cubins matching the emitter hashes, and mode 12 checks over 1,106 rows /
205,893 FMAs with zero CPU/GPU bit differences and zero canary corruption.
Its reproduction script is linked in `input_manifest.json`. This is historical
evidence, not a new training result or a repeat measurement.

The new linear-regression composition uses GPU mode 12 for projections,
gradients and two-stage loss reductions, mode 3 for MSE terms, and mode 0 for
gradient scaling and ping-pong SGD. Fixed input data and its transpose are
prepared before training; numerical gradients and parameter updates stay on
the GPU. None of these three primitives uses an SFU.

The new complete training chain still needs its own physical learning, parity,
canary, saved-model replay and full-step timing receipts. The source's functional
SASS model is not a proof of the physical decoder, GPU scheduling, CUDA loader,
allocation lifetimes, C ABI, host orchestration or whole training program.
No direct-SASS generic transpose or tiled GEMM is included in this package.
The separate tiled GEMM at `/var/tmp/rattle-gpu-dblock-k16-20261225/` uses
Rattle-generated PTX plus `ptxas`; it is not part of this direct-SASS lineage.
