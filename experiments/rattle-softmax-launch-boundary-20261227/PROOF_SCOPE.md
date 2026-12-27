# Launch-guard proof scope

## Established claim

`build-04` completed Rattle bodies, optimized object generation, imports/linking,
theorem, typing and verdict. Its six guards use the Rattle dialect, exact
acceptance/result contracts and `#[total]`.

Separately, `machine-tv-05.json` records universal return-value equivalence of
the actual ELF's scalar bodies to independent specifications, for every 64-bit
argument word at each body entry, under the supported x86 model. It is not a
whole-executable or GPU theorem.

## Exact contracts

Arguments/results are signed `i64`; let `M = 9223372036854775807`. Invalid
descriptors return `-1`. Boolean classifications use `0` and `1`.

| Export suffix (`rattle_launch_`) | Acceptance and exact result |
|---|---|
| `elements(B,N)` | Accept iff `0 <= B <= 2147483647`, `1 <= N <= 4096`, and mathematical `B*N <= 4294967295`; return `B*N`. The product bound protects the v1 kernel's unsigned 32-bit element indexing. |
| `grid(B,rpc)` | Accept iff the same B range holds and `rpc` is 1 or 8; return `ceil(B/rpc)`, including zero for B=0. |
| `span_end(base,capacity,required,alignment)` | Accept iff all extents/addresses are nonnegative, `required <= capacity`, mathematical `base+capacity <= M`, alignment is 4 or 16, and base is aligned; return `base+required`. It checks the complete declared capacity, not only required bytes. |
| `disjoint(a,a_bytes,b,b_bytes)` | Reject negative fields or either mathematical end exceeding M. Otherwise return 1 iff the half-open spans are disjoint, including empty spans and adjacency; return 0 for nonempty intersection. |
| `vector4(N,base)` | Reject unless `1 <= N <= 4096` and base is nonnegative. Return 1 iff `N % 4 == 0` and `base % 16 == 0`; otherwise 0. For contiguous fp32 rows this preserves row alignment. |
| `small_row(block,warp,B)` | Accept iff `0 <= block <= 268435455`, `0 <= warp <= 7`, B is in range, and `8*block+warp < B`; return that row. Inactive tail warps return -1. |

Numeric addresses do not establish allocation ownership, provenance, capacity
truth, lifetime, context identity or synchronization. Alias rejection requires
the caller to apply the span classification appropriately.

## Final evidence and remaining trust

The final run covers **358 bytes / 111 instructions**: all six equivalence results
are UNSAT. Disjointness uses five exhaustive cases plus an UNSAT coverage check.
Division sign-extension/no-trap obligations also pass. Six one-byte instruction
mutations produce SAT counterexamples; all six executable native replays observe
different original/mutant returns. Earlier failed/UNKNOWN development evidence
is retained and does not contribute to the final pass.

Trust remains in AnTT/Rattle's stated source-verification base, reused core and
logic inputs, and the independent handwritten x86 decoder/lifter, ELF extraction,
`objdump`, Z3 and CPU model. Undefined flags and unsupported instructions are
rejected. Export stubs/trampolines/adapters are audited and hashed; ABI/runtime
stack setup, return-stack validity, linker/libc and the complete executable are
outside symbolic proof. CUDA allocation tracking, driver behaviour, cubin
semantics, floating-point softmax accuracy and physical GPU execution remain
separate obligations.

Object and verdict commands request `-O3 --no-fallback --threads 1`; no
`--unproved` option or new handwritten axiom was used. No-fallback does not remove
the foreign-code boundary. The nonempty `.so.axioms` records the six proved
exports, foreign-caller obligations and a conditional MIR/main verdict. It
explicitly states **“No theorem covers the executable.”** Preserve and review it;
it is not an empty-axiom certificate.

## Artifact identity (SHA-256)

| Artifact | SHA-256 |
|---|---|
| `rattle_softmax_launch.rt` | `6d3252dce957e539be7376476c495798d85bd0fc14954db41c01f4b03cae087b` |
| `build-04/rattle_softmax_launch_proved.so` | `eda56fef28aadc73cb6289a4f6053d3ff2274b26eb430643103c45f7d2e2d858` |
| `build-04/rattle_softmax_launch_proved.so.axioms` | `e8d5c92365696d0ecf5da0cb6eaf5dc91f504a830d5d66ef23923f0aa03640b5` |
| `build-04/build_receipt.json` | `699d4fe6a98212fb17f3882b799ed7237e0f2f13553732315ca9ce0d3f89eecc` |
| `verify_machine_contracts.py` | `567402a15137f1e0709c6ce14d8d06af2cf46da1be91a03699a3adfb0aff59ab` |
| `machine-tv-05.json` | `76f25d2863962096b9eff340cc8558577d57187cdfb6a190d455124ee31433ce` |
| `machine-tv-05/leaf_disassembly.txt` | `bcebfec114227efae69ce2791eaffba4a3b02359c90fe118f7d69e240940b314` |

## Replay and inventory

From this directory, using the preserved library and fresh output names:

```sh
python3 verify_machine_contracts.py \
  --library build-04/rattle_softmax_launch_proved.so \
  --receipt replay-tv.json --artifacts replay-tv --solver-timeout-ms 10000
python3 test_native_contracts.py \
  --library build-04/rattle_softmax_launch_proved.so --receipt replay-native.json
python3 build_launch_guard.py \
  --source rattle_softmax_launch.rt --output-dir replay-build
```

Machine replay requires the checker, exact original ELF, Python 3, Linux x86-64,
`libz3.so.4` (recorded version 4.8.12.0), `nm`, `objdump`, and executable private
memory for mutation replays. It regenerates queries/disassembly; existing
receipts are evidence. Snapshot mode is development-only.

Source replay additionally needs `Lib.antt`, `SpecLib.antt` and pinned compiler,
core, profile and logic artifacts. Configure `RATTLE_GPU_COMPILER`,
`RATTLE_GPU_CORE`, `RATTLE_GPU_PROFILE`, `RATTLE_GPU_HOST_LOGIC`,
`RATTLE_GPU_CHECKED_LOGIC`, and `RATTLE_GPU_LOGIC_HASHES`; the build receipt records
their hashes and exact stage command arrays. Rebuilding may change bytes if
inputs change. The builder permits 12 GiB virtual address space and records RSS.

`machine-tv-05/` contains **19 files / 119,242 bytes**: six base queries, six mutant
queries, five disjoint case queries, one coverage query (18 SMT files / 100,131
bytes), and disassembly (19,111 bytes). The monolithic disjoint query is retained
for diagnosis; final acceptance uses the cases and coverage. The checker also
regenerates and solves division-safety obligations. Copying every query is not
required for replay; retain the final receipt, original ELF and checker hashes
for provenance.
