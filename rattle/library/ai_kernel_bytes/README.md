# Checked instruction bytes for AI kernels

**Version 2 is the reusable qualified package.** It supersedes the initial ZIP with SHA-256 `0784e8efd31f359b69df03310c0ee2145b629bbe8a2e5e36e6a2ce8afda50b0e`, which remains retained as history. The numerical source, specifications and native library are unchanged. The corrected build makes the theorem read the exact exported `.contracts` that an importing crate reads, rather than regenerating equivalent contract records from `--spec`.

This library connects two 64-bit instruction words to the exact bytes written into an array. It provides generic, total Rattle writers and reusable AnTT lemmas for little-endian decoding, array length, and preservation of every byte outside the write range.

The immediate use is native GPU instruction emission. Existing sm_75 emitters already have modeled instruction-semantics proofs, while their low-level output helpers mostly promise a returned position. This component adds the missing reusable byte-content contract. Existing emitters acquire this coverage only when they call the new writer and carry its postcondition through their own output contracts.

## Qualified result — 26 December 2026

All 11 requested build stages passed, including exported library contracts, theorem, typing and the native shared-library verdict. The independent native check passed **212,968 calls**. All four deliberately incorrect bodies were rejected at the unchanged byte-content or returned-position postcondition.

| Native check | Calls |
|---|---:|
| All 256 byte values, all 16 instruction slots, all 49 legal positions | 200,704 |
| Boundary word pairs at all legal positions | 7,056 |
| Seeded random words and complete initial buffers | 4,096 |
| Invalid positions, including maximum `uint64_t` | 88 |
| Sequences of overlapping writes | 1,024 |
| **Total** | **212,968** |

The single qualification index ranks admitted implementations at 100 and proof-refused implementations at zero. This is a correctness gate, with no speed or general-capability interpretation:

| Rank | Candidate | Qualification index | Outcome |
|---:|---|---:|---|
| 1 | Checked instruction-byte library | **100** | Proof, typing, native verdict and independent byte checks pass |
| 2= | Wrong first byte | 0 | Original byte-content goal refused |
| 2= | Wrong returned position | 0 | Original next-position goal refused |
| 2= | Swapped instruction halves | 0 | Original byte-content goal refused |
| 2= | Extra prefix write | 0 | Original byte-content goal refused |

Qualified source SHA-256: `89554d36d5257e73eb0ddefc7a51877aa4ebdd15cdac79bf7455501f68c1912e`.
Mathematical module SHA-256: `f64917cce0b4266be478ae43e17cede06195b4212c1716a6e2156699e8b597b1`.
Checked shared-library SHA-256: `b5e6209600ce3ed71bcd14e159c28839ce89ec86d532b7c70f2e4e3a30b397fb`.

## Reusable API

```rattle
pub fn write_le32<const N: usize>(out: &mut [u8; N], pos: usize, word: u32) -> usize
    requires { pos + 4 ≤ N }
    ensures next { result ≡ pos + 4 }
    ensures bytes { out.new ≡ store32 out.old pos word }

pub fn write_le64<const N: usize>(out: &mut [u8; N], pos: usize, word: u64) -> usize
    requires { pos + 8 ≤ N }
    ensures next { result ≡ pos + 8 }
    ensures bytes { out.new ≡ store64 out.old pos word }

pub fn write_instruction<const N: usize>(out: &mut [u8; N], pos: usize, low: u64, high: u64) -> usize
    requires { pos + 16 ≤ N }
    ensures next { result ≡ pos + 16 }
    ensures bytes { out.new ≡ store_instruction out.old pos low high }
```

The functions accept every valid array position, including unaligned positions and the final position where the complete write fits. The first eight instruction bytes encode `low`; the next eight encode `high`. All integer overflow, cast, indexing, termination and complete-array postconditions are proof obligations. No raw-pointer arithmetic occurs in the writers.

The separate demonstration export is:

```c
uint64_t rattle_write_instruction64(
    uint8_t out[64], uint64_t pos, uint64_t low, uint64_t high);
```

For `pos <= 48`, it writes exactly 16 bytes and returns `pos + 16`. For every other `uint64_t` position it returns zero and leaves all 64 bytes unchanged. Foreign callers must provide a valid, exclusively borrowed 64-byte buffer. This fixed-size export is a test and integration surface; the proved Rattle writers remain generic over array capacity.

## Mathematical library

`specs/InstructionBytes.antt` exposes five definitions: `store32`, `store64`, `store_instruction`, `load32` and `load64`. The storage definitions describe the complete output list with native list updates, so the functional contract includes untouched content.

Its ten proved lemmas establish:

| Writer | Length preserved | Bytes outside range preserved | Decoding |
|---|---|---|---|
| `store32` | `store32-length` | `store32-frame` | `store32-roundtrip` recovers every word below 2³² |
| `store64` | `store64-length` | `store64-frame` | `store64-roundtrip` recovers every word below 2⁶⁴ |
| `store_instruction` | `instruction-length` | `instruction-frame` | `instruction-low` and `instruction-high` recover the two words |

The frame lemmas cover every index before the write or at/after its end. The decoding lemmas require sufficient room in the array and the appropriate word bound. The definitions and frame laws are reusable independently of a particular GPU instruction set.

The implementation reuses `native.List` update/length/element laws. The existing upstream SIMD byte-conversion API and private SIMD `put` helper were inspected before writing this component. They remain unchanged; this component supplies a compact public bridge usable with the retained minimal core and gives full array-content and outside-range guarantees.

## Build and verification

The qualified standalone build uses the retained toolchain:

```sh
export RATTLE_VERIFIED_TOOLCHAIN=/opt/sg-private/rattle-verified-toolchain-20261226
python3 build_checked.py
python3 tests/verify_native.py
python3 tests/verify_mutants.py
```

The build driver pins the compiler SHA-256, uses the retained logical dependency hash manifest, and runs interface, codegen-interface, contracts, theorem, typing, bodies, export, native object generation, imports, shared-image linking and verdict stages. It retains `.rti`, `.rtc`, `.contracts` and `.rte` files for another Rattle crate. Object generation and verdict use `-O3 --no-fallback`. There is no `--unproved` build mode and no new axiom. The driver uses one compiler thread on one selectable CPU (`--cpu`, default 14), limits CPU time and permits 12 GiB of virtual address space because the optimizer reserves sparse tables larger than 9 GiB.

The affected theorem, typing and verdict stages were rerun against the exact own contracts, and all four original mutants were rerun. The native shared library remained byte-identical, so its existing 212,968-call receipt remains applicable. `build/import_composition.json` binds the final canonical dependency theorem to an actual importing LastKV emitter verdict. That is proof-interface composition evidence; the separate GPU qualification owns all device-accuracy and timing claims.

`BUILD.bazel` supplies the conventional library layout for the owner fork. The qualification path is the explicit retained-toolchain driver above; this work does not claim an additional Bazel build was executed.

The native test loads only the completed proved shared library after verifying its build receipt and hash. Its independent oracle is Python `struct.pack('<QQ', low, high)` and full-buffer comparison. It covers every legal position, all 256 byte values at all 16 instruction slots, boundary word pairs, seeded random initial buffers, overlapping writes, and invalid positions through the largest `uint64_t` value. It also decodes the written bytes with `struct.unpack_from`.

Negative tests alter executable bodies while retaining the original specifications and contracts: wrong first byte, wrong returned position, swapped instruction halves, and an extra write to the prefix. A successful negative check requires a proof refusal, not a native build of the broken candidate. Receipts retain each diagnostic and its hash.

## Trust boundary

The checked claims cover the Rattle functions, their MIR-level contracts, and the AnTT list/number lemmas. The native executable checks independently exercise the resulting host library. The verdict still trusts the compiler backend, linking, host ABI and the retained logical dependency base; it does not prove the final x86 bytes. Foreign-call pointer validity and exclusivity remain caller obligations.

This component does not prove a GPU ISA model, physical GPU execution, a full ELF/cubin layout, or an end-to-end training improvement. It does not retroactively extend the theorem of the earlier SwiGLU or LastKV emitter. Integration can replace their byte writer and strengthen each enclosing output contract, after which those complete emitters must be rechecked. No trainer, rental or SG service is changed by this package.
