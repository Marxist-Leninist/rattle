# Rattle softmax ELF validation on sm_75

The forward and backward profiles target [Rattle commit 6c3f76cd](https://github.com/Marxist-Leninist/rattle/tree/6c3f76cd/experiments/rattle-gpu-fp32-softmax-20261226). They use the image and scaffold digests from that commit's `receipts/rattle_emitted_meta.json` and the source digest from `SHA256SUMS.txt`. A new kernel needs its own reviewed profile.

## Reproduce offline

From this directory with Python 3.8+ and the Python package `z3-solver`, set `V1` to the directory containing the original `rattle_gpu_fp32_softmax.rt`. Use the original LF line endings.

```sh
python -B -O verify_elf.py "$V1/rattle_gpu_fp32_softmax.rt" --sweep
```

To compare the original emitted images too, append `--emitted-dir "$V1/out"` with `rattle_emitted_online_softmax_fwd.cubin` and `rattle_emitted_softmax_bwd_vjp.cubin` in that directory. The supplied result includes this comparison. A solver timeout or unknown result fails the check. Solver witnesses can differ between versions.

## Validate before loading

Use `from softmax_elf import checked_image` and pass `checked_image("fwd", fwd_bytes)` or `checked_image("bwd", bwd_bytes)` directly to the CUDA module loader. Validation requires immutable bytes and raises on failure. Avoid a second read of the file after checking it. The runtime check uses the Python standard library. The separate `assemble` helper accepts a zero-text scaffold and the corresponding Rattle output bytes. The test script never loads a CUDA module.

The offline reconstruction uses zero-text scaffold prefixes and suffixes from the two original images stored in `elf_envelopes.json`. Each 16-byte slot is independently packed from the LO, HI_BODY and CTRL24 literals. The checks enforce 41 body bits and at most 23 control bits, since shifting a 24th control bit by 41 would exceed the 64-bit high word. All 600 original slots meet this condition.

| Image | Half-open text interval | Symbols and metadata | Launch parameter widths in bytes |
| --- | --- | --- | --- |
| Forward | [2688, 9088) | 20 registers, 64 shared bytes | 8, 8, 4, 4, 4 |
| Backward | [2304, 5504) | 27 registers, 32 shared bytes | 8, 8, 8, 4, 4 |

The checker inspects ELF headers, section names and extents, executable flags, padding, program segments, symbol links, debug relocations, register and parameter records, constant bank size and initial contents, instruction offset alignment and shared memory. The program header table is also covered by a PT_LOAD segment in these files. The checker permits that exact arrangement. The NOBITS shared section contributes no file bytes. Digests cover the entire image, including metadata whose semantics are opaque.

## Scope of the result

For each concrete layout, a 64-bit bit-vector model maps slot index and byte-in-slot to `text_start + 16*slot + byte_in_slot`. Z3 checks that an in-domain write cannot escape the text interval, touch metadata, or fail to invert to the original pair. A second query rules out a missing text byte. The solver found counterexamples for each of three deliberate changes per image, covering a short stride, an extra slot and a shifted start.

Both original images matched the independent reconstruction. The tests rejected 33 targeted cases per image and a separate sweep flipping the least significant bit once at each of 16,960 byte positions across the pair. Some targeted cases overlap the sweep. The sweep exercises one bit per position.

The solver checks the address formula for the two concrete layouts. The Python verifier, upstream tables and digest pins, ELF interpretation and solver remain trusted. The checks provide no theorem about proprietary driver logic, instruction decoding, GPU execution, floating-point accuracy or speed. The replay establishes byte identity with existing Rattle output and does not compile or execute Rattle.

## Six warp-packed images

The additional profiles for `small.rt` use a distinct CUDA ELF version and omit the shared segment. `small_elf.py` pins the digest of `small_profiles.json`, checks the exact envelope bytes, and checks the instruction and image hashes. The ABI checks enforce each signature and a required block size of (256, 1, 1). The EXIT and SHFL offset lists must agree with the respective low 12 opcode bits in every slot. This is an encoding consistency check. The hardware decoder and driver remain outside the model.

Call `checked_small_image(entry_name, immutable_bytes)` from `small_elf` before loading each module. The entry name is the full kernel name such as `rattle_forward_32`. Reconstruct offline with `reconstruct_small(entry_name, source_bytes)` using the literal tables in `small.rt`. Pinning the output bytes does not authenticate any other logic in the supplied source.

```sh
python -B -O verify_small_elf.py --sweep
```

Add `--reference-dir build` when the six reference cubins from `make_kernels.py` are available. The supplied result includes that direct byte comparison. All six images matched across 392 instruction slots. There were 12 unsatisfiable address counterexample queries, 18 satisfiable address mutants, 216 rejected targeted changes or incorrect kernel pairings, and 22,256 rejected low-bit flips. The last two groups overlap. As with the original profiles, the model addresses the text insertion map only. Structural and ABI validation run as ordinary Python code. Keep the manifest, source and verifier together. A new assembler or edited kernel may emit different bytes and requires a fresh review of the recorded profiles.
