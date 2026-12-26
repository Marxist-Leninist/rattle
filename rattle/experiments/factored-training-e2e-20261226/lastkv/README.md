# LastKV native sm_75 page mix: corrected and physically qualified

The final candidate mixes normalized outputs from two attention pages using **native Rattle-emitted GPU machine code**. It passed theorem, typing, O3 verdict and physical GTX1650 checks on 26 December 2026. No PTX or CUDA kernel compiler supplies the candidate kernel.

The original published candidate failed: its store observed only the first weighted term. The correction changes exactly **one cubin byte, offset 1901**, increasing the final FADD-to-store stall field from 4 to 15. The original failure remains retained and ineligible for ranking.

## Final identity

| Artifact | SHA-256 |
|---|---|
| Corrected source | `ed7d5e386f7f8824a454539c69a95a91dac1dec77b683ba8fa664d0d21cb5fe0` |
| Corrected emitter | `d201f52784ed815a8c7e6b06ea9ed1fbe2ca0e1b6db97f5d4dd0090e59660992` |
| Corrected cubin | `e7bf2d251cf4696a7b612fae096b02d8da005a4a78ef62ac9ca7947328c10150` |
| Compiler | `e3139e4e16e06c7e297405d232fd7d6b14137e4082320cf549ba79e213cd67ae` |
| Imported byte-writer theorem | `3856741ad5e9a8e78ac01699e0293aa34b8212942dd0ea2369da7ba113367f40` |

This preserves the separate LastKV CLI ABI: modes 0–3 are byte-identical, mode 4 emits the mix cubin, and mode 99 validates a launch packet. The distinct full-ISA/SwiGLU API and its qualified artifacts remain unchanged.

## Operation and domain

The entry `rgpu_tensor_f32` has ABI `(out*, x*, z*, a:f32, b:f32, n:u32)`. Each active thread computes `RN(RN(x*a) + RN(z*b))`, using two FMUL instructions and FADD. All threads share the scalar coefficients. The tested wrapper checks contiguous CUDA FP32 storage, matching input shapes, output capacity, finite coefficients and finite valid inputs. The Rattle guard checks launch bounds and alignment. Foreign callers still provide valid allocations and uphold ownership and concurrency requirements.

The attention wrapper derives stable weights from page maxima and masses and mixes **already normalized page outputs**. Empty pages take copy paths without reading missing storage. This is not full GPU softmax, unnormalized-accumulator merging, serving integration or a training benchmark.

The physical domain includes finite random values, signed zero, minimum/maximum subnormals, normal boundaries and maximum finite FP32, with finite separately rounded results. NaN and infinities in valid input storage are rejected by the wrapper. The tests do not establish exhaustive all-bit-pattern behavior or arbitrary overflow-producing coefficient pairs.

## Proof and byte binding

The corrected build passed theorem in 20.31 s, typing in 3.09 s and verdict in 4.51 s, with O3 and no unproved/fallback mode. Exact commands are in `out/corrected/build_receipt.json`.

`stage_corrected/LastKVSm75.antt` proves the complete 17-step sequential modeled program. In-bounds threads halt without a modeled fault and write the exact separately rounded expression at their own index. Out-of-bounds threads halt without writing or a modeled fault. The inherited machine quantifies over an arbitrary SFU specification, but this kernel uses no SFU instruction.

The encoders retain their earlier field contracts and additionally fix each complete 64-bit word, closing a reserved-bit gap. The actual `emit_insn` path calls `ai_kernel_bytes::write_instruction`, which proves all 16 array bytes and the untouched-byte frame. The final importing verdict accepts this real dependency use. Its canonical theorem reads its own exact exported `.contracts`; the host import image is regenerated for its exported ABI symbol.

The byte verifier binds all nine body word pairs to the emitted cubin and checks the exact one-byte correction. Four altered-source controls are rejected: FADD changed to FMUL, wrong coefficient, repeated first operand, and reverted stall field. The last is an exact-word/pinned-witness check, not a hardware-latency theorem.

The sequential model omits physical pipeline timing. The original failure demonstrates why device execution remains an independent gate. Only inherited `getchar` and `putchar` foreign assumptions are explicitly admitted; their return contracts do not prove stdout's byte trace. Array serialization is proved; emitted cubin content is independently checked. The axioms file explicitly retains backend, link, libc and image assumptions. No result proves the driver, physical GPU, allocation validity, concurrent execution or compiler backend correct.

## Physical result

Device: NVIDIA GeForce GTX1650, sm_75, 4 GiB, driver 595.91.07. It was idle before and after testing. No new rental or spend occurred, and the lease was released after evidence retrieval.

| Gate | Result |
|---|---|
| Bit-exact separate FP32 arithmetic | 53 cases, 222,839 values; PASS |
| Independent exact-rational spot checks | 345; PASS |
| Random-fixture subnormal inputs | 17,085 |
| Synthetic page attention | 180 cases, 7,605 output values; PASS |
| Native mix / empty-side copy | 116 mixes / 64 copies |
| Maximum absolute error vs FP64 full attention | `2.641407204073687e-7` |
| Determinism | 128 repeats; PASS |
| Bounds | Extra block and leading/trailing canaries; PASS |
| Invalid launch controls | 10 rejected |
| Invalid page metadata/storage | 5 rejected |
| NaN/+Inf/-Inf valid inputs | Wrapper rejection |
| Wrong-operand device mutant | Detected |
| Original stall-4 physical negative | Detected; produces only first term |

Historical 20,000-word CPU checks, 384 static bit mutants and five disassembly controls remain historical receipts, not GPU evidence. Existing fused mode 0 differs on 3,661 values and is ineligible for the same-arithmetic timing comparison.

## One combined ranking

The eligible arms use identical inputs, coefficients and separate FP32 arithmetic. PyTorch eager executes three operations. Each trial uses CUDA graphs with 16 operations, four replays and seven trials; medians are reported. Arm order alternates across sizes. Allocation, validation and host coefficient calculation are outside device timing. Raw trials and host-plus-device times are retained.

| Rank | Eligible implementation | Combined index |
|---:|---|---:|
| 1 | Corrected native Rattle | 100.00 |
| 2 | PyTorch eager separate mix | 35.48 |

The index is 100 times the fastest geometric-mean median time divided by each arm's geometric-mean median time over four equally weighted sizes: about 2.82× measured device throughput for the native kernel in this comparison.

| Elements | Native median, µs | Reference median, µs |
|---:|---:|---:|
| 128 | 1.5035 | 3.8275 |
| 4,096 | 1.4755 | 4.5500 |
| 65,536 | 3.5205 | 12.1450 |
| 1,048,576 | 87.3255 | 203.5550 |

This does not compare compiled fused CUDA, full attention, model quality, training or serving throughput.

## Reproduction

The private bundle contains exact source, contracts, theorem/typing objects, executables, cubins and raw receipts. `PUBLIC_ALLOWLIST.txt` selects the UTF-8 publication subset. Proof caches and the large shared logic tree are not duplicated.

Shared toolchain: `/opt/sg-private/rattle-verified-toolchain-20261226`; source commit `8320c3e803ed242f4a8eadffd26fbbf10d64704d`; manifest SHA-256 `a786a3448838e7c2995b8b5325793fed41adfdf1add9f5b3eda54a67f58cbef1`.

Canonical byte library: `/opt/sg-private/rattle-ai-kernel-bytes-20261226-v2`; `PACKAGE_MANIFEST.json` SHA-256 `4190045b3233b707b9b6afc78ab791096a8fc95bdb745c4d17f8f7744ce0c02a`.

```bash
export RATTLE_TOOLCHAIN=/opt/sg-private/rattle-verified-toolchain-20261226
export RATTLE_BYTE_LIBRARY=/opt/sg-private/rattle-ai-kernel-bytes-20261226-v2
python3 initialize_dependencies.py
python3 build_host_image.py corrected
python3 build_lastkv.py corrected
python3 verify_lastkv_encoding.py corrected
python3 proof_mutants_lastkv.py corrected
```

Use one checker at a time. Scripts cap virtual address space at 12 GiB. Object/import preparation supplies the host import table; final verdict recompiles checked MIR. For hardware reproduction, place the corrected emitter and receipt beside the GPU harness and its two reference helpers on an explicitly leased idle sm_75 device with the recorded environment. The harness re-emits and hashes the cubin before loading it. Existing reservation and no-spend rules apply.

`out/original`, `out/checked` and `device/original_rejected` retain the rejected bytes and their history. Only `out/corrected` plus `device/corrected_passed` identify the final qualification.
