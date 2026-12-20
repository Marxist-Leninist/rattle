# Verification coverage snapshot

[Updated core, native, libc and kernel results](RESULTS.md) include the
selected core theorem and [deduplicated counts](accounting/counts.json).
The original snapshot below describes the earlier checks at `a1fcbbde3`.

This snapshot records the evidence available on 20 December 2026.
**A whole-native or whole-system theorem has not been established.**
Compiler-wide and whole-system semantic proof percentages are **unavailable**
(`null` in the evidence ledger). Passing tests, solver queries and selected-byte
ratios do not supply those percentages.

The checked candidate executable has SHA-256
`8c9105dd283c8dbe5e58f7ec78d5c9696b89cd08a24d06ada9e5333978f95131`.
The kernel byte checks use the pinned Ubuntu 6.8.0-107-generic image with SHA-256
`81b31b1bec47f214537841200b476efac26a5ccae30c368f195cd44e802d470b`.
Upstream source checks use Linux v6.8 commit
`e8f897f4afef0031fe618a8e94127a0934896aba`; this is a separate source target.

## Named coverage counts

Each percentage below is a selection ratio with its own stated denominator.
It is not a semantic-correctness percentage.

| Measurement | Numerator | Named denominator | Ratio |
| --- | ---: | --- | ---: |
| C bridge reachable instructions | 161 bytes | 1,076 symbol bytes in the candidate's four exported C bridge functions | 14.9628% |
| C bridge selected symbol envelopes | 185 bytes | The same 1,076 C-export symbol bytes | 17.1933% |
| C bridge selected exports | 2 functions | Four exported C bridge functions | 50% |
| Kernel on-disk reachable instructions | 68 bytes | 23,068,672 bytes in the pinned image's `.text` section | 0.000294772% |
| Kernel captured-runtime reachable instructions | 44 bytes | The same pinned on-disk `.text` reference size | 0.000190735% |
| Upstream kernel selected source ranges | 223 lines | 11,084 lines in four pinned source input files | 2.0119% |

The C export denominator consists of `rt_child_spawn` (597 bytes),
`rt_child_wait` (164), `rt_child_stop` (294) and `rt_child_release` (21).
The 185 selected symbol bytes include padding and an unreachable failure call;
the reachable union is 161 bytes. The wait entry and iteration proofs overlap,
so their byte counts are unioned before counting.

The two kernel rows describe different byte representations and must remain
separate. Adding them would not give 112 distinct proved kernel bytes. Their
denominator is a named reference image section, not every executable byte
resident in a running system. The source-range count includes comments and
blank lines and measures extraction size, not full behavioral coverage.

## Non-overlapping instruction intervals

All intervals are half-open byte offsets **relative to the named function's
entry**. Absolute runtime addresses, relocation slides, boot identifiers and
capture blobs remain in private evidence.

| Target and representation | Function | Relative intervals | Union bytes |
| --- | --- | --- | ---: |
| Candidate C bridge | `rt_child_wait` | `[0x00,0x5d)`, `[0x60,0x87)`, `[0x90,0x9f)` | 147 |
| Candidate C bridge | `rt_child_release` | `[0x00,0x09)`, `[0x10,0x15)` | 14 |
| Kernel on disk | `__fentry__` | `[0x00,0x0f)` | 15 |
| Kernel on disk | `pidfd_pid` | `[0x00,0x34)` | 52 |
| Kernel on disk | `__x86_return_thunk` | `[0x00,0x01)` | 1 |
| Kernel runtime capture | `pidfd_pid` | `[0x00,0x21)`, `[0x25,0x30)` | 44 |
| AnTT selected native sites | `child_process::rt_child_wait::adapter` | `[0x39,0x3c)`, `[0x40,0x43)`, `[0x54,0x57)` | 9 |
| AnTT selected native sites | `child_process::rt_child_wait` | `[0x1d,0x20)`, `[0x27,0x2a)`, `[0x3b,0x3e)` | 9 |

The AnTT rows are a separate selected-instruction metric and are not added to
the C or kernel totals. They do not assert path reachability.

The C intervals have satisfiable instruction guards. Both finite kernel paths
have satisfiable witnesses. The patched runtime body does not reach the
captured fentry/return-thunk helpers; they contribute no runtime covered bytes.

## Evidence and its scope

The [AnTT instruction proofs](native_antt/README.md) contain twelve accepted
propositions using the pinned upstream X86 model: three universal instruction-body
facts, three form-membership witnesses, three encoding equations and three exact
decoding facts. The final binder matches six MOVSXD sites, totalling 18 bytes,
in two Rattle wait symbols. These are selected decoding/body facts, not a proof
of instruction reachability, the surrounding machine cycle or a full adapter.
The LEA and MOV32 body lemmas add no candidate-byte coverage in this result.

The [C byte validator](native_c/README.md) passed three universal queries:
release entry, wait entry, and one symbolic wait iteration. Initiation and
invariant preservation establish partial correctness for arbitrary finite retry
histories. Seven semantic mutations produced counterexamples for their intended
properties, and three structural controls rejected. The source interpretation,
decoder, ISA model and solver remain trusted, with explicit libc, loader,
private-stack, TLS and noninterference assumptions.

The [kernel byte validator](kernel/native/README.md) discharged 18 on-disk and
13 captured-runtime obligations. Each variant has a universal UNSAT result,
two SAT path witnesses, seven SAT mutation counterexamples and an unsupported
instruction rejection. These are conditional sequential `pidfd_pid` contracts.
A self-consistent capture receipt does not authenticate capture execution or
prove atomic observation, continuous stability or absence of concurrent patching.

The [kernel source checks](kernel/source/README.md) cover ten extracted bodies.
The `main` query discharged 159 properties and reached 10 selected outcomes;
`wait_contract` discharged 129 and reached 12. Eight mutations failed their
intended assertions. The queries overlap: 159 plus 129 is not a count of 288
unique kernel properties. Lower-level operations, including `do_wait` and signal
dispatch, have explicit contracts; their implementations are not proved here.

These results do not establish a composed theorem covering general compilation,
complete wrappers and FFI, libc, kernel scheduling, concurrency, interrupts,
signal delivery or hardware memory behavior. Source checks of upstream v6.8
also do not establish correctness of the distribution kernel's compiled code.

## Complete core theorem attempts

Every strict attempt supplied all 641 core proof files. There were no excluded
modules, slicing, proof selection, trial mode or added axioms. **No complete
core theorem or typing result was accepted.**

The original SG attempt was interrupted after 813.74 seconds when its scope
reached the 5 GiB limit and its cache consumed the available ordinary disk space.
Its return code was -15; it emitted no theorem-goal diagnostic.

Relocating the original core contracts was correctly rejected because they
tracked source paths on the original host. Fresh local interface generation
then passed at type depth 128, and fresh contracts passed at minimum depth 2
in 74.94 seconds. This dependency preparation did not prove core's theorem.

The complete theorem at minimum depth 2 then exhausted its 8 GiB virtual-address
limit after 160.11 seconds, at 4,857,593,856 bytes peak physical RSS.
A reviewed supervisor raised the virtual limit to 16 GiB while retaining sampled
RSS, host-memory and disk safeguards. Two genuine attempts stopped when host
available memory crossed the 1 GiB floor:

| Supervised attempt | Compiler time | Peak compiler RSS | Result |
| --- | ---: | ---: | --- |
| First | 3.43 s | 829,497,344 bytes | SIGTERM, no theorem verdict |
| Authorized retry after headroom recovered | 90.18 s | 4,069,638,144 bytes | SIGTERM, no theorem verdict |

The last retry reached 10,099,916,800 bytes of sampled virtual size, beyond the
old ceiling. Resource failures and a separate rejected launch preflight are
preserved in [core/attempts.summary.json](core/attempts.summary.json). They are
neither successful proofs nor logical counterexamples. No proof job or resource
watcher remains running from these attempts.

Interface, typing and actual runtime configuration remain at depth 128. The
contracts/theorem depth 2 follows the upstream minimum-depth semantics; it does
not select a subset of the core functions. The four documented unproved source
modules remain included. Their specific goals were not emitted by the
resource-limited runs.

The [composition ledger](COMPOSITION.md) identifies the remaining compiler,
foreign-interface, libc and kernel obligations. A completed core MIR theorem
would still need those connections before a whole-native verdict.

## Evidence fingerprints

These identify the complete private evidence records from which this public
summary was derived; the records' operational metadata is not reproduced here.

| Evidence record | SHA-256 |
| --- | --- |
| Final checked build | `a521b86fceba9dcf54e2f456f4dd9c67b4aec3c85847b83a27f9a123528ebb9f` |
| Final candidate C-byte receipt | `991081df9dbcef2fec70c838da6e1ffdce9574fb277a111a5651c58c08aa587c` |
| Kernel on-disk final summary | `4de456030527e8492d8c0fcc6883ddac2217df4370558342963a9bcaa8b2cae8` |
| Kernel runtime-capture final summary | `9d7470fcc0de9904eefaac5378cd677fd3dafbe9d97dfb2ce1bbfc90ccadc958` |
| Kernel source final summary | `e7b4ff2c050ca3008d01de522a60228f26c4f13e758d895771097e198efd7b27` |
| Final AnTT source-check receipt | `f0f99720a18e5d9ddfe011057951f98878e8ed425f28b4b7cc2ea7fbe7cc0001` |
| Final AnTT candidate binding | `5088049ca206fe675ff4723c53516a599557deb673bf95d92f8321ba5801dd17` |
| Checked-build input observations | `7791da45ad8931982f93cae9da7ee58008f6e434d72b6ff7fab7ae4dc94334c5` |
| Last strict core retry | `56d6d02ab5b5337e5f55153a49468eea94f07e449f9ffd5872daabd7388dcd42` |
| First strict core attempt | `6d7327d81ed4329b9bf498dd54b9326757ff9ae6d16e602e1735c2726493d87c` |
