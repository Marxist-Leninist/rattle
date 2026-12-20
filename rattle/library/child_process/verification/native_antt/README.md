# Checked x86 normalization facts for the wait adapter

This directory checks selected native instruction facts in the pinned upstream
AnTT x86 semantics. The positive proof is accepted by the actual compiler's AnTT
checker. The reviewed image-binding step identifies six MOVSXD instructions,
totalling 18 bytes, in the current on-disk monitor executable.

This is an instruction-decoding and instruction-body result. It does not establish
a complete adapter execution, foreign-call refinement, machine-cycle theorem,
native program verdict, or proof of the deployed Linux kernel. The native build
still requires `--unproved`.

## What is checked

`src/Lib.antt` contains three universal instruction-body lemmas:

| Lemma | Checked statement |
|---|---|
| `movsxd32_64` | For every environment, working-register state, source register and destination register, the existing `X86.Insn.General.Move.run` for signed 32-to-64-bit extension returns exactly the state with the destination set to the sign extension of the source's low 32 bits. |
| `lea64` | For every environment, working-register state, destination and address operand, the existing LEA body returns the exact effective-address result required by the model, including its address-width truncation. |
| `mov32` | For every environment, working-register state and source/destination pair, the existing 32-bit MOV body writes the low 32 source bits and clears the destination's upper 32 bits. |

The conclusions are equalities to `Prog.ret (tt, updated_registers)`, not just
equalities of the destination value. They describe the complete working-register
record returned by the actual upstream instruction body, with no request or exit
in that body. There is no antecedent constraining the input values to a favourable
case. The redundant width conversions in the expected expressions are retained
exactly; no additional arithmetic law is assumed.

`src/Decode.antt` checks three particular encodings:

| Bytes | Decoded instruction |
|---|---|
| `48 63 ff` | `RDI := sign_extend_64(EDI)` |
| `48 63 f6` | `RSI := sign_extend_64(ESI)` |
| `48 63 c0` | `RAX := sign_extend_64(EAX)` |

Each decoder theorem holds for every `CpuModel` and both values of the APX and
segment-prefix dialect flags, with the dialect's mode set to `long64`.
It applies the upstream `decodes-move_extend` theorem and `Good.all`, after
checking both an explicit form-membership witness and an exact
`Form.bytes = some literal_bytes` equation. These witnesses prevent an empty
list of encodings from making the argument vacuous.

The selected-form route matters for RAX: the upstream encoder also offers the
shorter `48 98` CDQE encoding. The proof deliberately establishes the particular
`48 63 c0` encoding present in the candidate.

There are twelve new checked propositions: three body lemmas, three
form-membership witnesses, three concrete encoding equations and three decoder
theorems. This count is not a count of whole functions or completed compiler
passes.

## Exact candidate binding

The final receipt-bound build artifact is:

```
/mnt/geth-vol1/rattle-native-composition-20261220-bound-build/output/monitor
SHA-256 8c9105dd283c8dbe5e58f7ec78d5c9696b89cd08a24d06ada9e5333978f95131
```

The fresh build passed on 2026-12-20 at 02:31:19 UTC and is byte-identical to
the original candidate. The final lightweight binding was rerun against this
explicit artifact path. Its receipt is
`/run/rattle-native-antt-20261220/final-candidate-binding.json`, SHA-256
`5088049ca206fe675ff4723c53516a599557deb673bf95d92f8321ba5801dd17`.
The original binding receipt remains retained. `summary.json` records both
binding receipts and the current build receipt; the unchanged formal proofs
were not replayed for this path update.

The intervals below are half-open offsets relative to each named symbol:

| Symbol | Interval | Bytes | Role |
|---|---:|---|---|
| `child_process::rt_child_wait::adapter` | [57, 60) | `48 63 ff` | Normalize the descriptor argument. |
| `child_process::rt_child_wait::adapter` | [64, 67) | `48 63 f6` | Normalize the options argument. |
| `child_process::rt_child_wait::adapter` | [84, 87) | `48 63 c0` | Normalize the returned value. |
| `child_process::rt_child_wait` | [29, 32) | `48 63 c0` | Normalize the first argument in the caller wrapper. |
| `child_process::rt_child_wait` | [39, 42) | `48 63 c0` | Normalize the second argument in the caller wrapper. |
| `child_process::rt_child_wait` | [59, 62) | `48 63 c0` | Normalize the wrapper's returned value. |

Only these six MOVSXD sites are bound to candidate bytes. The LEA and MOV32 lemmas
are reusable instruction-body facts; this result does not count candidate bytes
for them.

`bind_image.py` takes an explicit ELF path and SHA-256. It obtains the symbol
addresses and file offsets from the ELF and recomputes instruction offsets from
a complete objdump listing. Every listing byte must agree with a contiguous,
complete partition of the corresponding symbol's bytes. It then selects exactly
the byte vectors proved in AnTT and records their disjoint interval union.

The binder requires the exact independently reviewed `Lib.antt` and
`Decode.antt` source hashes before assigning semantic labels to their theorem
names. A different proposition with the same name is refused. A newly built ELF
can be rebound without changing those theorem sources, provided the checked
instruction inventory remains the same. Changed inventory requires a new review.

The ELF reader, objdump association and Python binding code remain trusted glue.
The AnTT decoder theorem proves the meaning of the three byte vectors; it does
not prove this file parser or disassembler. These intervals are selected
instruction facts, not a proof that all six sites are reached in every execution.

## Inputs and acceptance

The pinned source revision is
`b4d6298002fa98be3ab9c9964f5569001f6ddb46`.

The checker binary is
`/opt/sg-private/rattle-toolchain-20261219/compiler`, SHA-256
`31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a`.

`check.py` verifies all 576 entries of the pinned x86/X86User model lock,
including the upstream copyright-header normalization, and adds the original X86
library to a private copy of the receipt-bound checked-logic cache. The model
lock SHA-256 is
`3dd021f176ea0ecf22189d20530a5b41eb5d8a5af84b26b17330c393381c3bcd`.
The check adds X86, not X86User; byte-verifying an X86User source file is not
reported as checking that library.

The successful upstream X86 check took 96.98 seconds and reported a child peak
RSS of 698,144 KiB. The final lemma check took 18.75 seconds and reported
575,920 KiB. Both were run serially under a systemd 2 GiB memory limit,
zero swap allowance and a 300-second unit limit; the checker subprocess has its
own 240-second timeout.

`check_lemma.py` copies the accepted model cache into a new private directory,
snapshots the complete lemma source directory, writes its tracked logic manifest
and invokes the actual `logic` command. It requires successful exit and a written
lemma interface, and records the complete output-cache fingerprint. It verifies
the checker, helpers, receipt, model sources, logic sources and lemma inputs
again after the run.

No `--axiom`, `--untracked`, slice, trial or proof-selection option is used.
The two new AnTT source files declare no new axioms. No replacement x86 interpreter
or handwritten instruction semantics is introduced.

The existing proof checker, its native primitives, the prechecked logic cache
and the adequacy of the upstream x86 model for real hardware remain trusted.
Hashes identify observed input bytes; they do not prove those components or
authenticate an arbitrary caller-supplied receipt. Before/after observations do
not exclude an adversary changing and restoring a file between observations.

## Reproduce on the recorded SG layout

The scripts use the recorded SG source/toolchain paths. Use fresh output
directory and unit names for each repetition. Preserve the original checked
inputs and do not rewrite their embedded source paths.

First run `check.py` under the recorded resource controls:

```sh
systemd-run --unit=rattle-native-antt-model-recheck \
  --property=MemoryMax=2147483648 --property=MemorySwapMax=0 \
  --property=TasksMax=32 --property=RuntimeMaxSec=300 \
  --property=KillMode=control-group \
  /usr/bin/python3 /opt/sg-private/rattle-native-composition-20261220/repo/rattle/library/child_process/verification/native_antt/check.py \
  --output /run/rattle-native-antt-20261220/model-recheck
```

After that unit finishes successfully, inspect and pin its `receipt.json`.
Then run `check_lemma.py` with that receipt and hash:

```sh
python3 check_lemma.py \
  --model-receipt /run/rattle-native-antt-20261220/model-check-v1/receipt.json \
  --model-receipt-sha256 a25b22e290bfe9f455e60cb01d63f6ff9d0a44f9dadb0804f83652efb2633c06 \
  --lemma-dir /opt/sg-private/rattle-native-composition-20261220/repo/rattle/library/child_process/verification/native_antt/src \
  --output /run/rattle-native-antt-20261220/lemma-recheck
```

Wrap that command in a new systemd unit with the same limits. The example pins
the retained successful model check; a new model run has its own receipt hash.

Finally, bind the candidate. The following uses the retained accepted proof:

```sh
python3 bind_image.py \
  --elf /mnt/geth-vol1/rattle-native-composition-20261220-bound-build/output/monitor \
  --elf-sha256 8c9105dd283c8dbe5e58f7ec78d5c9696b89cd08a24d06ada9e5333978f95131 \
  --proof-receipt /run/rattle-native-antt-20261220/decode-v4/receipt.json \
  --proof-receipt-sha256 f0f99720a18e5d9ddfe011057951f98878e8ed425f28b4b7cc2ea7fbe7cc0001 \
  --output /run/rattle-native-antt-20261220/rebinding.json
```

`negative.py` snapshots the accepted source and takes one required `--case`:
`wrong_sign_extension` changes the MOVSXD result's sign extension to zero
extension; `wrong_modrm_source` changes the RDI ModRM byte from FF to FE while
retaining the claimed RDI-to-RDI instruction. Each invocation uses a fresh private
output directory and the same tracked checker. Separate invocations prevent an
earlier module error from hiding the other control. For example, use the same
systemd limits around:

```sh
python3 negative.py \
  --proof-receipt /run/rattle-native-antt-20261220/decode-v4/receipt.json \
  --proof-receipt-sha256 f0f99720a18e5d9ddfe011057951f98878e8ed425f28b4b7cc2ea7fbe7cc0001 \
  --case wrong_modrm_source \
  --output /run/rattle-native-antt-20261220/negative-bytes-recheck
```

The retained observations are:

| Control | Genuine checker observation | Interpretation |
|---|---|---|
| Wrong signedness, in the earlier combined attempt `negative-v2` | Exit 1 at the `WaitAdapter` statement; the diagnostic compares the expected zero extension with the actual sign extension. It also reports a 200,000-step normalization limit. | The mutated proof term was refused. This is rejection evidence, not an independently checked counterexample or proof of the negated lemma. The combined harness correctly records `incomplete`, because the decoder module was not reached. |
| Wrong ModRM byte alone, `negative-bytes-v1` | Exit 1 in `WaitAdapter.Decode`; the encoding equation computes 254 as the mutated expected byte and 255 as the actual byte. The accepted body source is unchanged. | The selected concrete encoding equation was refused for the intended byte mismatch. |

The first negative setup attempt `negative-v1` stopped at the scratch-space
preflight, before checking a proof. It is not counted as a negative result.
All these observations and their separate receipt hashes are recorded in
`summary.json`. The positive proof and binding remain independently successful.

## Remaining composition boundary

These lemmas start at the decoded instruction body and its working registers.
The body facts alone omit fetch, execution-unit dispatch, CET/ENDBR checks,
RIP advancement, interrupt-shadow handling, instruction commit, fault delivery
and single-step traps. LEA's RIP-relative case uses the RIP supplied to the body
by the surrounding cycle.

The selected-site proof does not connect the adapter's stack stores and reloads,
stack-overflow branch, external call, return instruction, loader or actual live
mapping. In particular it does not prove that the arguments delivered to the
foreign function, its behavior, or the result delivered back to Rattle satisfy
a full foreign-call refinement theorem. Core typing and the final native/kernel
composition obligations remain separate.

The final positive sources are frozen. Failed development snapshots and logs are
retained separately. Identical payload files in three stopped failed prototype
caches were replaced by references to the retained successful model cache;
before/after content fingerprints agree and the recovery mapping is recorded.
That storage compaction is not a proof result.
