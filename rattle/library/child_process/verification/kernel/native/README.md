# Kernel pidfd_pid final-byte check

[check.py](check.py) checks the stated result and memory/register frame of
pidfd_pid from the exact Ubuntu 6.8.0-107-generic kernel image, and separately
from a captured runtime-code snapshot. It decodes bytes directly and builds
bit-vector/byte-array formulas for a restricted sequential x86-64 model.
Z3 checks all admissible initial states, not a sample of executions.

**This is a conditional proof of one small machine-code contract.** The
decoder, ISA model, Python runtime, solver and capture/provenance machinery
remain trusted. It does not prove the compiler, scheduler, concurrency,
signal delivery, interrupts, page tables, or the whole kernel. Native builds
still require --unproved.

## Selected build and actual layout

The accepted image SHA-256 is
81b31b1bec47f214537841200b476efac26a5ccae30c368f195cd44e802d470b,
and GNU build ID is bbbf5ec8b9278983e4ae04e8cdd7f47221aa3ee2.
The matching installed System.map is pinned by SHA-256
92678d18599535805b8bec06d64ea4e6b1656d5353c5660a06c51fc32477c010.
A different image or map requires review.

The checker parses the image's own BTF data. It finds struct file, BTF type
602, with size 232 bytes. Both selected fields have pointer types:

| Field | BTF member type | Bit offset | Byte offset |
| --- | ---: | ---: | ---: |
| f_op | 1166 | 1408 | 176 |
| private_data | 65 | 1600 | 200 |

These offsets are metadata inputs, not guessed from the assembly operands.
The decoded operands are then checked against an independent contract using
those offsets. The pidfd_fops address is resolved from the pinned symbol map.

## Contract and memory assumptions

For initial byte-addressed memory M, input file pointer RDI, and entry stack
pointer RSP, the required result is:

~~~text
RAX_out = load64(M, RDI + 200), if load64(M, RDI + 176) == pidfd_fops
          0xfffffffffffffff7, otherwise              // ERR_PTR(-EBADF)
~~~

The function must also return to the entry stack's return address, leave
RSP equal to its entry value plus eight, preserve RBX/RBP/R12–R15, and leave
memory equal to M except for the eight-byte scratch slot at entry RSP−8.
That slot contains the original RBP after the function completes.

The caller/environment contract supplies mapped, canonical, readable
memory for a 232-byte file region and valid writable stack memory from
RSP−8 through RSP+8. Their nonwrapping address intervals are disjoint from
each other and instruction storage. Relevant memory and code remain stable
during sequential execution. Valid-memory assumptions exclude faults;
this checker does not establish them from real kernel page tables or prove
absence of external writes. SMT arrays are total and do not themselves
establish mapped/canonical addresses or hardware fault freedom.

Loads and stores use little-endian bytes. Pointer/immediate values use
64-bit bit-vectors. The comparison immediate is sign-extended from the
decoded 32-bit encoding. The 32-bit XOR into EDI zero-extends into RDI.
Multi-byte NOPs have no data-memory read.

For tractability, a file load can be reduced to a load from initial memory
only after adding obligations that its nonwrapping interval is disjoint
from every preceding store interval. These are obligations checked at that
read edge, not extra assumptions. All stores remain represented in the
byte-array memory state. The final frame property checks their result.

Internal return targets are similarly obligations at the return edge,
before later branch constraints. They are not assumed from a shadow call
stack. The universal violation formula includes all such early-edge
obligations, preventing a bad earlier state from being hidden by a later
infeasible branch.

## Two different byte sequences

The on-disk function calls the actual on-disk __fentry__ body, which executes
ten NOP bytes and jumps to the actual one-byte return thunk. The checker
executes these helper bytes too; it does not replace them with an assumed
register-preservation contract.

The observed runtime body has been patched: its entry call became a
five-byte NOP and its two return jumps became direct RET instructions,
followed by unreachable INT3 padding. Its pidfd_fops comparison has the
same relocation as the captured kernel symbols.
The captured fentry/thunk bytes are not reachable from this patched body
and therefore contribute zero to that snapshot's covered-byte count.

All ranges below are half-open. Only decoded reachable instructions count:

| Variant | Byte offsets [start, end) from the named function entry | Bytes |
| --- | --- | ---: |
| On disk: __fentry__ | [0x00, 0x0f) | 15 |
| On disk: pidfd_pid | [0x00, 0x34) | 52 |
| On disk: __x86_return_thunk | [0x00, 0x01) | 1 |
| **On-disk union** | | **68** |
| Runtime pidfd_pid: first region | [0x00, 0x21) | 33 |
| Runtime pidfd_pid: second region | [0x25, 0x30) | 11 |
| **Runtime snapshot union** | | **44** |

The symbol envelopes and captured buffers are larger than some reachable
ranges. Alignment NOPs and unreachable trap padding are excluded.

The reference ELF has 23,068,672 .text bytes and 23,959,302 bytes across all
allocated executable sections. Against the latter on-disk reference size,
68 bytes is approximately 0.000283815% and 44 bytes is 0.000183645%.
These are byte-selection ratios, not percentages of whole-kernel semantic
correctness. The denominator is not a measurement of every currently
resident executable byte in the running system.

## Recorded validation

The final runs used Z3 4.8.12. Its executable hash was recorded as
c05be002097e2f2106efeeac03e58032e3f5cca10104f95d7a0ddc0bd3f907cb.

| Variant | Universal violation query | Reachable finite paths | Obligations in universal query |
| --- | --- | ---: | ---: |
| On-disk image | UNSAT | 2 / 2 SAT witnesses | 18 |
| Captured runtime snapshot | UNSAT | 2 / 2 SAT witnesses | 13 |

Both paths must be feasible; an inconsistent precondition cannot yield a
successful report. All control-flow paths must terminate within the
checker exploration budget, and unsupported instructions cause rejection.
The original byte sequences have no loops.

For each variant, seven independently changed byte sequences produced SAT
counterexamples: inverted type test, wrong error pointer, wrong fops
address, wrong fops field offset, wrong private-data offset, corrupt frame
restore, and incorrect RET stack adjustment. A separate unsupported-opcode
control was rejected by the decoder. Mutations occur only in in-memory
views; no kernel image or running kernel code is changed.

The output includes every SMT query, solver output, decoded instruction
bytes, exact covered ranges, obligation descriptions and summary.json.
Success requires the complete nominal/reachability/mutation query set.
Unknown, timeout, solver errors and changed inputs do not produce a
completed summary. A completed output directory cannot be reused.

## Reproduction and provenance

Run with Python 3 and an existing Z3 executable:

~~~sh
python3 check.py \
  --image /path/to/vmlinux-6.8.0-107-generic \
  --system-map /path/to/System.map-6.8.0-107-generic \
  --z3 /path/to/z3 \
  --output /path/to/new-disk-evidence
~~~

To check a supplied runtime capture, add
--snapshot /path/to/capture/receipt.json and use another new output
directory. The checker reads the captured files; it never opens kernel
memory. It checks the build/release, capture-utility hash, coherent
relocation, each recorded buffer's hash and its reported byte content.

[Capture utility](capture.py) is a separate read-only observation tool.
It accepts only the reviewed release/build and three fixed public kernel
text intervals. It uses ordinary permissions, reads the necessary kernel
metadata and exactly 68 bytes of selected code, and writes a timestamped
receipt. If access is denied it stops without changing permissions or
trying another memory interface:

~~~sh
python3 capture.py --output /path/to/new-capture
~~~

The reviewed capture utility hash is
3da45f450993757ba113b07c0d927a9cbe4f092cc2f1e83ee470c83a102ca006.
A capture receipt is an observation record, not independently authenticated
remote attestation. Hash/self-consistency checks do not prove that a
supplied receipt was honestly captured: the capture_source_sha256 field
is an assertion in that receipt, not authentication of its execution.
The genuine capture was separately observed during the working session;
a standalone validation still trusts the capture's origin. The observation
environment and capture implementation remain part of the trusted boundary.

Checker source, ELF, symbol map, solver executable, and any snapshot
receipt/buffers have before-and-after hashes in the completed summary.
The ELF, BTF and instruction data used in formulas are retained as
in-memory inputs; the map is parsed from the same bytes that were hashed.
Each SMT file is checked unchanged after its solver invocation. These
checks detect observed input changes; they do not prove an adversarial
filesystem could never replace and restore bytes between observations,
or validate the solver's dynamic dependencies.

The capture performs separate bounded reads; it is not an atomic snapshot
across the three ranges. Interpreting a captured byte vector as coherently
executed code also assumes no concurrent patching during its read and use.
The present runtime proof reaches only the pidfd_pid vector.

Two agreeing captures document the observed bytes at two times. They
do not prove continuous stability, absence of tracing/live-patch changes
between observations, or what every future invocation executes.

## Model references and remaining work

References for the byte encodings and architectural operations are the
[Intel architecture manuals](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html).
BTF parsing follows the format described in
[Linux BTF documentation](https://docs.kernel.org/bpf/btf.html), using the
kind/vlen encoding of the selected 6.8 build.

The restricted decoder and its instruction semantics are hand-written,
not independently machine-verified against a complete ISA formalization.
SMT success is therefore a proof relative to this model and the caller
contract. The next composition step must connect this contract to verified
callers, ownership/lifetime invariants and lower-level memory guarantees.
