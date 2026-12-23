# Freestanding entry and multi-target verification boundary (experiment)

Pinned fork main: `cdd74814189c2b24d1c4ccb28800c5e6cca530b6`. This is additive and opt-in. It changes neither the default compiler nor any production machine.

## What is implemented

- **Target gate**: a narrow little-endian ELF64 fixed-address, low-memory identity-mapped freestanding image profile for x86-64 and AArch64. It rejects wrong machines, dynamic linking/special headers, writable+executable segments, invalid segment bounds, nonidentity mapping, overlapping pages and non-file-backed executable entries. This is intentionally *not* a general ELF validator, an instruction-set compatibility gate, or a theorem. It neither maps nor executes the image.
- **Entry shim**: a real 15-byte x86-64 assembly adapter from a deliberately non-SysV boot convention (argument in R12) to a conventional SysV integer argument in RDI. It clears DF, aligns RSP, calls a declared core entry, and traps on an unexpected return. Check exact stub bytes, rel32 call destination, the selected RX segment, and the artifact digest. The linked placeholder core is just RET, not Rattle output. No bootloader or privilege transition is implemented.
- **Portable stack contracts**: actual Rattle `stack_contract.rt` using explicit u64 (not usize) and a bounded 32-bit address range to avoid silently relying on a 64-bit host. It expresses alignment overhead, return-address storage and remaining capacity. The proof-trial wrapper is provided; actual proof generation and checking remain undone because the compiler was not present.
- **Target verdict identity**: `target_identity.py` canonically binds a target, source contract, compiler, backend, ISA model, environment model, ABI, dependency contracts and final binary digest. A changed target or any changed digest invalidates the identity. This is a cache/provenance identifier, **not proof validation**. It cannot authenticate a supplied digest or certify any verdict.

## Tests

Run from this directory:

```sh
python3 -B test_target_gate.py
python3 -B target_identity.py
python3 -B native_fixture.py  # Linux x86-64 with binutils, anonymous memfd only
```

Actual Python 3.12.16 execution: 3 accepted cases, 33 rejected cases, 21,760 stack arithmetic cases, including a real userspace /bin/true negative, and 4 identity test groups (all 8 digest fields and 3 other targets checked). Test input images include synthetic AArch64 and x86-64 fixtures, malicious/malformed **structural** edge cases, and mutated handoff bytes. The tests execute checks against these bytes only.

Actual GNU as/ld 2.44 native fixture linked in anonymous memory; objdump decoded CLD, MOV R12 to RDI, AND RSP,-16, CALL core_entry, UD2. Admission found one file-backed RX load and _start=0x100000, core_entry=0x10000f, SHA256 21da54f2c4cd5235c2dd46a05fdc2537b3b7dd628f27b4441e2dcdc7a32ab4a9 (build-tool-dependent). Incorrect core address and AArch64 classification of this real x86 artifact rejected. The fixture is not executed. No AArch64 toolchain was available.

Rattle trial using compatible compiler + checked core cache (adapted from the fork's already used proof helper):

```sh
RATTLE_BIN=/path/to/rattle RATTLE_PROOF_SOURCE=/path/to/compatible/rattle/tree \
RATTLE_CORE_CACHE=/path/to/checked/core/cache python3 -B prove.py
# After completing the generated obligations:
RATTLE_BIN=/path/to/rattle RATTLE_PROOF_SOURCE=/path/to/compatible/rattle/tree \
RATTLE_CORE_CACHE=/path/to/checked/core/cache python3 -B prove.py --proof /path/to/Lib.antt
```

No theorem or typing receipt is claimed until those steps run and succeed. The wrapper and Rattle source were not run through Rattle here. Neither Python parity nor binary admission is a replacement for this.

## Kernel boundary and proof design

Existing Rattle `asm fn` is deliberately restricted to ordinary arguments, caller/callee saves, and bounded frames; it cannot use this boot convention or directly provide a boot/interrupt ABI. Keep that sound boundary intact. Do not hide kernel entry or interrupt handlers inside an ordinary proved asm fn. Add a separate **machine-entry contract**, where the initial state contains privilege mode, mapped regions, register assumptions, stack availability, effects permitted and environmental transitions.

For the fixture, assume: long mode already entered; the image and writable stack mapped; R12 contains the boot argument; no overlapping memory; one CPU, no interrupts/NMI/asynchronous memory changes; the caller's stack top and capacity meet `stack_contract.rt` and all actual callee requirements. A correctly aligned pre-call RSP becomes RSP mod 16 = 8 after the call. Budget must include red zone, frame, stack spills, nested calls and all backend requirements, not just function locals. Neither the image gate nor the arithmetic model verifies page maps, permissions on the running processor, stack exhaustion, CPU feature compatibility or that the actual called function obeys SysV. UD2 is an exceptional stop, not a verified safe halt. Do not boot this fixture.

The existing [bare x86 model](../../../x86-model/README.md) already provides decoder, memory ordering, paging and interrupts in Lean/AnTT; its UserMachine is the **Linux userspace** layer. The [machine claim](../../../x86-model/x86/docs/CLAIM.md) names platform assumptions and warns that emulation of Linux is not a correctness proof of Linux. The next mechanized step is a local simulation proof of the 15-byte shim in the bare x86 state, under a specified loader/stack environment. Next compose a compiled core proof, only once a freestanding target emits code with no Linux runtime/syscalls and its backend theorem targets that bare model. IRQ entries, paging effects, privilege changes, MMIO, DMA, concurrency, interrupt stack switching and real hardware configuration require separate contracts. This experiment adds no such theorem.

## More targets: fail closed, quantify where possible

The [language reference](../../docs/REFERENCE.md) only accepts `#![targets("x86_64-linux")]`; without an explicit target attribute it still only compiles for Linux, but its goals must accommodate 32-bit usize. [Assembly conventions](../../logic/assembly/README.md) also encode x86-specific assumptions. Use existing `ThisTarget` quantification to prove pure crates over an explicit abstract target descriptor (word width, endian, alignment, layouts and capabilities). Keep OS/ABI-specific contracts out of pure crates. Require a separate lowering/ABI/environment-model theorem for each concrete target. Use the canonical identity for each linked theorem/verdict, with explicit target and digests; do not use a Linux verdict for a bare-metal image or a 64-bit layout proof for 32-bit merely because source text is identical.

| Target | Source-level arithmetic | Artifact admission | Full compiler/target theorem |
|---|---|---|---|
| x86_64-linux | candidate source, proof pending | not this gate; existing upstream Linux tools | upstream scoped Linux path unchanged; this experiment does not recheck it |
| x86_64-bare-none | same candidate | synthetic + real linked shim, not executed | absent |
| aarch64-bare-none | same candidate | synthetic structural fixture only | absent |
| aarch64-linux | same candidate | no checker for Linux here | absent |

Add target descriptors before accepting new frontend target strings. Thread target selection into interface/codegen/cache identity, enforce dependency target intersections, build an OS-neutral runtime, then target-specific machine-code emitters and linking. The proof chain must include a model for each ISA and environment, which cannot be obtained by changing an ELF machine field. AArch64 requires a new processor model/backend or externally checked refinement; this branch does not add one. The existing [Boros legacy CPU compatibility work](https://github.com/Marxist-Leninist/rattle/tree/experiments/boros-i5-native/experiments/boros) and [hosted Count13 prototype](https://github.com/Marxist-Leninist/rattle/tree/experiments/i5-hosted-count13/rattle/experiments/i5-hosted-count13) are useful precedents: explicit ISA gate, isolated opt-in lane, and separate formal/native evidence, not transferable proofs.
