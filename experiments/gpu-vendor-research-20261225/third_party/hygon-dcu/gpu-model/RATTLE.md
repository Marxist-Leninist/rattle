# GPU verification in Rattle: a design note

**None of this is implemented.** Nothing under [`rattle/`](../rattle/README.md) was changed for the GPU model, and the
Rattle compiler was not built on the machine where the model was written (it takes hours to build from source). This
note is written from the repository's README, its [threat model](../rattle/docs/THREAT_MODEL.md) and the layout of
`compiler/backend` and `logic/`, and from what [`dcu/`](dcu/CLAIM.md) has. It says how a kernel written in Rattle
could be run on the Hygon DCU K500SM with a proof, and what is missing on the way. Nobody has reviewed the design.

## What exists, and what is missing

Rattle verifies a program down to the bytes it runs on an x86-64 Linux machine. Contracts are written in AnTT, the
proofs are about MIR, and [the backend's theorem](../rattle/compiler/backend/refinement/README.md) carries them to the
executable for a program without foreign code. The proofs end at [a model of x86](../x86-model/README.md).

The GPU model under [`dcu/`](dcu/CLAIM.md) is the counterpart of that processor model for one compute device: an
AnTT model of the instructions a wave runs, of two memories, and of how the waves of a launch interleave, with
theorems that relate a code to a kernel written as an AnTT function. It is aimed at the K500SM and its instruction set,
gfx928: the names and the operands of the instructions are what the tools of DTK print, what each does was read from
AMD's ISA manual for CDNA2, and the registers a wave enters with are as the code object of gfx928 has them
([`SOURCES.md`](dcu/SOURCES.md)). It has been compared with a device as far as a test goes: the listings, the
compiler's code for the same kernels and the listings of one instruction each were run on a K500SM and, where the count
is made, left what the model allows ([`DEVICE.md`](dcu/DEVICE.md)). Between it and Rattle there is nothing:

- no way to write a kernel in Rattle;
- no compiler, verified or not, from Rattle to DCU code that anything here has looked at;
- no statement in Rattle's program logic of what a launch of many waves does;
- nothing on the host side: no model of launching a kernel, of waiting for it, or of how the device's memory meets
  the host's;
- no floating point in the model, and no kernel arguments in it.

## Three routes

They are in order of what they cost. Each can stop where it is and still be worth having.

### A. The kernel as a foreign call, with a contract that is proved elsewhere

A Rattle program on the host calls the launch of a kernel as it calls C today: as a foreign function, whose declared
contract is an axiom. The change is that the axiom would be discharged by a theorem in AnTT.

- **The kernel** is written by hand, as a listing in gfx928 assembly ([`dcu/asm/`](dcu/asm/)), which
  [`dcu/tests/gfx928.py`](dcu/tests/gfx928.py) reads into the instructions of `Dcu.Insn`
  ([`dcu/antt/Dcu/Examples/Code`](dcu/antt/Dcu/Examples/Code.antt)), and as an AnTT function: what a wave asks of the
  memory ([`Examples/Kernels`](dcu/antt/Dcu/Examples/Kernels.antt)). That function is the specification.
- **The theorem** says the code is the specification ([`Theory.Vadd`](dcu/antt/Dcu/Theory/Vadd.antt) does, for the
  lane 0 of any wave at any place below `2 ^ 30`). A theorem that a launch of the code leaves what a launch of the
  specification leaves, on any memory of the model, carries it to the whole launch
  ([`vadd-code-leaves`](dcu/antt/Dcu/Theory/Vadd.antt)).
- **The contract** that Rattle assumes of the foreign call is then: once the launch and the call that waits for it
  have returned, the device holds what the AnTT kernel says, and the host sees those words in the buffer it passed.
- **The status of the result** is the same as that of Rattle's own theorems: true of a model, and of the device only
  as far as the model is the device.

What it needs beyond `Dcu`:

1. A way for Rattle to take an AnTT theorem as the contract of a foreign function. `logic/foreign` treats the
   declared contract as an axiom; whether an AnTT proof can stand in for the axiom is the first thing to find out.
2. A statement of the launch for every kernel, place and fuel: the holes
   [`run-*-code`](dcu/stated/README.md#1-the-code-of-each-kernel-is-its-kernel) and a proof that every run of the
   launch ends. For a straight-line kernel like `vadd` this is within reach; for one with a branch it is not done.
3. A relation between Rattle's heap and the model's memory: a slice of words in a Rattle proof, and the same words
   at places in `Dcu.Memory.Mem`, under a fence of system scope.
4. On the device side, that the code put into the code object is the code in `Examples/Code`: the listing assembled
   by the tools of DTK, and the code object read back beside it. Trusted. The listings were written by hand in the
   syntax the tools print, and were assembled for a run on a card wrapped by
   [`dcu/tests/device/gen.py`](dcu/tests/device/gen.py), not as they stand.

This route verifies nothing about how the kernel was written. It verifies that one kernel, at one place in one code
object, is what its AnTT specification says, for every launch.

### B. Kernels in a Rattle dialect, compiled by any compiler, checked after the fact

The kernel is written in Rattle: a function over words and slices, with a contract in AnTT, that the Rattle compiler
checks as it checks any function. It is compiled for the DCU by DTK's compiler, or by any other. The proof is made
after the fact, for the code object that came out: **translation validation**.

- **The specification** is the kernel function's MIR semantics, read as an AnTT function of one work-item: what the
  `i`-th lane reads, computes and writes.
- **The code** is the code object's, read back into the instructions of `Dcu.Insn`. The instruction set is the
   integer instructions of gfx928 as far as the model goes. Of the 30,981 instruction lines of the gfx928
   disassembly there was at hand, the model reads 64.9 % and refuses the rest by name, and 84.8 % of what the
   compiler makes of the model's own eleven kernels written in HIP
   ([`SOURCES.md`, section 6](dcu/SOURCES.md#6-the-census)): operands of 64 bits, loads and stores of more than one
   word, and floating point are most of what it lacks, and what a compiler for DTK makes of a kernel has most of it.
- **The check** is that the code is the specification: by computation where the kernel is small enough, and by a
  theorem at every place and every fuel where it can be had. For a straight-line kernel that is `Theory.Straight`.
  For a kernel with a loop it needs a rule that is not written: find an invariant, show that the code keeps it, and
  cut the loop with `straight-cut`.

What it needs beyond `Dcu`:

1. A reading of the kernel subset of MIR as an AnTT function. The subset is small: words and slices, no allocation,
   no call, no panic.
2. A disassembler from DTK's code object to `Insn`. Trusted, unless it is verified; small enough to consider. What
   there is reads what the disassembler of DTK prints ([`gfx928.py`](dcu/tests/gfx928.py)); nothing reads the code
   object itself.
3. Kernel arguments. `State.entry` has the registers as the code object of gfx928 has them, but no kernarg segment:
   `s[4:5]`, where its pointer would be, hold 0, and a kernel of the model takes its places as constants of its code.
4. Theorems for a branch, for a cut of EXEC and for a loop. These are the proofs the [`stated`](dcu/stated/README.md)
   folder names as missing.
5. The same relation to Rattle's heap as in A.

This route verifies Rattle-written kernels without verifying a compiler. It verifies each code object once, at
compile time, and the compiler can change freely.

### C. A verified backend for the DCU

`compiler/backend` gains a target that emits DCU code from MIR, with a refinement theorem from MIR to `Dcu.Exec`, as
the x86 backend has one to the x86 model. This is the only route whose theorem holds for every kernel at once.

It needs everything of B without the disassembler, and more: a concurrent program logic for a weak memory, since a
launch is many threads over one memory that each may see differently, and whether Rattle's program logic has a
reading for that was not examined; the model's instruction set grown to what a compiler chooses, with floating point;
and the model validated first, because a theorem from MIR to a model that is not the device verifies nothing on the
device.

## What `Dcu` brings to each

| | A | B | C |
|---|---|---|---|
| A model of the instructions a kernel runs | yes, 26 forms of gfx928 | yes, too few for a compiler's output | too small |
| Two memories, and the running of a launch | yes | yes | yes |
| A theorem from code to an AnTT kernel | straight-line, one lane | the same, and loops are missing | the same |
| A theorem from a kernel to a launch, on any memory | yes (`Theory.Launch`) | yes | yes |
| The entry state as the ABI makes it | as the ABI has it, but no kernel arguments | **kernel arguments missing** | **missing** |
| The relation to Rattle's heap | missing | missing | missing |
| A concurrent program logic | not needed | not needed | **missing** |
| The meanings of the instructions | AMD's manual for CDNA2; Hygon publishes none | the same | the same |
| Compared with a device | eleven kernels on one card, by test ([`DEVICE.md`](dcu/DEVICE.md)), and 22 forms of the 26 one instruction at a time; the other four, and the memory beyond those kernels: **missing** | the same | the same |

## An order to go in

1. **Compare the model with the card.** The instructions are read from AMD's manual for CDNA2
   ([`SOURCES.md`](dcu/SOURCES.md)), the target being the K500SM. Begun: eleven kernels, by hand and as the compiler
   makes them, were run on a K500SM beside the model and left what it allows, and 22 forms of the 26 were asked of the
   card one instruction at a time and left what it allows ([`DEVICE.md`](dcu/DEVICE.md)). Not
   done: the other four forms one at a time, and `andn`, which the assembler does not take; anything with a loop, with
   many lanes at work or with an argument; the six places where the card is not as the model, which the model keeps as
   it is; and what its memory promises, which no document at hand says. Every theorem here is about a model of another
   chip's instructions, which eleven kernels and fifteen listings of one instruction were tried against.
2. **Prove what A needs**: `run-*-code` at every place for a straight-line kernel, and that every run of its launch
   ends. [`stated`](dcu/stated/README.md) says what each takes.
3. **A in Rattle**, for `vadd`: a foreign call whose contract is an AnTT theorem. One kernel, one slice, one proof
   on the host that uses it.
4. **B**, for integer kernels with loops: the disassembler, the MIR reading, and the loop rule.
5. Floating point in the model, validated against the device's; then C, if it is still what is wanted.

## What would be trusted, at the end of each route

- **A**: the AnTT checker and the native arithmetic; the definitions of `Dcu`; the assembler from `Insn` to the code
  object; that the device is as the model says. The kernel's code is trusted to be the one that was proved.
- **B**: all of A, and the disassembler, and the compiler only through what the check finds of its output.
- **C**: all of B without the disassembler, and the backend's theorem, and the program logic's soundness for a weak
  memory.

In none of them is anything proved of a device. The step from the model to the DCU is the same kind of step as
Rattle's from its theorems to x86 and Linux: tested, not proved.
