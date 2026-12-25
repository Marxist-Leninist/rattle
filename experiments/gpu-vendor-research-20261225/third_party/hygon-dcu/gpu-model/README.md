# The GPU model: a Hygon DCU compute device in AnTT

This folder is an extension of the Rattle repository. It holds a formal model of a GPU compute device, written in
AnTT for the Hygon DCU K500SM, together with kernels that are checked and proved against it. Its instruction set is
the integer part of gfx928, the instruction set of that card. The names and the operands are what the tools of DTK
print, and what each instruction does was read from AMD's ISA manual for CDNA2, as Hygon publishes no ISA manual that
this work could find; the memory models are not from any document. The model was then tried on the card: its listings,
the same kernels as the compiler of DTK makes them, and sixteen listings of one instruction each were run on a K500SM,
and every line the card left, where the count is made, was one the model allows ([`dcu/DEVICE.md`](dcu/DEVICE.md)).
That is a test of eleven kernels and of fifteen listings of one instruction, not a proof, and in six places the card is
not as the model. It is not part of Anthropic's release, nothing under [`rattle/`](../rattle/README.md),
[`antt/`](../antt/README.md) or [`x86-model/`](../x86-model/README.md) depends on it.
[What is checked and what is not](dcu/CLAIM.md) is written down separately, and
[what is taken from where](dcu/SOURCES.md); read them before relying on anything here.

> [!WARNING]
> Every statement here is a statement about the model. The model's instruction set is gfx928's by its names and its
> operands, but its meanings were read from AMD's manual for another chip, and its two memory models were written
> from public descriptions of the HIP/ROCm memory model. The one comparison with a device
> ([`dcu/DEVICE.md`](dcu/DEVICE.md)) is a test of eleven kernels and of fifteen listings of one instruction each on one
> card, not a proof. A theorem here says what the model does, not what a DCU does.

## What is here

| Folder | Contents |
|---|---|
| [`dcu/antt/`](dcu/antt/README.md) | `Dcu`, an AnTT library: the instruction set, a wave's state, the interpreter, two memories, the running of a launch, kernels and their code, and the proofs. 38 modules, 615 declarations, checked clean |
| [`dcu/asm/`](dcu/asm/) | The code of the twelve kernels with code, as listings in gfx928 assembly, and sixteen listings of one instruction each (`u-*.s`), which [`units.py`](dcu/tests/units.py) makes. Written in the syntax the tools of DTK print, by hand or by that file; none is the output of a compiler |
| [`dcu/stated/`](dcu/stated/README.md) | Ten statements against `Dcu` whose bodies are holes: what the model is for, type-checked and not proved |
| [`dcu/tests/`](dcu/tests/negative.py) | Negative tests: 175 changes to the model, each of which must make the checker refuse a claim or a theorem; [`auditprobe.py`](dcu/tests/auditprobe.py), the 16 changes an audit made up on its own; [`gfx928.py`](dcu/tests/gfx928.py), which reads a listing into the instructions of the model and refuses the rest; and [`asmcheck.py`](dcu/tests/asmcheck.py), which holds the code module to the listings; and [`units.py`](dcu/tests/units.py), which makes the listings of one instruction each, their lines for the harness and the lines of their claims |
| [`dcu/tests/device/`](dcu/tests/device/README.md) | What runs the model on a card with DTK: a runner, the wrapper that makes a listing into a code object the tools take, the same kernels in HIP for the compiler, the launches, and what the last run printed |
| [`dcu/CLAIM.md`](dcu/CLAIM.md) | What is checked and what is not: the claims, the assumptions, the trusted base, the limits |
| [`dcu/SOURCES.md`](dcu/SOURCES.md) | What the model takes from where: the K500SM and gfx928 as the records of runs on the card show them, AMD's ISA manual for what the instructions do, and what is an assumption |
| [`dcu/DEVICE.md`](dcu/DEVICE.md) | What a K500SM said: the listings, the compiler's code for the same kernels and the listings of one instruction each on the card, what a wave holds at its entry, where the card is not as the model, and what the run does not show |
| [`RATTLE.md`](RATTLE.md) | How GPU verification would reach the Rattle language. A design note; none of it is implemented |

## How to check it

Build the checker first ([from source](../antt/README.md); on Windows,
[`tools/windows/setup_checkout.py`](../tools/windows/setup_checkout.py) prepares the checkout). Then:

```sh
cd gpu-model/dcu/antt && antt check --no-cache Dcu          # 38 modules, 615 declarations admitted, none rejected
cd gpu-model/dcu/stated && antt check --allow-holes --no-cache src   # exit 0: ten holes, listed
                           antt check --no-cache src                 # exit 1: the same ten refused
cd gpu-model/dcu/tests && python -I units.py                  # 16 listings, 3 files for the harness, 32 lines of claims: the same
                           python -I -B asmcheck.py          # 28 listings, 28 lists in the module: the same
                           python -I -B negative.py         # 175 of 175 mutations refused; ALL GOOD
                           python -I -B auditprobe.py . /path/to/antt   # 0 of 16 changes missed
```

`negative.py` takes the checker to be `antt` on `PATH`, or what the variable `ANTT` names. `auditprobe.py` takes its
path for its second argument. Both copy `Dcu` to a temporary folder for each run and change nothing in the tree.

On a machine with a K500SM and DTK 26.04, which the rest does not need:

```sh
cd gpu-model/dcu/tests/device && sh run.sh     # 66 kernels run on the card, 0 in error, 0 outside what the model allows
                           sh apart.sh         # 24 kernels run, 0 in error, 11 outside: the finding
```

That runs the listings, the compiler's code for the same kernels and the listings of one instruction each on the card
and holds what it left to the lines the model allows ([`dcu/DEVICE.md`](dcu/DEVICE.md)). `apart.sh` runs, apart from the
count, the batches whose `OUTSIDE` is the finding: the listings without the waits after the loads, and one listing of
one instruction that meets a cache of the card the model has not.

## The model in one page

A **wave** is what a compute unit runs: 64 work-items, its lanes, in step. A wave's **work** is a program with a
request of the memory at each fork (`Base.Prog`): a load, a store, an atomic, a fence, or coming to and leaving a
barrier. One request is one step of a wave, so between two requests of a wave any other wave may run.

- **`Base`**: 32-bit words with the operations the instruction set has (`Word`), the requests a wave can make and what
  each answers (`Event`), and work as a program (`Prog`).
- **`Insn`**: 26 instruction forms: the integer instructions of gfx928, as far as words go, each standing for one
  instruction or for a family that mean the same. The syntax is the tools of DTK's; what each does to words, to `scc`,
  to VCC and to EXEC is what AMD's ISA manual for CDNA2 says of it ([`dcu/SOURCES.md`](dcu/SOURCES.md)).
- **`State`**: what a wave holds: its place in the code, scalar and vector registers, EXEC, VCC, SCC, and the phase of
  its barrier. `entry` is the wave as a launch makes it, with the registers as the code object of gfx928 has them:
  `s[6]` the number of the work-group, `v[0]` of each lane its work-item id. A card was found to make a wave so, and
  to put more in `s[0:5]` than the model does ([`dcu/DEVICE.md`](dcu/DEVICE.md#7-what-a-wave-holds-at-its-entry)).
- **`Exec`**: what each instruction makes the wave ask of the memory (`meaning`), and how a wave runs a code (`run`).
- **`Memory`**: two memories. `Interleave` takes effect at every request, for every wave, in the order of the turns.
  `Scoped` is written to be as weak as the scopes of a device: device memory is every work-group's, and the share is
  each work-group's alone; a write is its lane's own until a fence or a barrier shows it to the work-group, and the
  work-group's until a fence of system scope shows it to every wave; a write may also make its way by itself, at any
  time or never, so the memory answers a read in every way that lets. An atomic answers as one that first shows what
  its wave wrote to every wave, and as one that shows nothing. `Running` runs a launch on a memory in every order of
  the waves and in every way the memory answers, for a given number of steps.
- **`Examples`**: kernels as requests (`Kernels`), the same kernels as code (`Code`), read out of the listings of
  [`dcu/asm/`](dcu/asm/) by [`gfx928.py`](dcu/tests/gfx928.py); what the checker finds that each leaves on each memory
  (`Checked`, `Compiled`), what single requests take from the memory with scopes (`Asks`), the atomics (`Atoms`), the
  measures the claims are written with, held to it (`Measures`), and the listings of one instruction each, with what
  each leaves (`Units`).
- **`Theory`**: what is proved for every code, not found by running: the interpreter's lemmas (`Interp`), what the
  entry state holds (`Entry`), that the instruction set runs the code of any straight-line program for one lane as the
  program says, at every fuel (`Straight`), that a wave whose load names no word is stuck for good (`Lost`), and that
  the code of `vadd` and of `sb` is those kernels (`Vadd`, `Sb`).

## Three kinds of "verified"

1. **Computed claims.** 247 declarations state an equation between fixed values, with no variable in it, and have
   `refl` for their whole body. The checker evaluates both sides and finds them equal: for a launch, it runs every
   interleaving of the waves up to the fuel and compares the words left in memory. To each kernel and memory there
   are two: one says which words the runs that ended left, and one (`-ends`) that every run ended within the fuel.
   To each listing of one instruction there are two as well, for its one wave.
   These are exhaustive tests of fixed cases, bounded by a fuel where there is a fuel, not proofs about every kernel
   or every input.
2. **Proved theorems.** 117 declarations, 113 of them in `Theory`, hold for every code, every place and every fuel:
   for example `straight-cut` says of any straight-line program for one lane that the instruction set runs its code
   exactly as the program says, wherever the wave starts and whatever the memory holds. 44 theorems are proved by
   `refl` as well; what tells a theorem from a computed claim is its statement, not its proof term.
3. **Stated.** [`dcu/stated`](dcu/stated/README.md) holds ten more statements, type-checked against the model, with
   holes for bodies. The checker refuses them; nothing may use them.

## What was found while validating

The negative tests were written to find claims that say less than they seem to. Their findings changed the model or
the claims:

- **The fuel.** A wave that runs out of fuel is `stuck`, and so is a wave that cannot go on. Nothing said that such a
  wave has not *ended* its kernel; the memory took it for one only because `stuck` and `ret` happened to differ. The
  theorem about straight-line code is now stated at every fuel, and says that the cut is never the end of the kernel
  (`straight-cut`, `straight-unended`).
- **Writes held back at the end of a kernel.** The memory with scopes let a write that a wave still held when its
  kernel ended never land. No claim noticed: every kernel ended with a fence of system scope. The kernel `plain`, which
  writes and ends, found it, and the model now lands all that was written, in every order.
- **Eight of 22 changes to the memories and to the running of a launch that nothing noticed**, among them an atomic
  that answers the new word, a fence that shows nothing, and a launch shown as ended though a wave is stuck for good.
  Each has a claim or a theorem now that refuses it; [the list is in `CLAIM.md`](dcu/CLAIM.md#5-validation).
- **Claims that did not say that every run ends.** A claim about the words a launch leaves was true as long as the
  runs that ended left those words, whether or not other orders of the waves never ended. Every kernel and memory has
  a claim `-ends` now; mutations that let some orders of a launch end and leave the others waiting for good are
  refused by these, two of them by these alone.
- **An audit of the first version** made up sixteen changes of its own and found fifteen noticed by nothing: among
  them `within` made always true, `s_cmp` with its operands swapped, SCC set when the wave enters, and the store
  buffer kept per wave. Each has a claim or a lemma now, and [`auditprobe.py`](dcu/tests/auditprobe.py) finds none
  missed. Checking against them found three ways in which the memory with scopes was too strong, among them that the
  share was one table for every work-group; each is changed and pinned by a kernel.
  [The list is in `CLAIM.md`](dcu/CLAIM.md#what-the-validation-found).
- **Three instructions that did the wrong thing to `scc`**, found by reading AMD's ISA manual against the model
  when the model was aimed at the K500SM: `s_and_b32` to `s_ashr_i32` write `scc`, `s_and_saveexec_b64` writes it
  too, and `s_mul_i32` does not, where the model had none of the three. No test had noticed: no kernel looked at
  `scc` after them. Each is stated by a lemma and has mutations now
  ([`CLAIM.md`](dcu/CLAIM.md#what-the-validation-found)).
- **On the card, one instruction at a time** ([`dcu/DEVICE.md`](dcu/DEVICE.md#5-the-listings-of-one-instruction-each)):
  fourteen listings of one instruction each left the model's words, each in 100 launches of 100, and they ask what no
  kernel of the model asks: what each instruction does to `scc` and to VCC, the carry in and the carry out of
  `v_addc_co_u32`, the bits a `v_cmp` clears, and a scalar load. Three things came of it that were not known before:
  the assembler of DTK 26.04 takes neither `v_andn1_b32` nor `v_andn2_b32` on gfx928, so `andn` ran in nothing; a
  scalar load is waited for by `s_waitcnt lgkmcnt(0)`, not by `vmcnt(0)`; and the scalar path reads through a cache
  that a store of the wave does not change, which one listing, `u-spaths`, shows. The model was not changed for any of
  them.

## What is not done

- **Nothing in Rattle.** A kernel cannot be written in Rattle, compiled for a DCU and verified end to end. The model
  is not connected to Rattle's program logic, and no verified backend emits DCU code. [`RATTLE.md`](RATTLE.md) says how
  that would go.
- **Not the whole device.** No floating point and no branches by register; four of the 26 instruction forms ran in no
  listing of one instruction; no address spaces but device memory and the share; no caches or latency, where the card
  has a cache before its scalar path; and no kernel arguments. Of the
  gfx928 code there was at hand, the forms read 64.9 % of the instruction lines
  ([`dcu/SOURCES.md`](dcu/SOURCES.md#6-the-census)); the rest wants operands of 64 bits, wider loads and stores,
  floating point and more.
- **The kernels of the model are not the compiler's kernels.** The listings were written by hand in the syntax the
  tools print, and they reached the card through a wrapper that changes each where the card is not as the model
  ([`dcu/tests/device/`](dcu/tests/device/README.md)). The same kernels written in HIP and compiled by DTK left what
  the model allows on the card too; but no verified path leads from a kernel of the model to that code, and the model
  reads 84.8 % of its lines.
- **Little validation against a device.** Eleven kernels, one input each, and fifteen listings of one instruction
  each, on one card and with one compiler, in the launches of
  the claims ([`dcu/DEVICE.md`](dcu/DEVICE.md)): that is all that was tried on a K500SM, through a harness that stands
  for the model where the card is not as it. That the card does the same in any other kernel, and that its memory is
  as weak as the model's, is assumed and not shown.
- **The memory with scopes is not shown to cover any particular device memory model.** It is written to be weak
  enough; whether it is weak enough for a DCU is [`scoped-covers`, a hole](dcu/stated/README.md#3-the-two-memories).
- **The negative tests are a sample.** 175 mutations were chosen by the author of the claims, and 16 by an audit; they
  are not exhaustive, and a claim that refuses all of them may still say less than it seems to.
  [The places known not to be guarded are listed](dcu/CLAIM.md#places-not-guarded).

## Windows

The work was done on Windows. The AnTT checker needed a port to build there. It is in [`antt/`](../antt/README.md),
gated by `cfg(windows)`, and is not part of Anthropic's release: it is not audited, and the tree with it has not been
built on any other system. [`tools/windows/setup_checkout.py`](../tools/windows/setup_checkout.py) prepares a checkout
on which it builds. `ANTT_WINDOWS_TRACE` makes the checker report its memory mappings on the error output, which the
port used to find its faults. The DCU model itself is plain AnTT: it was checked on Windows only, and nothing in it
names a platform.
