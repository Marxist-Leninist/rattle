# What the card said: the model on a K500SM

The listings of the model ([`asm/`](asm/)) and the same kernels written in HIP and compiled by DTK were run on a
Hygon DCU K500SM, and what the card left in memory was held to the lines the model allows
([`Examples.Checked`](antt/Dcu/Examples/Checked.antt)). Every line the card left is one the model allows: 66 kernels
run in the last one and none outside, 28 launches of the listings by hand, 3 of the probes, 24 of the compiler's
kernels and 14 of the listings of one instruction each
([section 5](#5-the-listings-of-one-instruction-each)). The card is not as the model in six places,
which are written down in [section 8](#8-where-the-card-is-not-as-the-model). Five of them did not show in these
kernels, because the harness stands between the two; one was made to show on purpose, by taking the waits after the
loads out, and five listings then left what the model does not allow; and the sixth shows in one listing, which is
run apart. What a run on one card does not show is in [section 9](#9-what-this-does-not-show).
[`CLAIM.md`](CLAIM.md) says what that changes in what may be relied on.

## 1. The machine, the tools and the card

One machine, reached over a network; the work was done in a container on it, on one of the card's four devices
(`HIP_VISIBLE_DEVICES=3`), with the other three to the work that was already running there.

| What | What it is |
|---|---|
| The card, as `hy-smi` and the HIP runtime name it | `K500SM_AI`, `gfx928:sramecc+:xnack-`; 120 compute units; 64 KiB of share to a block; a wave of 64 lanes |
| DTK | 26.04, at `/opt/dtk`; HIP 6.3.26113 |
| The compiler | `hipcc`: `dcc version: 25.10.0-0`, `clang version: 17.0.0`, `LLD 17.0.0`, at `/opt/dtk/bin/hipcc` and `/opt/dtk/llvm/bin` |
| The code object | `amdhsa.version` `[1, 2]`, `.wavefront_size: 64`, the device target `hipv4-amdgcn-amd-amdhsa--gfx928`: AMD's code object V4, as [`SOURCES.md`](SOURCES.md#4-what-is-an-assumption) assumed |

The card reports itself as the K500SM_AI, where the records that the model was aimed by say K100_AI
([`SOURCES.md`, section 1](SOURCES.md#1-the-target-and-how-it-was-fixed)); the device probe is otherwise the same. The
runtime loads a code object made for `gfx928:sramecc+` with the kernel descriptor and the block of metadata that the
compiler writes, so the layout of the registers is AMD's: the kernel descriptor puts the work-group id in `s[6]` where
the model has it, when the kernel descriptor has six user SGPRs as the compiler writes them for a kernel with an
argument.

What the tools of DTK take, which the model did not know:

- The assembler takes a **vector register alone as the second source** of a VOP2 instruction of 32 bits
  (`v_and_b32_e32 v0, 63, v5` is taken, `v_and_b32_e32 v0, v5, 63` is refused), and a **literal nowhere in a VOP3
  instruction** (`_e64`). The compiler writes the number first. The reader of the model ([`gfx928.py`](tests/gfx928.py))
  takes the number in either place: a listing it reads is not always one the assembler takes.
- The carry that comes in from VCC counts as an SGPR: next to another SGPR it is refused
  (`v_addc_co_u32_e32 v33, vcc, s21, v33, vcc`: `invalid operand (violates constant bus restrictions)`). The compiler
  writes a number or a vector register there (`v_addc_co_u32_e32 v3, vcc, 0, v4, vcc`). The model's `v-addc-co-u32`
  takes an SGPR there; no listing has the instruction. VCC counts as an SGPR in `v_cndmask_b32` too, whose mask it is:
  `v_cndmask_b32_e64 v6, s0, v2, vcc` is refused alike, and `v_cndmask_b32_e64 v6, -1, 0, vcc` is taken.
- **A number as the first source of `v_mul_lo_u32`** is taken in the VOP3 form alone: `v_mul_lo_u32_e32 v7, 7, v0`
  is `e32 variant of this instruction is not supported`.
- **Neither `v_andn1_b32` nor `v_andn2_b32`** is an instruction to the assembler on gfx928, in no form
  (`invalid instruction, did you mean: s_andn2_b32, v_and_b32`). The records' listings of DTK 25.10 have both
  ([`SOURCES.md`, section 2](SOURCES.md#2-what-is-taken-from-where)), and the model has the operation. The compiler
  writes `~a & b` as `v_not_b32_e32 v1, v1` and `v_and_b32_e32 v1, v2, v1`. It takes `v_and_or_b32`, `v_or3_b32` and
  `v_lshl_or_b32`, which the model has not.
- **A number wider than a word** is taken nowhere the assembler looks for one: `s_and_saveexec_b64 s[16:17],
  0xffffffffffff` is `invalid operand for instruction`, and `s_mov_b64 vcc, 0x0000000200000001` is refused. A mask of
  more than 32 lanes, or a pair with a given content, is made in a pair of SGPRs first (`gen.py`, change 3).
- **`s_nop` takes its count**: `s_nop` alone is `too few operands`. `s_nop 0` is one, and `s_nop 1` two.
- **A scalar load is waited for by `s_waitcnt lgkmcnt(0)`**, as the compiler writes after its `s_load_dwordx2` of the
  kernarg. With `s_waitcnt vmcnt(0)` after it, as the harness put at first, `u-sload` read `s[4:5]` as the launch
  left them, the kernarg pointer (`[2149580800, 32581]`, `0x7f4580200000`), in 100 launches of 100; with
  `lgkmcnt(0)` it reads the words.
- The assembler makes the **note of metadata** the runtime reads the kernel's name from out of the block the compiler
  ends its assembly with (`.amdgpu_metadata … .end_amdgpu_metadata`); `.amdhsa_kernel` with its descriptor makes none.
  Without the block a code object loads, and its kernel is `named symbol not found`. `gen.py` and `mkprobe.py` write
  both, as the compiler does.
- The assembler's file of a kernel is **linked** into the code object (`ld.lld -shared`) before the runtime loads
  it, as the compiler links a kernel of HIP (`build.sh`).
- A kernel compiled by `hipcc -c` is **a bundle in a bundle** ([`tests/device/unbundle.py`](tests/device/unbundle.py)):
  the file of the device compile alone is a bundle of clang whose one part is the ELF code object, and
  `clang-offload-bundler` of DTK makes a bundle of it again instead of taking the part out.

## 2. The harness

[`tests/device/`](tests/device/README.md) holds what runs on the machine, and
[`tests/device/results/`](tests/device/results/) what the last run printed. In short: `run.sh` makes the runner
(`runner.cu`) and runs the batch files in one process;
`build.sh` makes the code objects, with `gen.py` wrapping each listing the way the tools take it and `mkprobe.py`
wrapping a probe by hand; the runner puts the words of the model at a 4 GiB-aligned device address, launches each
kernel as its batch line says, and compares what the card left with the `expect` line after it, which is the model's
line from `Examples.Checked`, `Examples.Compiled` and `Examples.Units`. `apart.sh` runs the two batches whose
`OUTSIDE` is the finding.

## 3. The listings by hand, and after `dirty`

Each listing is launched as the claims of `Checked` launch its kernel: one block of 128 threads, `pair` or `solo`, at
the places and with the input words of the claims; `own` with 64 threads.
[`results/card.txt`](tests/device/results/card.txt) is the record. Of each launch that can race, 3,000 were made and
the lines counted.

| Listing | What the model allows | What the card left | After `dirty` |
|---|---|---|---|
| `vadd` | `[11, 22]`; `[715, 726]` | the same | the same |
| `sb` | `[1, 0]` `[0, 1]` `[1, 1]` `[0, 0]` | `[0, 1]` × 39, `[1, 1]` × 2,961 | `[0, 1]` × 59, `[1, 1]` × 2,941 |
| `lds-sum` | `[2]` | `[2]` × 100 | `[2]` × 100 |
| `count` | `[2]` | `[2]` × 3,000 | `[2]` × 3,000 |
| `count-racy` | `[1]` `[2]` | `[2]` × 3,000 | `[2]` × 3,000 |
| `plain` | `[1]` | `[1]` × 100 | `[1]` × 100 |
| `fetch` | `[0, 1]` `[1, 0]` | `[0, 1]` × 3,000 | `[0, 1]` × 3,000 |
| `least` | `[2]` | `[2]` × 3,000 | `[2]` × 3,000 |
| `twice` | `[1, 0]` | `[1, 0]` × 3,000 | `[1, 0]` × 3,000 |
| `offset` | `[0, 2]` | `[0, 2]` × 3,000 | `[0, 2]` × 3,000 |
| `own` | `[0, 1]` `[0, 0]` `[1, 1]` `[1, 0]` | `[0, 0]` × 3,000 | `[0, 0]` × 3,000 |

The second half, `dirty.batch`, launches each listing right after a kernel that writes something in every register a
launch does not set ([`dirty`](tests/device/README.md#the-probes-by-hand): VCC all ones, `scc` set, `v1` to `v34`,
`s7` to `s39`), with nothing of the runtime between. The answers are the same: no listing reads a register before it
writes it. That matters, since [section 7](#7-what-a-wave-holds-at-its-entry) shows that on the card those registers
hold what the wave before left, where the model has 0.

The card left fewer lines than the model allows: of `sb`, never `[1, 0]` and never `[0, 0]`; of `count-racy`, never
`[1]`; of `fetch`, never `[1, 0]`; of `own`, never the three lines with a 1 in the first word. The model allows them
all, which is as it should be for a memory written to be weak; that the model allows **everything** the card can leave
is not shown by this ([`scoped-covers`, a hole](stated/README.md#scoped-covers)).

## 4. The kernels of HIP, as the compiler makes them

[`tests/device/kernels.hip`](tests/device/kernels.hip) is the eleven kernels written in HIP, as a program of HIP writes
them: `__shared__`, `atomicAdd`, `__syncthreads()`, `volatile`, each kernel taking the address of the word 0 as its one
argument and launched as its listing is. `hipcc -O2 --offload-arch=gfx928` compiles them; the card runs what it made;
the lines are those of the listings. [`hip.batch`](tests/device/hip.batch) launches each with the words at the start
alone, then each right after `dirty`: **24 launches, none outside what the model allows**
([`results/card.txt`](tests/device/results/card.txt), the part `hip.batch`).

| Kernel | What the card left | After `dirty` |
|---|---|---|
| `vadd` | `[11, 22]`; `[715, 726]` | `[11, 22]` |
| `sb` | `[1, 1]` × 3,000 | `[1, 1]` × 3,000 |
| `lds_sum` | `[2]` × 100 | `[2]` × 100 |
| `count` | `[2]` × 3,000 | `[2]` × 3,000 |
| `count_racy` | `[2]` × 3,000 | `[2]` × 3,000 |
| `plain` | `[1]` × 100 | `[1]` × 100 |
| `fetch` | `[0, 1]` × 38, `[1, 0]` × 2,962 | `[0, 1]` × 60, `[1, 0]` × 2,940 |
| `least` | `[2]` × 3,000 | `[2]` × 3,000 |
| `twice` | `[1, 0]` × 3,000 | `[1, 0]` × 3,000 |
| `offset` | `[0, 2]` × 3,000 | `[0, 2]` × 3,000 |
| `own` | `[0, 0]` × 3,000 | `[0, 0]` × 3,000 |

Two things stand in the HIP where the listing has none, and are said in the file: a kernel that counts in the share
sets the share to 0 first, as the model's share starts at 0 and a block's share on the card does not
([section 8](#8-where-the-card-is-not-as-the-model)); and the accesses of `sb` and `own` are `volatile`, so that the
compiler keeps their order.

This is the compiler's code for the kernels of the model, run on the card, leaving what the model allows. It is not
the model's code for the compiler's kernel: that would take the reader to take the compiler's lines, and it takes 85 %
of them ([section 6](#6-the-compilers-assembly-in-the-reader-of-the-model)).

## 5. The listings of one instruction each

[`tests/units.py`](tests/units.py) makes sixteen listings ([`asm/u-*.s`](asm/)), each of one instruction or of a few
of one kind, with what the manual beside the model says they leave (`Ref`, in Python), and the claims that say so
([`Examples/Units`](antt/Dcu/Examples/Units.antt), by the checker: 32 claims, each `refl`). A listing runs in one wave
with 1, 8, 48 or 64 lanes at work, and puts its report at the word 100 and on: one wave's words where every lane holds
the same, and each lane's own where it does not. The harness launches each 100 times, in one block of 64 threads
([`units.args`](tests/device/units.args), [`units.batch`](tests/device/units.batch)).

| Listing | What it asks of the card | Lanes | Words | What the card left |
|---|---|---|---|---|
| `u-salu` | the seven `s_alu` on bits, each with `scc` | 1 | 28 | the same, × 100 |
| `u-sadd` | `s_add_u32`, `s_addc_u32` and `s_mul_i32`: `scc` as the carry out and in | 1 | 24 | the same, × 100 |
| `u-scmp` | the twelve `s_cmp`, `scc` after each | 1 | 22 | the same, × 100 |
| `u-cbranch` | the six `s_cbranch`, and `s_branch` | 1 | 13 | the same, × 100 |
| `u-savexec` | `s_and_saveexec_b64`: `scc`, and the lanes at work before and after | 8 | 25 | the same, × 100 |
| `u-vaddco` | `v_add_co_u32` and `v_addc_co_u32`: VCC as the carry out and in, over both its words | 64 | 266 | the same, × 100 |
| `u-vcmp` | `v_cmp` and `v_cmpx`: VCC and EXEC after each | 8 | 28 | the same, × 100 |
| `u-cndmask` | `v_cndmask_b32`, from registers and from numbers | 8 | 32 | the same, × 100 |
| `u-valu` | fourteen `v_alu`, eleven operations of the vector unit | 8 | 104 | the same, × 100 |
| `u-smov64` | `s_mov_b64`, to a pair, to `vcc`, from `vcc` and from `exec` | 1 | 8 | the same, × 100 |
| `u-waitcnt` | `s_waitcnt` after a load | 1 | 1 | the same, × 100 |
| `u-nop` | `s_nop` | 1 | 1 | the same, × 100 |
| `u-sload` | `s_load_dwordx2` | 1 | 2 | the same, × 100 |
| `u-readfirst` | `v_readfirstlane_b32` | 48 | 3 | the same, × 100 |
| `u-spaths` | `s_load_dwordx2` and `global_load_dword` on the same words, before and after `global_store_dword` | 1 | 9 | **another line**, × 100 ([section 8](#8-where-the-card-is-not-as-the-model)) |
| `u-vandn` | `v_andn2_b32` and `v_andn1_b32` | 8 | 16 | not run: the assembler refuses both ([section 1](#1-the-machine-the-tools-and-the-card)) |

**The fourteen that `units.batch` counts are `within`, each in 100 launches of 100**
([`results/card.txt`](tests/device/results/card.txt), the part `units.batch`); `u-spaths` is in
[`paths.batch`](tests/device/paths.batch), apart from the count ([`results/apart.txt`](tests/device/results/apart.txt)).

What this shows that the [listings](#3-the-listings-by-hand-and-after-dirty) and the [compiler's
kernels](#4-the-kernels-of-hip-as-the-compiler-makes-them) do not: what each instruction does to `scc` and to VCC, one
instruction at a time; the carry in and the carry out of `v_addc_co_u32`; the bits a `v_cmp` clears; what
`s_and_saveexec_b64` leaves in the lanes; and a scalar load, which the listings of the kernels have in none. Of the 26
forms of the model, 22 have a listing here. The four that have none are `s-endpgm`, which ends every listing,
`s-barrier` and `v-atomic`, which ran in the listings of the kernels, and `s-fence`, which is not an instruction.

Of `v-alu`, the operation `andn` did not run ([section 1](#1-the-machine-the-tools-and-the-card)); the other eleven
did.

## 6. The compiler's assembly in the reader of the model

`hipcc -S --offload-device-only` writes the assembly of the eleven kernels;
[`tests/device/hip-gfx928.s`](tests/device/hip-gfx928.s) is it, the first listing in the tree that a compiler of DTK
wrote. Through the census of the reader ([`results/census-hip.txt`](tests/device/results/census-hip.txt)):

**257 instruction lines, of which the reader takes 218 (84.8 %) and refuses 39.**

| What the refused line lacks | Lines |
|---|---|
| 64-bit operands, or a carry, a compare or a mask in an SGPR pair: `s_or_b64` × 12, `ds_read_b64` × 3, `ds_write_b64`, `v_lshlrev_b64` | 17 |
| An SGPR pair as the base of a global access (`global_load_dword v1, v0, s[0:1] offset:800`): all the 12 accesses of device memory the compiler makes for these kernels, each through the argument | 10 |
| The flat space (`flat_store_dword` × 4, `flat_load_dword` × 2): the volatile accesses of `sb` and `own`, to a generic address | 6 |
| An atomic that keeps no result (`ds_add_u32`): an `atomicAdd` whose answer nothing reads | 4 |
| A width other than one word (`global_store_dwordx2`: two words in a row) | 2 |

The `s_or_b64` are where the lanes that took an `if` end: `s_and_saveexec_b64 s[0:1], vcc` saves EXEC at the `if`, and
`s_or_b64 exec, exec, s[0:1]` sets it back. The model has the first and not the second.

The records' code is 64.9 % taken ([`SOURCES.md`, section 6](SOURCES.md#6-the-census)); these kernels are simpler, and
the difference is the same kind. That the reader takes a line is one thing; that the card makes of it what the model
makes is another. Of the 26 forms of the model, the eleven listings use 15 and the compiler's kernels 14: nine of
the 15 (`s-and-saveexec-b64`, `s-cbranch`, `s-barrier`, `s-endpgm`, `v-alu`, `v-mov-b32`, and the load, the store and
the atomic in the share), and five that no listing of the kernels has: `s-waitcnt`, `s-load-dwordx2`, `v-add-co-u32`,
`v-addc-co-u32` and `v-cmp`. So those five ran on the card inside the compiler's kernels, in the operands the
compiler writes (`v_cmp_eq_u32_e32 vcc, 0, v1`, `v_add_co_u32_e32 v2, vcc, s0, v2`,
`s_load_dwordx2 s[0:1], s[4:5], 0x0`), and what was compared there is the outcome of each kernel as a whole
([section 4](#4-the-kernels-of-hip-as-the-compiler-makes-them)). The listings of
[section 5](#5-the-listings-of-one-instruction-each) ask of each of the five, and of seventeen forms more, what it
does one instruction at a time.

## 7. What a wave holds at its entry

A probe by hand ([`entry`](tests/device/mkprobes.py)) reads the registers as its first instructions and writes them to
the memory of the model, 43 words a lane: `v0`; the lane, from the count of the lanes at work below it; `s0` to `s31`;
`v1` to `v4`; EXEC; VCC; SCC. Three blocks, each of five launches; the records are
[`results/entry-128.txt`](tests/device/results/entry-128.txt) and
[`results/entry-100.txt`](tests/device/results/entry-100.txt). Launched right after `dirty`, so that a register the
launch leaves alone shows what `dirty` wrote.

| Register | On the card | In the model ([`State.entry`](antt/Dcu/State/State.antt)) |
|---|---|---|
| `v0` | the work-item id in the block, 0 to 127 in a block of 128; the lane is its low six bits | the same |
| `s[0:3]` | the private segment buffer: `0`, `0x80000000`, `0`, `0xea4fac` | 0 |
| `s[4:5]` | the kernarg segment pointer, a place in device memory: `0xe4c00000`, `0x7fa1` in the record, another in each process | 0 |
| `s[6]` | the work-group id: 0, 1, 2 in the three blocks | the work-group id |
| `s[7]` | 0, where `dirty` wrote `0x5a000007`: the launch sets it | 0 |
| `s[8]` on | what the wave before left: `dirty`'s `0x5a000008` and on, in 384 lanes of 384 | 0 |
| `v[1]` on | what the wave before left: the high 20 bits of `dirty`'s words, in 384 of 384 | 0 |
| VCC | what the wave before left: all ones after `dirty`, in 384 of 384 | 0 |
| EXEC | the lanes `0` to `n - 1`: all ones in a full wave; in the wave of 36 lanes at the end of a block of 100, `exec_lo` all ones and `exec_hi` `0xf` | the same |
| SCC | 0, where `dirty` set it: the launch clears it | false |

So the work-item layout is as the HSA manual says and as the model takes it, at the first block: lane `l` of wave `w`
holds the work-item id `64 * w + l`. The kernarg pointer is where the model has 0, and the registers the model has at 0
are not 0 on the card. With the descriptor of four user SGPRs, which the compiler writes for a kernel without an
argument, the work-group id is in `s[4]` and not in `s[6]`: the harness keeps six, as the model has the id in `s[6]`.

**VCC is no pair of SGPRs on the card**, as it is not in the model. A probe wrote 1, 2, 3 and 4 to `s8` to `s11` and
VCC stayed `[0, 0]`; and after `s_mov_b64 vcc, s[4:5]`, with `0x11111111` and `0x22222222` there, no `sN` below
`s18` held either word. So the listings of one instruction each may use `s8` to `s15` as they please.

## 8. Where the card is not as the model

1. **A register nothing wrote.** In the model it holds 0. On the card it holds what the wave that had its place before
   left ([section 7](#7-what-a-wave-holds-at-its-entry)), VCC among them. A kernel of HIP must write VCC before it reads
   it, as the compiler's code does. The listings read the high word of an address pair before they write it, and
   `gen.py` sets those to the high word of the address before the first instruction.
2. **When a load answers.** In the model a load answers when it is asked, and `s_waitcnt` changes nothing. On the card
   it does not answer at once. [`waits.batch`](tests/device/waits.batch) runs the listings once more with no
   `s_waitcnt` after a load ([`results/apart.txt`](tests/device/results/apart.txt), `apart.sh`): five leave what the
   register held before the load, the same line in 100 launches of 100, alone and after `dirty` (`vadd`, `sb`,
   `lds-sum`, `twice`, `own`); the other six leave what they leave with the waits. The old content can be read off
   the lines. `sb` leaves `[4, 0]`: the address it loads from, which was in `v3`. After `dirty`, `own` leaves
   `[12352, 12353]`: `0x3000 + 64` and `0x3000 + 65`, what `dirty` left in `v3` of the two lanes. After `dirty`,
   `vadd` leaves `[44899, 44900]`: those two and 32547, the high word of the address in that run, which the prologue
   put in `v5` and the second load had not replaced. Alone, before `dirty`, `v3` holds 32547 as well: `own` leaves
   `[32547, 32547]` and `vadd` `[65094, 65094]`. A load from device
   memory had not answered when the next instruction read it, nor with one or two instructions between; a read from
   the share had not answered when the next instruction read it, and had answered with two or three between (`count`,
   `fetch`, `offset`). The listings of the kernels have no `s_waitcnt` in them: the model's `s-waitcnt` is in the two
   listings of one instruction alone, and there the card leaves the model's line.
3. **The share at a launch.** In the model it holds 0. On the card it holds what the block that had the compute unit
   before left, and it stays over launches: `count` read 2 to 100 there in runs of about 60 launches before the harness
   put it to 0. A kernel of another launch cannot do that for it, as it puts to 0 the share of its own block wherever
   that lands. `gen.py` puts a prologue in the kernel itself, which writes 0 to the share and comes to a barrier.
4. **The registers of the kernel.** The model has `s[0:7]` at 0 but `s[6]`, and no kernarg segment. The card has the
   private segment buffer in `s[0:3]` and the kernarg pointer in `s[4:5]`, and the work-group id in `s[6]` only for a
   kernel descriptor with six user SGPRs, which is the one the compiler writes for a kernel with an argument.
5. **What the tools take.** The reader takes a number as the second source of a VOP2 instruction and the assembler
   does not ([section 1](#1-the-machine-the-tools-and-the-card)). Seven listings have one; `gen.py` changes the places.
   The assembler takes neither `v_andn1_b32` nor `v_andn2_b32`, which the records' listings have and the model with
   them: `u-vandn` did not run, and what the card makes of the operation is not known here.
6. **The scalar data cache.** In the model `s_load_dwordx2` reads the memory as it stands. On the card the scalar
   path reads through a cache that keeps its line. In [`u-spaths`](asm/u-spaths.s), `s_load_dwordx2` read the words at
   2 and 3, `global_store_dword` wrote them, and the same `s_load_dwordx2` read the old words again, in 100 launches of
   100: `[305419896, 3735928559, 305419896, 3735928559, 3405691582, 195936478, 0, 0, 3405691582]` is the model's line,
   and the card left `0x12345678` and `0xdeadbeef` in the fifth and the sixth word, where `0xcafebabe` and
   `0x0badc0de` were stored. `global_load_dword` read the stored words. A probe with `s_dcache_inv` between the stores
   and the load read the stored words, in 3 launches of 3, and a line that the scalar path had not read was read as
   stored. The compiler writes a scalar load for what no wave writes while it runs, the kernarg segment; no listing of
   the kernels has one after a store. `s_dcache_inv` is not in the model.

Five of these did not reach the words the card left, because `gen.py` stands for the model where the card differs, in
the six changes its header names. The sixth reached the words of one listing, which runs apart from the count. The
model was not changed for any of them: a model with a load that answers later, with registers that hold what the wave
before left, with a share that is not 0, or with a scalar path that reads a cache the stores of the wave do not
change, would need claims and theorems that speak of it, and the listings rewritten in what the assembler takes. That
is a change to make on purpose, and not here.

## 9. What this does not show

- **One card, one DTK, one day.** One K500SM with DTK 26.04, one device of it. What another card, another version of the
  runtime, or another compiler makes of the same kernels is not asked.
- **Small launches, one input.** One block of 128 threads, two waves, with the lane 0 alone or the lanes 0 and 1 at
  work, at the places and the words of the claims, and at most 3,000 launches of a kernel; and, for the listings of one
  instruction each, one block of 64 threads with 1 to 64 lanes at work and 100 launches. Nothing with two blocks, with
  all 64 lanes at work in a theorem's kernel, with a loop, or with an argument but a pointer.
- **That the card left a line the model allows is all.** The card left fewer lines than the model allows
  ([section 3](#3-the-listings-by-hand-and-after-dirty)): the model is the weaker, as it was written to be. Whether it
  is weak enough for everything the card can do is not shown.
- **Through the harness.** What the card ran is the listing with the six changes of `gen.py`, in a code object made by
  hand around it: not the listing as it is in [`asm/`](asm/), which the assembler would refuse in seven places.
- **Four forms in no listing of one instruction** ([section 5](#5-the-listings-of-one-instruction-each)). Of the 26
  forms of the model, 22 were asked of the card one instruction at a time, and the operation `andn` of `v-alu` was not.
  `s-endpgm`, `s-barrier`, `v-atomic` and `s-fence` ran in the listings of the kernels and, all but the last, in the
  compiler's kernels. Of each form, the instructions ran in the operands its listing gives it and no others: the
  modifiers (`glc`, `slc`, `_sdwa`, `_dpp`), the widths and the forms on 64 bits were not looked at.
- **Seven faults on the card** in the making of the harness (`Invalid address access` or `KERNEL VMFault`, each of
  which ended the runner), each from the harness and not from the model: a code object left by a build the tools
  refused, made for the address of a process before; a probe by hand that addressed wrong; an argument that reached a
  kernel as 0; two processes of the runner where one was meant; a scalar load from the address 8, whose pair had no
  high word; and two probes of the scalar cache that kept their data in a register of an address pair. The card stayed
  `Normal` after each (`hy-smi`), and none of their outputs is in the tree.
