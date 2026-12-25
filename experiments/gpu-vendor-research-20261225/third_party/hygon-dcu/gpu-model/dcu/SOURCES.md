# Sources: what the model of the K500SM takes from where

The model is aimed at one device: the Hygon DCU **K500SM**, with the instruction set **gfx928**. This page says where
each part of the model is taken from, what could not be taken from anywhere and is an assumption, and how far the
instructions of the model reach over the gfx928 code there is at hand. [`CLAIM.md`](CLAIM.md) says what is checked
and what is not; this page says what the checked statements are about.

The model was written where no DTK was. It was then taken to a machine with a K500SM and DTK 26.04, where the
listings in [`asm/`](asm/) were assembled, wrapped for the tools, and run, and what the card left was compared with
what the model allows: [`DEVICE.md`](DEVICE.md) says what the card said, and [`tests/device/`](tests/device/README.md)
is what runs there. Nothing in the tables below is taken from that run: the instructions are still taken from the
records and from AMD's manual, and the run is a check of the model as it stands. Where the card found an assumption of
[section 4](#4-what-is-an-assumption) to hold, the assumption says so; where it found the card not to be as the model,
that is in [`DEVICE.md`, section 8](DEVICE.md#8-where-the-card-is-not-as-the-model), and the model was not changed.

## 1. The target, and how it was fixed

The request named the device and the instruction set. The version of DTK and the documents to go by were not named.
They were taken from what the records of earlier work on the card hold: agent traces of runs on a machine with the
card, which keep what the tools printed. The records are not in this repository.

| What | Where it is from | What it says |
|---|---|---|
| The device | a device probe of the records, printed 517 times alike | `name=K100_AI gcnArchName=gfx928:sramecc+:xnack- multiProcessorCount=120 sharedMemPerBlock=65536 maxSharedMemoryPerMultiProcessor=65536 regsPerBlock=131072 warpSize=64 maxThreadsPerMultiProcessor=2560` |
| The card's name | notes written in the records | the card is a K500SM_AI, which the tools report as the K100_AI |
| The tools | the records | DTK at `/opt/dtk`; `dcc version: 25.10.0-0`; `clang version 17.0.0`; kernels built with `hipcc … --offload-arch=gfx928 -O3`, listings from `hipcc -S --offload-arch=gfx928 -O3` and from the disassembler |
| The code object | the descriptors of the records' listings | `.amdgcn_target "amdgcn-amd-amdhsa--gfx928:sramecc+"`, `amdhsa.version=[1, 2]`, `.wavefront_size: 64` |

The model uses of this the instruction set and the wavefront of 64. How many compute units the card has, how much
share a block may use, and the rest are not in the model.

The machine where the model was run ([`DEVICE.md`](DEVICE.md)) has the card and DTK 26.04, whose compiler says
`dcc version: 25.10.0-0` and `clang version: 17.0.0`, as the records'. Its device probe says the same but for the name:
`K500SM_AI`, where the probe of the records says `K100_AI`.

Hygon's public manuals for DTK ([developer.sourcefind.cn](https://developer.sourcefind.cn)) are of DTK 26.10, not of
the 25.10 of the records, and none of them describes the instruction set: the *DCC 使用手册* documents the options of
the compiler, and the rest are for the libraries, the HIP API and the environment. The *Release Note* of 26.10 names
the card once, as **K100-AI**, in a known issue: it does not support the instructions for `fp64`. Whether the code
object and the listings are the same under DTK 26.10 as under 25.10 is not known here.

## 2. What is taken from where

| Part of the model | Taken from | How it stands |
|---|---|---|
| The instructions there are: names and operands ([`Insn`](antt/Dcu/Insn/Insn.antt)) | the gfx928 listings of the records: what `hipcc -S` and the disassembler print | The syntax is the tools'. The listings of the model were written by hand in it ([section 5](#5-the-listings-of-the-model)). Two instructions of the records, `v_andn1_b32` and `v_andn2_b32`, are refused by the assembler of DTK 26.04 on gfx928, and its compiler writes `v_not_b32` and `v_and_b32` where the records have them ([`DEVICE.md`, section 1](DEVICE.md#1-the-machine-the-tools-and-the-card)) |
| What an instruction does to words, to `scc`, to VCC and to EXEC ([`Exec.Interp`](antt/Dcu/Exec/Interp.antt), [`Arith`](antt/Dcu/Insn/Arith.antt)) | AMD, *AMD Instinct MI200 Instruction Set Architecture Reference Guide*, 4 February 2022: the entry of the instruction of that name ([section 3](#3-the-instructions-one-by-one)) | AMD's manual for CDNA2, another chip. Hygon publishes none that this work could find ([section 4](#4-what-is-an-assumption)) |
| What a wave holds at entry ([`State.entry`](antt/Dcu/State/State.antt)) | LLVM 17, *User Guide for the AMDGPU Backend* (AMDGPUUsage), the section *Initial Kernel Execution State*; and the kernel descriptors of the records' listings | The user SGPRs come first, then the system SGPRs; `v0` is the work-item id in X. The records' descriptors enable six user SGPRs, the private segment buffer and the kernarg segment pointer, and `workgroup_id_x` alone of the system SGPRs: so `s[4:5]` is the kernarg pointer and `s[6]` the work-group id in X. A probe on the card found this so, and found two things the model has not: `s[0:3]` and `s[4:5]` hold a buffer and a pointer where the model has 0, and a register the launch does not set holds what the wave before left, where the model has 0 ([`DEVICE.md`, section 7](DEVICE.md#7-what-a-wave-holds-at-its-entry)) |
| Which work-items a wave holds | HSA Foundation, *HSA Programmer's Reference Manual: HSAIL ISA*, version 1.2, 2 May 2018, section 2.6 | Work-items are assigned to wavefronts consecutively in flattened-ID order, and a lane's id is the flattened id modulo the wavefront size. For a work-group of whole wavefronts in X alone: lane `l` of wave `w` holds the work-item id `64 * w + l`. Found so on the card |
| The shift count | the ISA manual | The shifts of one word go by the low five bits of the count ([`Word.count`](antt/Dcu/Base/Word.antt)) |
| The memory, the fence and the barrier | as before: public descriptions of the HIP/ROCm memory model | Not from Hygon, and not shown to cover the device ([`scoped-covers`, a hole](stated/README.md#scoped-covers)) |

Nothing in the model encodes an instruction. A model instruction is a constructor with its operands as numbers, and
a listing is a list of instructions by index: what the 4 bytes of an instruction are, the model does not say.

## 3. The instructions, one by one

The second column is the instruction as the tools print it; the third is what the ISA manual says of it, in its
words where they are short. What the model makes of each is said in the comments of [`Insn`](antt/Dcu/Insn/Insn.antt)
and restated by a lemma of [`Theory.Interp`](antt/Dcu/Theory/Interp.antt), with a mutation in
[`tests/negative.py`](tests/negative.py) for each. The shift of a vector instruction is printed `rev`: `v_lshrrev_b32
v0, 6, v0` shifts `v0` by 6, so `tests/gfx928.py` changes the operands round on the way, as it does for
`s_andn2_b32`, `a & ~b`.

| Form | Stands for | What the ISA manual says | Not taken |
|---|---|---|---|
| `s-alu` | `s_and_b32`, `s_or_b32`, `s_xor_b32`, `s_andn2_b32`, `s_lshl_b32`, `s_lshr_b32`, `s_ashr_i32` | `D = S0 op S1` (`S0 & ~S1` for `S_ANDN2`; by `S1[4:0]` for the shifts), and `SCC = (D != 0)` | the forms on 64 bits; `S_ORN2`, `S_NAND`, `S_NOR`, `S_XNOR` |
| `s-mul-i32` | `s_mul_i32` | `D = S0 * S1`, the low word; SCC not written | `s_mul_hi_u32`, `s_mul_hi_i32` |
| `s-add-u32` | `s_add_u32` | `D = S0 + S1`; `SCC = (S0 + S1 >= 2 ^ 32)` | `s_add_i32`, whose SCC is a signed overflow; `s_sub_u32`, `s_sub_i32`; `s_min_*`, `s_max_*`, which set SCC to the compare; `s_addk_i32`, `s_mulk_i32` |
| `s-addc-u32` | `s_addc_u32` | `D = S0 + S1 + SCC`; `SCC = (S0 + S1 + SCC >= 2 ^ 32)` | `s_subb_u32` |
| `s-mov-b32` | `s_mov_b32`, `s_movk_i32` | `D = S0`; `S_MOVK_I32`: `D = signext(SIMM16)` | `s_cmov_b32`, `s_andn1_b32`, `s_not_b32`, `s_brev_b32`, `s_bfm_b32`, `s_cselect_b32`, `s_getreg` and `s_setreg`, call and return |
| `s-cmp` | `s_cmp_eq`, `_lg`, `_gt`, `_ge`, `_lt`, `_le`, each in `_u32` and `_i32` | `SCC = (S0 op S1)`, signed where `i32`; `LG` is not equal | `s_cmpk_*` |
| `s-mov-b64` | `s_mov_b64` to `vcc`, `exec` or a pair of SGPRs | `D = S0`, 64 bits | a constant of 64 bits |
| `s-and-saveexec-b64` | `s_and_saveexec_b64` | `D = EXEC; EXEC = S0 & EXEC; SCC = (EXEC != 0)` | `s_or_saveexec_b64`, `s_xor_saveexec_b64`, `s_andn2_saveexec_b64` |
| `s-branch` | `s_branch` | `PC = PC + signext(SIMM16 * 4) + 4` | `s_setpc_b64`, and a jump to an address in a register |
| `s-cbranch` | `s_cbranch_scc0`, `_scc1`, `_vccz`, `_vccnz`, `_execz`, `_execnz` | `if (cond) PC = PC + signext(SIMM16 * 4) + 4` | the debug branches, `s_cbranch_gendumk` |
| `s-fence` | none | Not an instruction: what a compiler writes for `__threadfence_block()`, `__threadfence()` and `__threadfence_system()`, kept together | what it writes |
| `s-waitcnt` | `s_waitcnt vmcnt(n) lgkmcnt(n)` | Waits for the counts of accesses outstanding to fall | Nothing is outstanding in the model: a load answers when it is asked |
| `s-barrier` | `s_barrier` | Synchronizes the waves of a threadgroup; "if some waves in the threadgroup have already terminated, this waits on only the surviving waves" | In the model the barrier opens when every wave of the work-group has come to it; nothing is said of a wave that ended before |
| `s-nop` | `s_nop` | Does nothing, 1 to 16 times | the count |
| `s-endpgm` | `s_endpgm` | "End of program; terminate wavefront. The hardware implicitly executes S_WAITCNT 0 before executing this instruction." | `s_endpgm_ordered_ps_done` |
| `s-load-dwordx2` | `s_load_dwordx2 s[n:n+1], s[b:b+1], off` | Reads 2 dwords from the scalar data cache; the offset a signed count of bytes | `s_load_dword`, the forms of 4, 8 and 16 words, the offset in an SGPR, `s_buffer_load_*`, the stores |
| `v-alu` | `v_add_u32`, `v_sub_u32`, `v_subrev_u32`, `v_mul_lo_u32`, `v_min_u32`, `v_max_u32`, `v_and_b32`, `v_or_b32`, `v_xor_b32`, `v_andn1_b32`, `v_andn2_b32`, `v_lshlrev_b32`, `v_lshrrev_b32`, `v_ashrrev_i32` | In each lane `D = S0 op S1` (`S1 op S0` for the `rev` ones, by `S0[4:0]` for the shifts) | `v_min_i32`, `v_max_i32`, `v_add3_u32`, the `v_mad_*`, `v_bfe_*`, `v_lshl_or_b32`, `v_and_or_b32`, `v_or3_b32`, `v_mul_hi_*`; the modifiers `_sdwa` and `_dpp` |
| `v-add-co-u32` | `v_add_co_u32 vD, vcc, vA, vB` | `D = S0 + S1`; `VCC[lane] = (S0 + S1 >= 2 ^ 32)` | the carry to a pair of SGPRs; `v_sub_co_u32`, `v_subrev_co_u32` |
| `v-addc-co-u32` | `v_addc_co_u32 vD, vcc, vA, vB, vcc` | `D = S0 + S1 + VCC`; `VCC[lane] = (… >= 2 ^ 32)` | the carry from or to a pair of SGPRs; `v_subb_*` |
| `v-mov-b32` | `v_mov_b32` | `D = S0` | `_sdwa`, `_dpp` |
| `v-cmp` | `v_cmp_*` and `v_cmpx_*`, each compare of `s-cmp`, to `vcc` | `VCC[lane] = (S0 op S1)`; with `X`, `EXEC[lane] = VCC[lane]` too | the compares on 64 bits and on floats; a result to a pair of SGPRs. The model sets VCC's bits of the lanes not at work to 0; the manual's table gives each lane its result and says nothing of the others |
| `v-cndmask-b32` | `v_cndmask_b32 vD, vA, vB, vcc` | `D = VCC[lane] ? S1 : S0` | the mask from a pair of SGPRs |
| `v-readfirstlane-b32` | `v_readfirstlane_b32 sD, vA` | The lane is `FindFirst1fromLSB(exec)`, and lane 0 where EXEC is 0 | — |
| `v-load-dword` | `global_load_dword vD, v[addr], off offset:N`; `ds_read_b32 vD, vAddr offset:N` | `RETURN_DATA = MEM[ADDR]` | `glc` and `slc`; a pair of SGPRs as the base of a global access; a width other than one word |
| `v-store-dword` | `global_store_dword v[addr], vData, off offset:N`; `ds_write_b32 vAddr, vData offset:N` | `MEM[ADDR] = DATA` | the same |
| `v-atomic` | `global_atomic_add_rtn`, `_sub_rtn`, `_min_rtn`, `_max_rtn`, `_and_rtn`, `_or_rtn`, `_xor_rtn`, `_swap_rtn`; `ds_add_rtn_u32`, `ds_sub_rtn_u32`, `ds_min_rtn_u32`, `ds_max_rtn_u32`, `ds_and_rtn_u32`, `ds_or_rtn_u32`, `ds_xor_rtn_u32`, `ds_swap_rtn_u32` | `tmp = MEM[ADDR]; MEM[ADDR] op= DATA; RETURN_DATA = tmp` | the atomics that keep no result; `cmpswap`; the forms on 64 bits. The records' listings hold no atomic that answers; the spelling `_rtn` is the assembler's |

Two things the manual says were found only by reading it again with the real code at hand, and the model had them
wrong before: the instructions on bits write `scc` (`SCC = (D != 0)`), and so does `s_and_saveexec_b64`
(`SCC = (EXEC != 0)`). `s_and_b32` followed by `s_cbranch_scc0` is common in the listings of the records.

Most rows were asked of the card one instruction at a time, in a listing of their own
([`DEVICE.md`, section 5](DEVICE.md#5-the-listings-of-one-instruction-each)); `s-barrier`, `v-atomic` and `s-fence` ran
in the kernels alone, and the `andn` of `v-alu` was not run, as the assembler of DTK 26.04 refuses its two
instructions on gfx928. Three rows say less than there is to say of the card: what `s_load_dwordx2` has brought stays
in a cache of the scalar unit after a store of the wave
([`DEVICE.md`, section 8](DEVICE.md#8-where-the-card-is-not-as-the-model)); `s_waitcnt` changes nothing in the model and
matters on the card, where a load answers later than the next instruction; and `s_nop`, one instruction in the model,
takes its count in the text the assembler reads.

## 4. What is an assumption

What the card did with each is said in [`DEVICE.md`](DEVICE.md) and weighed in
[section 6 of `CLAIM.md`](CLAIM.md#6-what-is-not-established).

- **That gfx928 is as CDNA2 is, instruction for instruction.** The manual is AMD's, for `gfx90a`; the target is
  Hygon's. Both have wavefronts of 64 and no graphics, and the names of the instructions are those of GCN. Nothing at
  hand says of gfx928 what its instructions do: it is taken that an instruction of a name does what AMD's manual says
  of that name. The matrix instructions of the DCU (`v_mmac_*`) are not in AMD's manual at all, and are not in the
  model. What the card did agrees with the model for the 15 forms that the listings of the kernels use, in the
  kernels and with the words of their claims, and for 22 forms asked of it one instruction at a time, `scc` and VCC
  among what was asked ([`DEVICE.md`, section 5](DEVICE.md#5-the-listings-of-one-instruction-each)). The `andn` of
  `v-alu` was not asked: the assembler of DTK 26.04 refuses its instructions on gfx928. `s-barrier`, `v-atomic` and
  `s-fence` ran in the kernels alone. Of each form the listing asks of the operands it gives it and no others.
- **That the runtime of DTK lays work-items out as the HSA manual says.** The manual is the HSA Foundation's, which
  ROCm follows; no document of Hygon's at hand says so of DTK. On the card, in the launches of the listings: so.
- **That the code object of gfx928 is AMD's code object V4.** The descriptors of the records' listings have its
  fields and say `amdhsa.version=[1, 2]`; the layout of the registers is from AMDGPUUsage, which does not list
  gfx928. The runtime of DTK 26.04 loaded code objects written to it by hand and set the registers as it says, for
  a kernel with an argument.
- **The memory.** The two memories of the model and what a fence and a barrier do are as before, and not from a
  document of Hygon's or of AMD's.
- **That DTK 25.10 is the version to go by.** The records hold 25.10.0; the machine where the model was run has DTK
  26.04 with the same compiler; the public manuals are of 26.10.

## 5. The listings of the model

The twelve kernels with code have a listing each in [`asm/`](asm/), and [`tests/gfx928.py`](tests/gfx928.py) reads a
listing into the instructions of the model; [`tests/asmcheck.py`](tests/asmcheck.py) holds
[`Examples/Code`](antt/Dcu/Examples/Code.antt) to what it makes of them. The listings were written by hand, in the
syntax the tools print; none is the output of a compiler. They use a `{…}` where the kernel takes a parameter, which
is an expression of AnTT: the model has no kernarg segment, and `s[4:5]` hold 0 at entry. Eleven of them were
assembled and run on a card, each wrapped for the tools by [`tests/device/gen.py`](tests/device/gen.py), which
commutes a source in seven of them that the assembler of DTK does not take as the listing has it
([`DEVICE.md`, section 1](DEVICE.md#1-the-machine-the-tools-and-the-card)); the twelfth, `lost`, was not
([`CLAIM.md`, section 6](CLAIM.md#6-what-is-not-established)). [`tests/device/hip-gfx928.s`](tests/device/hip-gfx928.s)
is what the compiler makes of the same kernels written in HIP, [`tests/device/kernels.hip`](tests/device/kernels.hip).

To them come sixteen listings of one instruction each (`u-*`), made with what they leave by
[`tests/units.py`](tests/units.py): the reference in Python there reads the same manual as the model in AnTT does, and
the claims of [`Examples/Units`](antt/Dcu/Examples/Units.antt) say of each listing what the reference says. The card
runs fourteen and leaves the model's words; one leaves another line (`u-spaths`), and one it cannot run (`u-vandn`).

The loader takes what the model has and refuses the rest by name, so that a listing it reads is one the model can
run:

```sh
cd gpu-model/dcu/tests
python -I -B gfx928.py ../asm/count.s              # the instructions of the listing, as a list of AnTT
python -I -B asmcheck.py                           # 28 listings, 28 lists in the module: the same
python -I units.py                                 # the listings of one instruction, their files and their claims: the same
```

## 6. The census

Of the gfx928 code the records hold, how much the model's instructions cover. [`tests/corpus.py`](tests/corpus.py)
writes every line that begins like an instruction, behind blanks, out of a folder of records into one file, reading
them as data; the census counts the lines that a disassembler wrote, each begun by a tab:

```sh
python -I -B corpus.py corpus.txt <folder of records>
python -I -B gfx928.py --census corpus.txt
```

On the records at hand: **30,981 lines, of which the model takes 20,111 (64.9 %) and refuses 10,870.**

| What the refused line lacks | Lines |
|---|---|
| 64-bit operands, or a carry, a compare or a mask in a pair of SGPRs (`s_lshl_b64`, `s_mov_b64 s[n:n+1], 0`, `v_add_co_u32` with its carry in `s[n:n+1]`, `v_cmp_le_u64`, `ds_read_b64`) | 4,032 |
| A width other than one word (`global_load_dwordx2`, `global_store_dwordx4`, `global_store_short_d16_hi`) | 2,461 |
| A scalar instruction the model does not have (`s_load_dword`, `s_add_i32`, `s_load_dwordx4`, `s_mul_hi_i32`) | 1,460 |
| Floating point (`v_mul_f32`, `v_cvt_f32_i32`) | 1,110 |
| A vector instruction the model does not have (`v_bfe_u32`, `v_lshl_or_b32`, `v_add3_u32`, `v_and_or_b32`) | 1,066 |
| The matrix and dot instructions of the DCU (`v_mmac_i32_16x16x32_i8`) | 393 |
| The flat, buffer and scratch spaces (`flat_load_dword`, `buffer_load_dwordx4`) | 175 |
| A pair of SGPRs as the base of a global access (`global_store_dword v0, v1, s[2:3]`) | 85 |
| Other: an atomic that keeps no result (`ds_add_u32`, `global_atomic_add`), and the instructions of the share that take two places or permute lanes (`ds_read2_b32`, `ds_write2_b32`, `ds_bpermute_b32`) | 82 |
| More operands than the instruction takes | 6 |

What the census counts and what it does not:

- A **line**, not a kernel: no kernel of the records is taken whole, since each has lines the model refuses. Of the
  lines taken, most are `v_mov_b32` (4,573), `s_waitcnt` (1,918), `v_add_co_u32` (1,744) and `v_addc_co_u32` (1,720).
- A line is **taken** where the model has the instruction and can read its operands, and a branch to a label is taken
  by its form alone. That the model reads a line is not that it says of the line what the device does: an
  `s_load_dwordx2` is read as a load from device memory at the address in its registers, where the kernel of the
  records meant the kernarg segment, which the model does not have.
- The code of the records is mostly kernels of libraries and of tuning work on them, written in HIP and compiled
  with optimizations. It is not a sample of what a Rattle program would compile to.

The census of the compiler's code for the kernels of the model themselves is of code that ran on the card and left
what the model allows ([`DEVICE.md`, sections 4 and 6](DEVICE.md#4-the-kernels-of-hip-as-the-compiler-makes-them)):

```sh
python -I -B gfx928.py --census device/hip-gfx928.s
```

**257 lines, of which the model takes 218 (84.8 %) and refuses 39**: 17 with 64-bit operands or an SGPR pair
(`s_or_b64` above all, which sets EXEC back at the end of an `if`), 10 with an SGPR pair as the base of a global access,
which is how the compiler writes every access through an argument, 6 in the flat space, 4 atomics that keep no result,
and 2 of a width other than one word ([`tests/device/results/census-hip.txt`](tests/device/results/census-hip.txt)).
The difference from the records is the same kind, in other proportions: these kernels are small, and what they lack
is what a kernel of HIP has around it, not arithmetic.
