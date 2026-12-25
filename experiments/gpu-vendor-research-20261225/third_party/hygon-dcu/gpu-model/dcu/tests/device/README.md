# The harness: the model on a card

What runs the listings of the model ([`../../asm/`](../../asm/) and the same kernels as the compiler of DTK makes them)
on a K500SM, and holds what the card left to the lines the model allows. [`../../DEVICE.md`](../../DEVICE.md) says what
the card said; [`results/`](results/) holds what the last run printed. The model is not changed by any of it: a listing
is wrapped on its way to the card, in the six changes [below](#the-six-changes-of-genpy), and each stands for a place
where the card is not as the model.

## What a machine needs

- A K500SM (`gfx928`), and one of its devices that is idle.
- DTK 26.04 at `/opt/dtk`: `bin/hipcc`, `llvm/bin/clang` (17.0.0), `llvm/bin/ld.lld`. The scripts take these paths.
- Python 3.

The folder is read beside the listings: `tests/device` is two levels below the folder that holds `asm/`. On a machine
where it is not, `ASM` names the folder of the listings: `ASM=/somewhere/asm sh run.sh`.

## How to run

```sh
sh run.sh          # the five batches, and the two probes of the entry
sh apart.sh        # the two batches apart, whose OUTSIDE is the finding
```

`HIP_VISIBLE_DEVICES` names the device, 3 if nothing is said: set it to the one that is idle.

`run.sh` makes the runner (`run/runner`), then runs `listings.batch`, `dirty.batch`, `probes.batch`, `units.batch` and
`hip.batch` in that one process, then reads what the two probes of the entry wrote. Each kernel prints what the card
left and how many times, with `within` where the model allows the line and `OUTSIDE` where it does not; the last line
of a batch counts: `66 kernel(s) run, 0 in error, 0 outside what the model allows` in
[`results/card.txt`](results/card.txt). The runner writes `out/NAME.txt`, the words of the first launch of each kernel,
a word a line. `run/batches.out` is the whole of it.

The batches run in one process, and `build.sh` runs inside it, because the code objects hold an address: the runner
allocates 5 GiB of device memory, takes the first 4 GiB-aligned place in it, puts the word 0 of the model there and
gives the high word of the address to `build.sh` as `DCU_HIGH`. A code object of another process was made for another
address; the runner reads `obj/high`, which `build.sh` writes, and runs nothing if it is not its own.

`apart.sh` runs two batches apart, in a process of their own ([below](#the-batches)): `waits.batch`, the listings
without the waits after the loads, and `paths.batch`. Their `OUTSIDE` is the finding, so they are not in the count:
`24 kernel(s) run, 0 in error, 11 outside what the model allows` in [`results/apart.txt`](results/apart.txt).

## The files

| File | What it does |
|---|---|
| `run.sh`, `apart.sh` | what to run on the machine |
| `runner.cu` | the runner: the memory, the launches, the comparison. `runner addr` says where the words fall; `runner load FILE KERNEL` says whether a code object loads and has the kernel; `runner batch BUILD FILE...` is the run |
| `build.sh` | makes the code objects in `obj/`, for the address in `DCU_HIGH`: the probes by hand, each listing of `listings.args`, each listing once more without the waits, each listing of `units.args`, and `kernels.hip` as the compiler makes it |
| `gen.py` | wraps a listing the way the tools of DTK take it: the kernel around it, and the six changes |
| `mkprobes.py`, `mkprobe.py` | the kernels written by hand for a probe, and the wrapper that gives a probe the kernel around it that a listing gets |
| `entrycheck.py` | reads what the probe of the entry wrote: whether `v0` is the work-item id, what each register held over all lanes, and what `dirty` left in them |
| `unbundle.py` | takes the code object out of what `hipcc -c` makes of `kernels.hip`: a bundle of a bundle |
| `kernels.hip` | the eleven kernels in HIP, for the compiler of DTK |
| `hip-gfx928.s` | what `hipcc -S` makes of `kernels.hip`: kept as the record the census reads, made again by `build.sh` in `obj/hip.s` |
| `listings.args` | a listing a line: the lanes at work in its wave, the bytes of its share, and the numbers its `{...}` stand for, as the claims of `Examples.Checked` have them |
| `units.args` | the listings of one instruction each, a line each, as [`../units.py`](../units.py) makes them ([below](#the-listings-of-one-instruction-each)); its last lines say which the card does not run |
| `listings.batch`, `dirty.batch`, `probes.batch`, `units.batch`, `hip.batch`, `waits.batch`, `paths.batch` | the launches |
| `results/` | what the last run printed: `card.txt` (the five batches), `apart.txt` (the two apart), `entry-128.txt` and `entry-100.txt` (the entry, read), `census-hip.txt` (the compiler's assembly in the reader) |

`obj/`, `out/` and `run/` are made by a run and are not in the tree.

## The six changes of `gen.py`

The header of [`gen.py`](gen.py) has them at length. In short, what the card runs is the listing's instructions, one for
one, with these around and in them:

1. **The address.** The words of the model are put at `H * 2 ^ 32`, so that the low word of an address is what the
   listing makes of it and the high word, which the listing makes 0, is `H`. The high word of every pair a global access
   reads is set to `H` before the first instruction: in the model a register nothing wrote holds 0, and some of these
   are read before the listing writes them. A pair of SGPRs that a scalar access reads is written by the listing itself:
   `{high}` stands there for the high word, `H`, where the model has 0.
2. **`.fence system`** is not an instruction: what the compiler writes for `__threadfence_system()` stands there
   (`s_waitcnt vmcnt(0) lgkmcnt(0)`, `buffer_wbinvl1_vol`), given with `--fence`.
3. **The lanes at work.** A wave starts with all 64 lanes at work on a card; the model launches one with `n`. With
   `--lanes n`, `s_and_saveexec_b64 s[16:17], mask` comes first, `mask` the n least bits. Where n is above 32 the
   mask is wider than a number the assembler takes there: it is made in `s[24:25]` first, and the kernel says it uses
   the SGPRs up to it (26).
4. **The share.** The model's share holds 0 where a launch starts; on a card it holds what the block before left. With
   `--lds BYTES`, a prologue puts the share to 0 in the waves of the launch itself, which then meet at a barrier.
5. **The waits.** A load answers later than the next instruction on a card and at once in the model. After each
   `global_load_*` and each `flat_load_*` comes `s_waitcnt vmcnt(0)`, and after each `s_load_*`, each `ds_read_*` and
   each `ds_*_rtn_*` comes `s_waitcnt lgkmcnt(0)`, as the compiler puts them: a scalar load is counted with the reads
   of the share, and `vmcnt(0)` does not wait for it. `--no-wait` leaves them out.
6. **The operands the assembler takes.** The second source of a VOP2 instruction of 32 bits is a vector register alone
   in DTK's assembler, and a VOP3 instruction takes no literal. Where a listing has a number or an SGPR there, it is
   made the first, for the instructions whose sources change places, as the compiler does. What the listing says of
   the instruction is the same.

The prologues write `s[16:17]`, `s[24:25]`, `s20`, `v30` and `v31` alone, above every register the listings use; the
listings of one instruction each use `s0` to `s5` and leave them alone.

Around the instructions comes what the compiler writes for a small kernel of HIP on gfx928: the kernel descriptor
(`workgroup_id_x` in `s[6]`, the work-item id in `v0`, six user SGPRs) and the block of metadata that tells the runtime
the kernel's name. A kernel of HIP without an argument has four user SGPRs from the compiler, and its work-group id in
`s[4]`: the six are kept, as `State.entry` has the id in `s[6]`.

## The batches

A line of a batch is a launch:

```
N K G B INIT F [R [C]]
expect WORDS | WORDS | ...
```

- `N` the name of the listing or the probe, which names its code object (`obj/N.co`) and its file of words
  (`out/N.txt`); `K` the kernel's symbol in the code object.
- `G`, `B` the grid and the block, in X alone.
- `INIT` the words at the start, `index=value` apart by commas, or `-` for none. Before them may come what comes before
  the launch: `keep:` for no kernel of the runtime before it (no memset), or `after:NAME:` for the kernel `NAME` of a
  line before, launched as its line says right before this one with nothing between, as a probe of the entry wants after
  `dirty`. The words are in place before that kernel comes.
- `F` the first word read after the run; `C` how many, or, without `C`, as many as the `expect` line says.
- `R` how many times the launch is repeated, each from the words of `INIT`, the lines left being counted; once where
  nothing is said.
- `expect` what the model allows in those words, as lines apart by `|`: for a listing, the lines its claims in
  `Examples.Checked` compute, on the memory with scopes. A line the card leaves and the model allows is `within`, and
  any other is `OUTSIDE`. Without `expect`, as for a probe, each line is counted alone.

A line `code PATH [base]` says where the kernels of the lines after it are, until another such line: the code object
`PATH` in place of `obj/N.co`, and, with `base`, that each takes the address of the word 0 as its one argument.

- [`listings.batch`](listings.batch): the eleven listings as the claims of `Checked` launch their kernels, one block of
  128 threads (`own`: 64), the lanes the claim has at work, at the places and with the words of the claims; 3,000
  launches of each that can race.
- [`dirty.batch`](dirty.batch): the same, each right after `dirty`, so that the registers a launch does not set hold
  what `dirty` left and not what the runtime happened to leave.
- [`probes.batch`](probes.batch): `dirty`, then the probe of the entry after it, with 128 threads to a block and with
  100, for the EXEC of a wave that is not full.
- [`hip.batch`](hip.batch): the kernels of `kernels.hip` as the compiler makes them (`obj/hip.co`, `base`), launched as
  the listings are and held to their lines; then each right after `dirty`.
- [`waits.batch`](waits.batch): the listings without the waits (`nowait-NAME`, which `build.sh` makes with
  `--no-wait`), 100 launches each, alone and after `dirty`. The model's lines are the `expect` lines, and five listings
  are `OUTSIDE` in every launch: a finding about the card, not a fault of the model
  ([`DEVICE.md`, section 8](../../DEVICE.md#8-where-the-card-is-not-as-the-model)).
- [`paths.batch`](paths.batch): `u-spaths`, whose `OUTSIDE` is a finding of the same kind: the scalar data cache of
  the card keeps the words that the scalar path read before the stores
  ([`DEVICE.md`, section 8](../../DEVICE.md#8-where-the-card-is-not-as-the-model)).

To run a new listing: put it in `asm/`, give it a line in `listings.args`, give it launches with the model's lines in
`listings.batch`, and add the claims it is held to in `Examples.Checked`.

## The listings of one instruction each

[`../units.py`](../units.py) makes them: for each, its listing in [`../../asm/`](../../asm/) (`u-NAME.s`), its line in
`units.args`, its launch in `units.batch` or `paths.batch`, and the two lines of its claims in
[`Examples/Units`](../../antt/Dcu/Examples/Units.antt). Run it in `tests/` without `--write` to hear whether those
files hold what it makes; with `--write` to write them. Each listing puts its report at the word 100 and on, by lanes
that all hold the same where the report is one wave's, and by each lane where it is a lane's: what the words are comes
of a reference in Python there (`Ref`), read from the manual as the model in AnTT was, and the claim says that the one
wave of the listing leaves those words and no others. So a listing says the same on three sides, and the count of
`units.batch` is 14 of 14 `within`. The other two are apart:

- `u-vandn` is not on the card: DTK 26.04's assembler takes neither `v_andn1_b32` nor `v_andn2_b32` on gfx928. It has
  its listing and its claims.
- `u-spaths` is in `paths.batch`: its line on the card is `OUTSIDE`.

A listing with an `s_waitcnt` of its own where the wait is the subject (`u-waitcnt`) has `--no-wait` in `units.args`.

## The probes by hand

[`mkprobes.py`](mkprobes.py) writes the bodies; [`mkprobe.py`](mkprobe.py) gives each the kernel around it that a
listing gets, with `{high}` for the high word of the address.

- `dirty` writes something in every register a launch may not set, and no memory: VCC from EXEC, `scc` set, `v1` to
  `v34` = `0x1000 * r + v0`, `s7` to `s39` = `0x5a000000 + r`. Launched over the whole card in blocks of 256 threads,
  so that the waves of what comes after find what it left wherever they start.
- `entry`, and the same body as `entry100`: reads its registers as its first instructions and writes 43 words a lane at
  `(s6 * 128 + v0) * 43`: `v0`; the lane, from the count of the lanes at work below it; `s0` to `s31`; `v1` to `v4`;
  EXEC; VCC; SCC. SCC comes first, by a branch, as nothing that comes after may change it.
  [`entrycheck.py`](entrycheck.py) reads the file: a place is a thread by where it lies, not by what it holds, so that
  a block of fewer than 128 threads leaves places that are passed over.

## The runner and the header of DTK

`hipModuleLaunchKernel` in DTK's `hip_runtime_api.h` takes the stream before the parameters
(`…, sharedMemBytes, stream, kernelParams, extra`), where CUDA's takes them after. The runner is written to DTK's.
