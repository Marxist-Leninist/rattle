# Dcu: a model of the Hygon DCU K500SM's compute device in AnTT

`Dcu` is an AnTT library. It models what a compute device promises a kernel, for the Hygon DCU K500SM: the
instructions a wave runs, what each makes the wave ask of the memory, two memories that answer, and how the waves of
a launch interleave. Its instruction set is the integer part of gfx928: the names and the operands are what the tools
of DTK print, and what each does was read from AMD's ISA manual for CDNA2, as Hygon publishes none. What a K500SM
did with eleven of the kernels, with the compiler's code for them and with fifteen listings of one instruction each is
in [`../DEVICE.md`](../DEVICE.md): every line the card left, where the count is made, is one the model allows, in the
launches of the claims, and [`../tests/device/`](../tests/device/README.md)
is what runs there. On top of the model are kernels, the code of them, what the checker finds that the
code does, and theorems about code in general. This page says what is here and what each file claims.
[`../CLAIM.md`](../CLAIM.md) says what is checked and what is not; [`../SOURCES.md`](../SOURCES.md) says what is taken
from where, and what is an assumption.

```sh
cd gpu-model/dcu/antt && antt check --no-cache Dcu
```

The last line should read: 38 modules, 615 declarations admitted, none rejected. The one note the checker prints, of
`hlevel` in `Base.Event`, is of the way the `X86` library writes its `DecidableEq` instances too
(`eqSpace = ofDiscrete hlevel`). It is not a warning.

## How to read a declaration

Every declaration in `Dcu` is of one of three kinds.

- **A definition.** `Base`, `Insn`, `State`, `Exec` and `Memory` are definitions: the model itself. Nothing in them is
  claimed true of a device; they say what the model is.
- **A computed claim.** Its statement names fixed values and no variable, and its body is `refl` and nothing else.
  The checker evaluates both sides and finds them equal. For a launch, it runs every order of the waves, and every
  way the memory answers, up to the fuel in the claim, and compares the words left in memory with the words written
  in the claim. This is an exhaustive test of one kernel from one memory, not a proof about every kernel. `Examples`
  holds 233; ten in `Base.Word` are examples of the arithmetic; and four in `Theory` say what `nonzero` answers on 0
  and on 1, and that a code is the code of a program. A claim about a launch speaks of the runs that ended within the
  fuel, so beside each is a claim `-ends` saying that every run ended.
- **A proof.** Its body is a term that the checker checks against its type. It holds for everything its type
  quantifies over. `Theory` holds 113, and `Base.Word` four. 44 have `refl` for a body, as computed claims do, and
  are proofs by what they say: `vadd-code-to-code`, of every three places; three lemmas of `Straight`; 31 of
  `Interp`; and nine of `Entry`.

A claim or a proof about code carries a line `unfolding …` under its signature: the definitions its check may
unfold. They are long, and are best taken from the checker: with the line missing, it refuses the declaration and
prints the line a trial run succeeded with.

## The model

| File | Declarations | What it holds |
|---|---|---|
| `Base/Word` | 38 | A 32-bit word as a number below `2 ^ 32` (`Word`), and its arithmetic, shifts, compares and masks, wrapping as the device's do. Four lemmas: `wrap` keeps a number below `2 ^ 32`, and is the identity below it |
| `Base/Event` | 7 | The two spaces a lane addresses (`vm`, device memory, and `lds`, the share); the scopes of a fence (`workgroup`, `system`); an atomic as a change of one word (`Atom`); and the requests of a wave (`Event`: `load`, `store`, `rmw`, `fence`, `arrive`, `leave`) with the type each answers (`Answer`) |
| `Base/Prog` | 9 | A wave's work as a program: `ret`, `stuck` (the model makes no claim what the wave does next), and `ask`. `Work` is work that ends in nothing: a kernel |
| `Insn/Insn` | 11 | The instruction set: 26 forms, 16 scalar and 10 vector, and their operands. The integer instructions of gfx928 as far as words go, each standing for one instruction or for a family that mean the same; the syntax is the tools of DTK's ([`../SOURCES.md`](../SOURCES.md#3-the-instructions-one-by-one)) |
| `Insn/Arith` | 5 | What `s_alu`, `s_mul_i32`, a compare and a carry-out do to words, and whether a word is 0 (`nonzero`: what the instructions on bits say in `scc`) |
| `State/State` | 14 | A wave: `pc`, `sgpr`, `vgpr`, `exec`, the lanes at work, `vcc`, `scc` and the phase of its barrier; and `entry`, the wave as a launch makes it, with the registers as the code object of gfx928 has them |
| `Exec/Interp` | 13 | `meaning`: what each instruction makes the wave ask, and the wave as it is then; and `run`: a wave running a code for at most `fuel` instructions, until `s_endpgm` |
| `Memory/Mem` | 7 | The words of the two spaces (`Mem`): device memory, and a share for each work-group. A write on its way (`Write`); `put`, `first`, `words` |
| `Memory/Waves` | 7 | A launch (`Launch`), and the barrier of a work-group: which wave waits where, and when the barrier opens |
| `Memory/Memory` | 1 | What a memory is: each way it may answer a request and what it is then, and each way it holds what was written once every wave has ended |
| `Memory/Interleave` | 4 | The interleaving memory: every request takes effect at once, for every wave, in the order of the turns |
| `Memory/Scoped` | 33 | The memory as the scopes make it: what each lane has written and shown to no one, what each work-group has been shown, and what every wave has; how a load, an atomic, a fence and a barrier answer; and how, once every wave has ended, it lands what was still held back, at each place as the last word any one lane wrote there |
| `Memory/Running` | 11 | A launch at work on a memory: `next`, `beyond`, `levels`, `outcomes`, `all-ended`. `ended` says of a wave's work whether it came back from its kernel |

## The kernels

`Examples/Kernels` writes each kernel as what a wave asks of the memory, in order; the wave is the last argument.
`Examples/Code` writes the same kernel as code: each is what [`../tests/gfx928.py`](../tests/gfx928.py) makes of a
listing in [`../asm/`](../asm/), and [`../tests/asmcheck.py`](../tests/asmcheck.py) finds them the same. So are the
lists of the listings of one instruction each ([`../asm/u-*.s`](../asm/)), made as a kernel's list is. Every wave runs
the same code. `s[6]` holds the number of its work-group and `v[0]` of each lane its work-item id, `64 * w + l`, as
`State.entry` makes them; a wave has no register with its own number, so the listings that branch on it bring the
work-item id of the first lane into a scalar register and compare it. A place is a word in `Kernels` and a byte
address in `Code`: four bytes to a word, the address in `v[a] v[a + 1]`.

| Kernel | What it does | What it is there for |
|---|---|---|
| `vadd` | `c[i] = a[i] + b[i]`, lane by lane, and a fence of system scope | A kernel with no race. Its code is proved to be the kernel (`Theory.Vadd`) |
| `sb` | Each wave writes 1 to its own word, reads the other wave's, and stores what it read | The store-buffering test. The interleaving memory cannot let both read 0; the memory with scopes can. Its code is proved to be the kernel (`Theory.Sb`) |
| `lds-sum` | Each wave brings a word to the share; a barrier; wave 0 sums them | A barrier makes one wave's write seen by another. Proved as code for the waves 0 and 1 only by computation (`Examples.Programs`) |
| `lds-sum-racy` | The same without the barrier | A race in the share: 1 or 2 |
| `count`, `count-racy` | Each wave adds 1 to a word of the share as an atomic; past a barrier, wave 0 reports. `count-racy` has no barrier | An atomic and a barrier: the count is 2; without the barrier, 1 or 2 |
| `plain` | One store, and the end of the kernel. No fence | What a wave still holds when its kernel ends lands all the same |
| `clash` | Each wave writes its own number to one word, and ends | Two writes held back to the end land in either order: a race is a race |
| `fetch` | Each wave adds 1 to a word of the share as an atomic, and writes the word it found to its own place | An atomic answers the word it found, not the word it left |
| `lost-code` | A move, then a load from the byte address 1, where no word lies | A wave that cannot go on is not one that has ended its kernel (`Theory.Lost`). It has code and no kernel |
| `least` | Lane 0 of each wave adds 1 to the share's word at 0 as an atomic; past the barrier, the wave whose number is less than 1 writes the word to `out` | A compare and a conditional branch in code: the count, 2, is written by the wave 0 alone |
| `twice` | Two barriers in a row. Each wave writes its number to the share; past the first barrier each reads the other's word, and past the second the wave 0 reports | A barrier counts its phases: a wave that took the second for the first would go on without the other's word |
| `offset` | Lane 0 of each wave adds 1, as an atomic, to the share's word at 1: the word the registers name past the offset of 4 bytes | An atomic goes past its offset: the word at 0 is untouched |
| `own` | The lanes 0 and 1 of one wave write their number to one word, read the word, and write what they read to a word of their own | A lane reads what it wrote, and may read what the other lane wrote: all four pairs are runs on the memory with scopes |
| `own-latest` | The lane 0 writes 5 to a word and shows it to its work-group, then writes 6 and 7 without showing them, and reads the word | A lane reads what it wrote last, not what its work-group was shown: 7 |
| `racy-atomic` | The wave 1 writes 1 to a word and ends, with no fence; the wave 0 adds 1 to the word as an atomic | An atomic may find a write that nothing showed, or not: the word ends at 1 or 2 |
| `share` | The wave 0 writes 7 to the word at 0 of its work-group's share; past a barrier each wave reads that word of its own share and reports | The share is each work-group's alone: in a work-group each, the wave 1 finds 0 |
| `both` | Each wave writes 7 to the share, shows it to every wave, reads its own share, and reports | A write to the share lands in the writer's work-group's share, and stays there once shown |
| `held` | The wave 0 writes 7 to a word of `sp` and shows it to no one; the wave 1 reads the word and reports | What a wave still holds of device memory may make its way to another work-group; of the share, never |
| `atoms`, `lower` | The wave 0 takes 3 from a word, makes another the lesser of 4 and what was there, and a third the greater of 12 and what was there | Each atomic operation does what it says: `sub`, `min` and `max` |
| `latest` | The lane 0 writes 5, 6 and 7 to one word, and shows them to no one | A lane's writes to one place keep their order when they land: 7 |
| `in-turn` | The wave 0 writes 5 and then 7 to one word, and reads it; the wave 1 reads the word and reports | The writes make their way one at a time, oldest first: the wave 1 finds 0, 5 or 7, and the wave 0 finds 7 |
| `clash-read` | Each wave writes 1 more than its number to one word; past a barrier each reads the word and writes what it read to a word of its own | Two lanes' writes to one place have no order until they land: each wave reads its own or the other's, and either lands last |

## What is computed

| File | Declarations | What it holds |
|---|---|---|
| `Examples/Kernels` | 33 | The kernels, and the pieces they are made of |
| `Examples/Code` | 29 | The code of twelve of them and of the sixteen listings of one instruction each, read from the listings in [`../asm/`](../asm/), and `running`, which makes a code a wave's work |
| `Examples/Checked` | 111 | The measures (`within`, `alike`, `snap`), the launches, and 97 claims about the kernels |
| `Examples/Compiled` | 48 | Claims about the code of twelve kernels |
| `Examples/Programs` | 19 | Claims that the code of one wave is the kernel |
| `Examples/Asks` | 11 | Nine claims about one request put to the memory with scopes |
| `Examples/Atoms` | 14 | Claims about the atomic operations on words |
| `Examples/Measures` | 15 | Claims that hold `within`, `alike` and `snap` to it on words that tell them apart |
| `Examples/Units` | 34 | Two memories and 32 claims about the sixteen listings of one instruction each |

Each claim of `Examples.Checked` runs a kernel on a launch of two waves from a memory that is empty or holds the
words described, and says what the waves leave. `within ss ts` says every one of `ss` is among `ts`; `alike ss ts`
says the same both ways. The words are those of the runs that ended within the fuel, so beside each claim stands a
claim `-ends` at the same fuel, saying that every run ended. Together they say that the launch ends there and leaves
those words and no others.

| Claim | Fuel | Says |
|---|---|---|
| `vadd-interleave`, `vadd-scoped` | 20, 30 | `vadd` with two lanes at work leaves `11 * (i + 1)` in each `c[i]`, and the memory with scopes leaves the same words |
| `sb-interleave`, `sb-scoped` | 20, 24 | `sb` leaves `[1, 0]`, `[0, 1]` or `[1, 1]` on the interleaving memory, and also `[0, 0]` on the memory with scopes |
| `lds-sum-interleave`, `lds-sum-scoped` | 30, 40 | The sum is 2 on both memories |
| `lds-racy-interleave`, `lds-racy-scoped` | 30, 40 | Without the barrier the sum is 1 or 2 |
| `count-interleave`, `count-scoped` | 20, 24 | The count is 2 on both memories |
| `plain-interleave`, `plain-scoped` | 8, 12 | The store lands, though no fence showed it |
| `clash-interleave`, `clash-scoped` | 8, 12 | Either write may land last |
| `fetch-interleave`, `fetch-scoped` | 30, 40 | One wave finds 0 and the other 1, in either order |
| `least-interleave`, `least-scoped` | 16, 28 | The count, 2, is written to `out` |
| `twice-interleave`, `twice-scoped` | 28, 46 | `out` and the word after it hold 1 and 0: each wave read the other's word past the first barrier |
| `offset-interleave`, `offset-scoped` | 20, 30 | The word at 0 of the share is untouched, and the word at 1 holds 2 |
| `own-interleave`, `own-scoped` | 16, 20 | On the interleaving memory both lanes read 1; on the memory with scopes each reads its own or the other's write: all four pairs |
| `own-latest-interleave`, `own-latest-scoped` | 10, 18 | The lane reads 7, on both memories |
| `racy-atomic-interleave`, `racy-atomic-scoped` | 8, 12 | The word ends at 1 or 2, on both memories |
| `share-pair-*`, `share-apart-*` | 16, 24 | In one work-group both waves find 7; in a work-group each, the wave 1 finds 0 |
| `both-apart-*` | 24, 32 | In a work-group each, both find 7: what was shown to every wave is in each one's own share |
| `held-vm-apart-*`, `held-lds-apart-*` | 12, 16 | In a work-group each, the wave 1 finds 7 or 0 in device memory, and 0 in the share |
| `atoms-interleave`, `atoms-scoped` | 10, 14 | From 10, 10 and 10: 7, 4 and 12 |
| `latest-interleave`, `latest-scoped` | 10, 16 | The word ends at 7 |
| `in-turn-interleave`, `in-turn-scoped` | 16, 28 | The word at 1 is 7, and the word at 2 is 0, 5 or 7 |
| `clash-read-interleave`, `clash-read-scoped` | 16, 30 | On the interleaving memory each wave reads the word left: `[1, 1, 1]` or `[2, 2, 2]`. On the memory with scopes each reads its own or the other's: all eight lines of 1s and 2s |
| `half-interleave-ends`, `half-interleave-shows`, `half-scoped-ends`, `half-scoped-shows` | 12 | A launch of which one wave has ended and the other is stuck for good does not end, and shows nothing |
| `none-ended` | 0 | `all-ended` counts the steps: with none to take, nothing has ended |

Each claim in the first twenty-one rows has its `-ends` beside it (`sb-interleave-ends`, `sb-scoped-ends`, …), and
`vadd-ends` and `vadd-scoped-ends` with `vadd`.

`Examples.Compiled` says of the code of each kernel with code that a launch of the code leaves what a launch of the
kernel leaves, on each memory (`vadd-code-scoped : alike (leaves … of the code) (leaves … of the kernel) ≡ true`),
and that every run of the code ends. `lost-code`, which has no kernel, is claimed only here: its launch does not end
and shows nothing.

`Examples.Programs` runs the code of one wave, from the entry state, with the fuel that the wave 0 just needs, and
finds the kernel: `run (count-code 600) 16 (entry 1 0 1) ≡ count 600 1`. It is for the waves 0 and 1, one lane at
work, and the places of the examples; `vadd` also for two lanes and for 64.

`Examples.Asks` does not run a kernel. It asks the memory with scopes for one request from a state made by hand, where
no kernel asks it: that a fence of work-group scope shows the wave's writes to its work-group (`wg-fence-shows`), that
a fence of system scope shows them to every wave (`system-fence-shows`), that what a work-group has been shown may
make its way to a wave of another work-group (`other-group-may-see`), that a write that makes its way within a
work-group stays the work-group's (`sighting-may-see`, `sighting-stays`), and that an atomic shows what its wave wrote
first in one way and shows nothing of it in another (`atomic-may-show`, `atomic-may-hold`), where it finds the memory
as every wave has it and where it finds the write of another wave on its way (`atomic-way-may-show`,
`atomic-way-may-hold`).

`Examples.Atoms` finds the atomic operations of `Base.Event` on words: `add`, `sub`, `min`, `max`, `swap`,
`cmpswap`, `and`, `or` and `xor`. `Examples.Measures` holds the measures to it: `within [ [ 1 ] ] [ [ 2 ] ] ≡ false`,
`alike [ [ 1 ] ] [ [ 1 ], [ 2 ] ] ≡ false`, what `snap` reads, and `vadd` once more through them.

`Examples.Units` runs one wave alone, on the interleaving memory, through a listing of one instruction or of a few of
one kind, and says which words it leaves at 100 and on, and no others: `u-salu` leaves 28 words, after each of fourteen
`s_alu` on bits the word it wrote and `scc`; `u-vaddco` leaves 266, the three sums of each of 64 lanes and, between
them, VCC as each sum left it. The listings, the claims and the lines of the harness all come of
[`../tests/units.py`](../tests/units.py), where `Ref` says of each instruction what the manual makes it leave, from a
second reading of the manual beside the model's. The 22 forms that a listing uses are there one at a time;
`s-endpgm`, `s-barrier`, `v-atomic` and `s-fence` are in the listings of the kernels alone. What the card made of them
is in [`../DEVICE.md`](../DEVICE.md#5-the-listings-of-one-instruction-each).

## What is proved

`Theory` holds what holds for every code, every place and every fuel. It is checked, not computed.

| File | Declarations | What it holds |
|---|---|---|
| `Theory/Words` | 2 | Every operation of `Arith.alu` gives a word from two words |
| `Theory/Entry` | 9 | What `State.entry` holds, for every wave, work-group and width: SCC clear, EXEC marking the lanes 0 to `n - 1`, VCC clear, at the first instruction, past no barrier, `s[6]` the work-group, `v[0]` of each lane its work-item id, and no other register a word |
| `Theory/Interp` | 49 | The interpreter, one instruction at a time |
| `Theory/Launch` | 2 | A kernel that is another kernel, wave by wave, begins alike and leaves alike, on any memory of the model |
| `Theory/Straight` | 51 | A straight-line program for one lane, run by the instruction set |
| `Theory/Lost` | 4 | The code of `lost-code`, stuck from its second instruction |
| `Theory/Vadd` | 12 | The code of `vadd` is the kernel `vadd` |
| `Theory/Sb` | 12 | The code of `sb` is the kernel `sb` |

- **`Interp`.** What each instruction form makes the wave ask, restated in 24 lemmas (`alu-show`, `mul-show`,
  `add-show`, `cmp-show`, `saveexec-show`, `barrier-show`, `v-alu-show`, …), what `s_mov_b64` reads from a pair of
  SGPRs in one, and when a condition holds, in six. Then how a wave runs: an instruction that asks nothing moves the
  wave to the state it gives (`run-pure`); one that asks shows its request, and the run goes on from where the
  instruction leaves the wave, not from where it found it (`run-ask`, `run-meaning`); `s_endpgm` ends the kernel
  (`run-end`); a load, a store or an atomic of a wave with the one lane 0 at work is one request (`load-one`,
  `store-one`), and of each lane at work one request a lane (`load-lanes-at`, `store-lanes-at`, `atomic-lanes-at`);
  a byte address that is four times a number names that word (`place-four`, `place-pair-four`).
- **`Entry`.** Nine lemmas, each `refl`: what a launch makes of a wave.
- **`Launch`.** A kernel that is another kernel, wave by wave, begins alike and leaves alike, on any memory of the
  model. This carries a theorem about one wave's code to a whole launch.
- **`Straight`.** A straight-line program for one lane as a program of its own (`Stmt`: a move, the arithmetic of two
  registers or of a register and a scalar, a load, a store, and the fence). The theorem, `straight-cut`: the
  instruction set runs the code of such a program, for the one lane at work, exactly as the program says, **at every
  fuel**: the run is the program cut where the fuel ends. And `straight-unended`: the cut is never the end of the
  kernel. With fuel to spare the run is the program itself (`straight-from`, `run-straight`), and a launch of it
  leaves what the program leaves (`straight-leaves`). It holds wherever the wave is in the code and whatever the
  memory holds. Nothing here branches, and nothing here is for a lane but the lane 0.
- **`Lost`.** The code of `lost-code` is a program of two statements whose load names no word. So, from the second
  instruction on, the run is stuck, with any fuel left or none: the wave has not ended its kernel (`run-lost-code`,
  `ended-lost-code`).
- **`Vadd`.** The code of `vadd` is the kernel `vadd`, for the lane 0 of any wave, wherever the places stay below
  `2 ^ 30` and the words of memory are whatever they are (`run-vadd-code`); and a launch of the code leaves what a
  launch of the kernel leaves, on any memory of the model, for any number of waves (`vadd-code-leaves`).
- **`Sb`.** The same for `sb`, for the waves 0 and 1 (`run-sb-code`, `sb-code-leaves`). What it adds is a place made
  by a subtraction, which wraps past `2 ^ 32` for the wave 1 and comes back (`sb-minus`).

The theorems of `Vadd`, `Sb` and `Lost` stand on `Straight`: each states its kernel as a program of `Stmt`, finds
that the code of `Examples.Code` is the code of it (which is `refl`), and is left with the arithmetic of the places.

## Adding a kernel

1. Write the kernel in `Examples/Kernels`: what a wave asks, in order, with the wave for last argument.
2. Write its code as a listing in [`../asm/`](../asm/), in the syntax the tools of DTK print, with the instructions
   the model has. `python -I -B ../tests/gfx928.py ../asm/name.s` prints the list of instructions to paste into
   `Examples/Code`; it refuses a line that the model does not have, and says why.
   `python -I -B ../tests/asmcheck.py` finds whether the module and the listings say the same. `Examples.Programs`
   will tell whether the code is the kernel: a claim `run code fuel (entry w 0 1) ≡ kernel … w` is `refl` only if
   the code is the kernel.
3. Claim what a launch leaves in `Examples.Checked`, with `refl` for the body, and beside the claim that every run
   ends (`-ends`). Start from a neighbouring claim: its `unfolding` line, with the kernel's name at the end. Run the
   checker; if it refuses, it prints what is missing.
4. Claim the same of the code in `Examples.Compiled`, and that the code leaves what the kernel leaves.
5. Change the kernel and the code in one place each in `tests/negative.py`, and name the claims that must then be
   refused.
6. To prove the code rather than compute it, state the kernel as a program of `Stmt` in a module of `Theory`, as
   `Vadd` does. This works while the kernel is straight-line and for one lane.

The checker computes every interleaving, so the cost grows with the fuel: two waves and a fuel a few steps past what
the kernel needs is what the claims here use. A claim `-ends` says whether every run ended within the fuel; a run that
has not ended leaves nothing for the claim beside it to see.

## Adding an instruction, one at a time

Each form should have a listing of one instruction, as the 22 have.

1. Add the form to `Insn/Insn`, and what it makes the wave ask to `meaning` in `Exec/Interp`. Teach
   [`../tests/gfx928.py`](../tests/gfx928.py) the line the tools print for it.
2. Restate what it does in a lemma of `Theory/Interp`, as `alu-show` does, and change the form in one place in
   `tests/negative.py`.
3. Give it a listing. In [`../tests/units.py`](../tests/units.py) a function writes the listing, `Ref.step` says what
   the manual makes each instruction leave, and an entry of `UNITS` names the lanes at work and the memory at the
   start. `python -I units.py --write` puts the listing in [`../asm/`](../asm/), its line in
   [`../tests/device/units.args`](../tests/device/units.args) and its launch in `units.batch`.
4. Put its list in `Examples/Code` as a kernel's (step 2 of [above](#adding-a-kernel)), and the two claims that
   `claim` and `ends` in `units.py` make in `Examples/Units`, with the name of the list in its `use` line. Then
   `python -I units.py` and `python -I -B asmcheck.py` say whether the tree holds what they should.
5. On a machine with a card, `sh run.sh` runs it ([`../tests/device/`](../tests/device/README.md)).

## What this page does not say

What the model assumes of a device, which instruction forms nothing exercises, what the fuel bounds, what the
negative tests found and what they do not guard: [`../CLAIM.md`](../CLAIM.md). Where each instruction is taken from,
and what of the gfx928 code there is the model reads: [`../SOURCES.md`](../SOURCES.md). What is stated against the
model and not proved: [`../stated/README.md`](../stated/README.md).
