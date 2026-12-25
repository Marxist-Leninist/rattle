# Stated against the model, and not proved

Ten statements about the code of the kernels of `Dcu`, written so that the checker admits their signatures and
refuses their bodies, which are holes. Each statement type-checks, so it is well-formed in the model and says what it
seems to; none of them is proved, and **nothing in `Dcu`, in a Rattle proof or anywhere else may use this folder**
until a body stands in place of its hole.

```sh
cd gpu-model/dcu/stated
antt check --allow-holes --no-cache src   # exit 0: ten holes, admitted by their signatures
antt check --no-cache src                 # exit 1: the same ten refused
```

`Dcu` does not mount this folder; this folder mounts `Dcu`. So a hole cannot reach a proof by accident.

For each statement this page says why it is believed, what a proof takes, and how far `Dcu` goes towards it. The
statements are in five groups, as in [`src/Stated.antt`](src/Stated.antt).

## 1. The code of each kernel is its kernel

The code of a kernel, run by a wave, is the kernel as `Examples.Kernels` writes it: one program, request for request.

```antt
pub run-lds-sum-code : (src out : ℕ) → src < 2 ^ 30 → out < 2 ^ 30 → (w : ℕ) → w ≤ 1 → (fuel : Nat) →
    run (lds-sum-code src out) (suc 33 + suc fuel) (entry w 0 1) ≡ lds-sum [ 0, 1 ] [ 0 ] src out w
```

### `run-lds-sum-code`, `run-count-code`, `run-count-racy-code`

**Says.** For every `src` and `out` below `2 ^ 30`, for the waves 0 and 1, with the fuel past what the run takes (34
instructions for the wave 0 of `lds-sum`, 16 for `count` and 15 for `count-racy`), the run of the code is the kernel:
the sum of the share, the atomic count, and the count without the barrier.

**Why believed.** The checker finds it so at `src = 300`, `out = 500` and `out = 600`, for the waves 0 and 1, with the
fuel that the wave 0 just needs (`Examples.Programs`); and finds that a launch of the code leaves what a launch of the
kernel leaves, on both memories (`Examples.Compiled`). The three codes are like `vadd-code` and `sb-code`, whose
theorems hold (`Theory.Vadd`, `Theory.Sb`), except for what is below.

**What a proof takes.** Three things that `Theory.Straight` does not cover:

- a conditional branch on a scalar register that stands for the wave's number, which no register holds at the entry:
  `s[2]` in `lds-sum`, the work-item id of the first lane shifted right by 6, and `s[7]` in `count`, that work-item id
  itself (`v-readfirstlane-b32`, `s-alu`, `s-cmp`, `s-cbranch`, `s-branch`): the proof would split the code where the
  waves part, and apply `straight-cut` to each straight piece from the state the branch leaves;
- a cut of EXEC (`s-and-saveexec-b64`), after which the one lane 0 is at work, which is what `Straight` is for;
- a barrier (`s-barrier`), which is one `arrive` and one `leave`, and an atomic, which is one request whose answer is
  a word: both are requests like a load, and `through-read` in `Straight` shows the way.

Then the arithmetic of the places, as in `Theory.Vadd`: `4 * (64 * w + l)` in bytes for the share, and no wrap below
`2 ^ 30`.

**How far `Dcu` goes.** `Theory.Straight` proves any straight piece. `Theory.Lost` proves a two-statement piece of a
code; no module yet splits a code at a branch.

## 2. `vadd` with every lane at work

### `run-vadd-code-64`

**Says.** `vadd` with all 64 lanes at work is its code: every lane's first load, then every lane's second, then every
lane's store (`vadd-simd`).

**Why believed.** `Examples.Programs` finds it so for two lanes and for 64, at one wave and three arrays; `Theory.Vadd`
proves it for the one lane 0, for every wave and every place below `2 ^ 30`.

**What a proof takes.** An induction over the lanes at work: `load-lanes-at` and `store-lanes-at` in `Theory.Interp`
state what one lane's load and store of a vector instruction are, given the rest; a proof would go through the 64.
Each lane's address is `4 * (a + 64 * w + l)` in bytes, as `vadd-addr2` and `vadd-addr3` have it for the lane 0.

**How far `Dcu` goes.** The one lane 0, every wave, every place.

## 3. The two memories

A kernel with no race leaves the same words on the interleaving memory and on the memory with scopes; and the memory
with scopes is meant to be the weaker of the two, as a device is weaker than the order of the turns.

### `vadd-code-64-alike`

**Says.** For `vadd-code` with 64 lanes at work on two waves, and three arrays that do not meet: if every run has ended
on each memory within the fuel, the two leave the same words.

**Why believed.** `Examples.Checked` and `Examples.Compiled` find it so for two lanes and the arrays of the examples,
at the fuels 20 and 30. The kernel has no race: no lane reads what another wrote, and its fence of system scope shows
what it wrote before the end.

**What a proof takes.** An argument about the two memories, not about the code: that each run on one memory has a run
on the other that leaves the same words at the cells. It would go by induction on the steps of the launch, and use
that a fence of system scope makes the memories agree on what was written to the cells.

**How far `Dcu` goes.** Nothing. `Theory.Launch` carries a statement from a kernel to a launch on one memory; it says
nothing of two memories.

### `scoped-covers`

**Says.** For every kernel and every launch: if every run has ended on each memory within the fuel, every memory the
interleaving one leaves, the memory with scopes leaves too.

**Why believed.** The memory with scopes may answer a read by a write of another lane that has made its way to it
(`sighted`, `logged`), and shows everything at a fence or a barrier. So it ought to be able to do whatever the
interleaving memory does. `Examples.Checked` and `Examples.Compiled` find it so for each kernel of the examples, at
the launches of the claims: every line of words the interleaving memory leaves, the memory with scopes leaves too.
That was false three times, each found by computation and changed
([`../CLAIM.md`, section 5](../CLAIM.md#what-the-validation-found)); a fourth way in which the memory is too strong is
known, and left as it is ([`Places not guarded`](../CLAIM.md#places-not-guarded)).

**What a proof takes.** The same induction, and a construction: for each step of a run on the interleaving memory, a
step of a run on the memory with scopes that answers alike. The hard cases are a wave's own writes, which it reads
first; what a work-group has been shown of several lanes' writes to one place; and an atomic, which in one of its
ways shows what its wave wrote first.

**How far `Dcu` goes.** Nothing. This is the statement that would make the memory with scopes a model of a device
rather than a model that is weak enough in the examples; until it is proved, a theorem on `Interleave` is not a
theorem on `Scoped`.

## 4. The store-buffering test, at every fuel

### `sb-code-sc`, `sb-code-weak`

**Says.** For every fuel from 20 on, the interleaving memory never lets both waves read 0; and for every fuel from 24
on, the memory with scopes lets them, and each of the other orders is still a run.

**Why believed.** `Examples.Compiled` finds it so at the fuels 20 and 24; `Theory.Sb` proves the code of each wave to
be the kernel at every fuel.

**What a proof takes.** Two things. That a run which has ended stays among the outcomes as the fuel grows: a lemma
about `levels` in `Memory.Running`. And that no order of the turns takes both loads past both stores: a count of the
steps the waves can interleave in, which is what the fuel 20 bounds.

**How far `Dcu` goes.** `Theory.Sb` has the code; `Examples.Compiled` has the two fuels.

## 5. The barrier of the count, at every fuel

### `count-code-sc`, `count-racy-code-sc`

**Says.** For every `out` below `2 ^ 30` and every fuel from 20 on: with the barrier the count is 2; without it, 1 or
2.

**Why believed.** `Examples.Compiled` finds it so at the fuel 20 for `out = 600`.

**What a proof takes.** What `run-count-code` and `run-count-racy-code` take (group 1), and what `sb-code-sc` takes
(group 4).

**How far `Dcu` goes.** As for those.

## Using this folder

A statement here may be quoted as what the model is for. It may not be imported, and a proof that needs one should
say so and stop, as a Rattle proof does with a foreign contract. A statement is proved when this folder's strict check
exits 0; until then, whatever stands on it is unproved, and the comments of `src/Stated.antt` are where that is said.
