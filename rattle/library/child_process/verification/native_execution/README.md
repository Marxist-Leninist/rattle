# MOVSXD decoding, execution and post-fetch composition

The genuine Rattle/AnTT checker accepted all 15 propositions in `Lib.antt`.
The new result composes the previously accepted byte decoder and move body
through the upstream `X86.Insn.Instr.run` function and, for an explicit entry
profile, through `X86.Cycle.runFetched`. No new axioms or replacement
instruction semantics were introduced.

This strengthens the guarantee for six already bound MOVSXD instructions in
the installed monitor. The selected byte union remains **18 bytes**; the added
unique-byte numerator is **zero**. It is not a complete adapter, foreign call,
instruction-fetch, compiler or kernel proof, and does not justify removing
`--unproved`.

## Accepted statements

For arbitrary upstream CPU model, register values and general-register choices,
`movsxd_execution` proves that the real instruction execution function returns
the working register state with only the destination GPR changed to the signed
64-bit extension of the source's low 32 bits. Its explicit condition is that
the starting state does not await a CET ENDBR instruction. This covers the
upstream CET-admission branch and execution-unit dispatch; the general
execution unit enters without changing state.

Three decoder lemmas obtain the actual decoder mode and APX switch from the
starting state. They require long64 mode and cover both segment-prefix flags.
Three execution lemmas compose these decodings with `Instr.run` for the exact
vectors `48 63 ff`, `48 63 f6` and `48 63 c0`.

The stronger post-fetch family starts from `quiet64 r`, a **constructed
entry-state profile**, for arbitrary `r`. It sets CR0.PE and EFER.LMA true,
sets CS to a 64-bit code segment, clears VM and TF, disables CET, and clears
DR7 breakpoint-enable bits. All other fields remain the corresponding
arbitrary values of `r`. This construction is a theorem parameterization,
not an observation of live CPU registers or a claim that the adapter itself
establishes those fields.

The supplied working state has RIP equal to the initial RIP plus three bytes.
For that state, the real `Cycle.runFetched` transition is proved to return:

- the correctly sign-extended destination GPR;
- RIP wrapped to the upstream address width;
- an empty interrupt shadow;
- a cleared resume flag;
- the other fields unchanged from that supplied working state.

The proof includes the actual access-breakpoint wrapper and single-step
decision. The disabled breakpoint and TF settings let those branches reduce
to their quiet result. It does not assume the transition's desired answer.
The quiet-profile mode and CET premises are themselves proved.

The theorem **does not fetch those three bytes**. Memory translation, page and
fetch faults, `beforeFetch`, the remaining instruction cycle and final machine
commit remain outside the statement. RIP plus three is supplied to the
post-fetch theorem; it is not established by an instruction-fetch proof.

## Installed-file binding

The observed installed ELF SHA-256 is:

```
8c9105dd283c8dbe5e58f7ec78d5c9696b89cd08a24d06ada9e5333978f95131
```

The binder reuses the previously reviewed exact ELF decoder-site binder, pins
its source hash, then binds this exact new proposition source, accepted
interface, manifest, compiler, prerequisite receipt and checked cache. Source
pins prevent an alternate theorem with the same name but a weaker statement
from acquiring this semantic label. Inputs are observed before and after.

All intervals below are function-relative, half-open byte ranges:

| Symbol | Ranges | Bytes |
| --- | --- | --- |
| `child_process::rt_child_wait::adapter` | [57,60), [64,67), [84,87) | 9 |
| `child_process::rt_child_wait` | [29,32), [39,42), [59,62) | 9 |

The first two adapter sites normalize RDI and RSI; its third site and the
three caller sites normalize RAX. Association with an installed file does not
prove that these instructions are reached, that its loaded mapping is
unchanged, or that the entire adapter satisfies a foreign-call contract.
The instruction widths and boundaries are supplied by trusted ELF and
disassembly glue. The formal decoder proves the meaning of each selected
byte vector under the specified mode.

## Recorded evidence and control

The final accepted run, `postfetch-v2`, returned zero in
20.76799386739731 seconds with a reported child peak RSS of 582,624 KiB.
The checked source SHA-256 is
`4808b4c05c0427f4c69b47205869b4ceba54705e46cda2eaa1fe7bce5217f989`.
Its `WaitExecution.oantt` SHA-256 is
`797909a2656b0384819ab7edcc5967cddf561838b0eca822ee730b452a5825ff`.
The raw positive receipt SHA-256 is
`dbed4aa3d1f92128ebfefda80828908c7ca8c277f3a006faed829d26ee1af3b3`.

The negative control changes only the generic execution theorem's CET premise
from “not awaiting ENDBR” to “awaiting ENDBR”, leaving its proof term and target
result unchanged. The checker returned one and refused the proof at the
admission branch. The diagnostic also reports a 200,000-step normalization
limit and opaque definitions. Accordingly this is **checker-refusal evidence**,
not an independently checked counterexample or a proof of the negated
proposition.

The two earlier failed proof attempts are preserved. The first incorrectly
requested unfolding of the `Option.map` abbreviation. The second omitted
explicit bit-vector unfoldings in the breakpoint helper. Neither is counted
as an accepted result.

A single scope ranking, strongest first, is: **1. accepted post-fetch
transition under its constructed profile; 2. accepted decoded `Instr.run`
execution under long64/CET conditions; 3. the prerequisite decoder and body
facts.** These are nested proof scopes, not comparative performance scores.

## Replaying the execution lemmas

The original SG invocation used host-specific paths. Its runner and binder
hashes remain in the historical summary. The published scripts take paths
from arguments and environment variables. Their new digests are in SHA256SUMS.
The accepted Lib.antt file is unchanged. These scripts are for a fresh run
and require access to the pinned model receipt, cache and original input
locations. A new runner cannot issue an association for the old receipt.
Use an isolated 2 GiB memory scope, no swap and one thread. Set RATTLE to
the pinned compiler and RATTLE_SOURCE to the tree containing x86-model.

```sh
mkdir "$WORK/positive"
cp Lib.antt "$WORK/positive/"
python3 check.py --model-receipt "$PRIOR" --model-receipt-sha256 f0f99720a18e5d9ddfe011057951f98878e8ed425f28b4b7cc2ea7fbe7cc0001 --lemma-dir "$WORK/positive" --output "$WORK/check"
python3 negative.py --model-receipt "$PRIOR" --source Lib.antt --output "$WORK/negative" --receipt "$WORK/negative.json"
python3 bind.py --elf "$ELF" --elf-sha256 "$ELF_SHA" --proof-receipt "$WORK/check/receipt.json" --proof-receipt-sha256 "$NEW_RECEIPT_SHA" --output "$WORK/binding.json"
```

## Trust and remaining composition work

The Rattle/AnTT implementation, its host compiler/runtime, the accepted
prerequisite cache and imported upstream model remain trusted. The new proof
source contains no new axioms; that is not a claim that all imported logic or
the checker implementation has an end-to-end proof. Hashes bind observed
files and do not authenticate the origin of an arbitrary caller-supplied
receipt or exclude every concurrent modification between observations.

The next missing connection is actual fetch/translation and the upstream
full-cycle state relation, followed by sequential composition of the other
adapter instructions, stack memory and foreign call. Neither the live Linux
scheduler nor the full compiler correctness theorem is established here.
